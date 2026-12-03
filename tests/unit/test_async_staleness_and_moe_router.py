"""Unit and integration tests for v1.11.0 Disaggregated Async Policy-Lag Staleness Decay,
MoE Expert Router Load-Balancing & Collapse Guard & Rust Core v0.12.0 (26 kernels).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_async_staleness_decay_verdicts_and_rust_python_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.async_and_moe import apply_async_staleness_decay

    lags = [0.0, 1.0, 2.0, 4.0, 6.0]
    advs = [1.0, -1.0, 0.8, -0.5, 2.0]
    kls = [0.0, 0.05, 0.10, 0.20, 0.30]

    primary = rust_accelerator.compute_async_staleness_weights(
        lags,
        advs,
        seq_kls=kls,
        half_life=2.0,
        max_lag=4.0,
        kl_decay=1.0,
        min_weight=0.05,
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_async_staleness_weights(
            lags,
            advs,
            seq_kls=kls,
            half_life=2.0,
            max_lag=4.0,
            kl_decay=1.0,
            min_weight=0.05,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    assert np.allclose(
        primary["staleness_weights"], fallback["staleness_weights"], atol=1e-12
    )
    assert np.allclose(
        primary["weighted_advantages"], fallback["weighted_advantages"], atol=1e-12
    )
    assert (
        primary["dropped_mask"]
        == fallback["dropped_mask"]
        == [
            False,
            False,
            False,
            False,
            True,
        ]
    )
    assert abs(primary["staleness_ess_ratio"] - fallback["staleness_ess_ratio"]) < 1e-12
    assert primary["verdict"] == fallback["verdict"] == "STALE_WARN"
    assert primary["staleness_weights"][0] == pytest.approx(1.0)
    assert primary["staleness_weights"][4] == pytest.approx(0.0)
    assert primary["weighted_advantages"][4] == pytest.approx(0.0)

    # Fresh vs Sync-required regimes
    fresh = apply_async_staleness_decay([0, 0, 0, 0], [1.0, -1.0, 0.5, -0.5])
    assert fresh.verdict == "FRESH"
    assert fresh.staleness_ess_ratio == pytest.approx(1.0)

    stale = apply_async_staleness_decay(
        [5, 6, 7, 8], [1.0, -1.0, 0.5, -0.5], max_lag=4.0
    )
    assert stale.verdict == "SYNC_REQUIRED"
    assert stale.dropped_count == 4
    assert stale.retained_count == 0
    assert (
        "sync" in stale.recommended_action.lower()
        or "broadcast" in stale.recommended_action.lower()
    )


def test_moe_router_health_balanced_vs_collapsed_and_rust_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.async_and_moe import assess_moe_router_health

    balanced = [
        [0.70, 0.10, 0.10, 0.10],
        [0.10, 0.70, 0.10, 0.10],
        [0.10, 0.10, 0.70, 0.10],
        [0.10, 0.10, 0.10, 0.70],
    ]
    collapsed = [
        [0.97, 0.01, 0.01, 0.01],
        [0.97, 0.01, 0.01, 0.01],
        [0.97, 0.01, 0.01, 0.01],
        [0.97, 0.01, 0.01, 0.01],
    ]
    mask = [1.0, 1.0, 1.0, 1.0]

    for mat, expected in ((balanced, "BALANCED"), (collapsed, "EXPERT_COLLAPSE")):
        primary = rust_accelerator.compute_moe_router_health(
            mat, mask=mask, top_k=1, aux_loss_coef=0.01
        )
        was = rust_accelerator._RUST_AVAILABLE
        rust_accelerator._RUST_AVAILABLE = False
        try:
            fallback = rust_accelerator.compute_moe_router_health(
                mat, mask=mask, top_k=1, aux_loss_coef=0.01
            )
        finally:
            rust_accelerator._RUST_AVAILABLE = was

        assert np.allclose(
            primary["expert_load_fractions"],
            fallback["expert_load_fractions"],
            atol=1e-12,
        )
        assert np.allclose(
            primary["expert_mean_probs"], fallback["expert_mean_probs"], atol=1e-12
        )
        assert abs(primary["aux_loss_raw"] - fallback["aux_loss_raw"]) < 1e-12
        assert abs(primary["load_gini"] - fallback["load_gini"]) < 1e-12
        assert primary["dead_expert_indices"] == fallback["dead_expert_indices"]
        assert primary["verdict"] == fallback["verdict"] == expected

    rep_ok = assess_moe_router_health(balanced, top_k=1)
    assert rep_ok.verdict == "BALANCED"
    assert rep_ok.aux_loss_raw == pytest.approx(1.0)
    assert rep_ok.load_gini == pytest.approx(0.0)
    assert rep_ok.dead_expert_indices == []

    rep_bad = assess_moe_router_health(collapsed, top_k=1)
    assert rep_bad.verdict == "EXPERT_COLLAPSE"
    assert rep_bad.aux_loss_raw > 3.5
    assert rep_bad.dead_expert_indices == [1, 2, 3]

    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 34
    assert "compute_async_staleness_weights" in bench["kernels"]
    assert "compute_moe_router_health" in bench["kernels"]
    assert bench["kernels"]["compute_async_staleness_weights"]["max_abs_err"] <= 1e-9
    assert bench["kernels"]["compute_moe_router_health"]["max_abs_err"] <= 1e-9


def test_frontier_rl_async_staleness_and_benchmark_section_12(tmp_path) -> None:
    import torch
    import torch.nn as nn

    from stateset_agents.core.client_matter_sandbox import default_client_matter_tasks
    from stateset_agents.evaluation.rl_benchmark import (
        RLBenchmarkConfig,
        run_rl_benchmark,
    )
    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
    )

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.head = nn.Linear(16, 32)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.head(self.emb(input_ids))

    torch.manual_seed(17)
    model = _TinyLM()

    def _rollout_fn(m, _tok, _sb, r_idx, roll_idx):
        good = roll_idx % 2 == 0
        seq = [1, 2, 4, 6, 8, 10] if good else [1, 2, 20, 21, 22, 23]
        t = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            lp = torch.log_softmax(m(t)[:, :-1, :].float(), dim=-1)
            olp = (
                lp.gather(-1, t[:, 1:].unsqueeze(-1))
                .squeeze(-1)[0]
                .detach()
                .cpu()
                .tolist()
            )
        # Simulate heterogeneous async worker versions on round 2: lag 0, 1, 2, 6
        lags = [0, 1, 2, 6]
        pv = max(0, r_idx - lags[roll_idx % 4]) if r_idx >= 1 else 0
        if r_idx == 1 and roll_idx == 3:
            pv = -5  # lag = 6 > max_lag = 4 -> dropped by staleness gate
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[float(x) for x in olp],
            reward=0.9 if good else 0.1,
            policy_version=pv,
        )

    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            rollout_group_size=4,
            max_completion_length=16,
            seed=17,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=2,
        output_dir=tmp_path / "async_run",
        async_staleness_half_life=2.0,
        async_staleness_max_lag=4,
    )
    assert len(res.rounds) == 2
    assert res.rounds[0].async_staleness_verdict == "FRESH"
    assert res.rounds[1].async_staleness_dropped == 1
    assert res.rounds[1].async_staleness_mean_weight < 1.0
    assert res.rounds[1].async_staleness_verdict in {"STALE_WARN", "SYNC_REQUIRED"}

    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo",),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=False,
            include_rust_kernel_bench=False,
            include_turn_credit_ablation=False,
            include_opd_proof=False,
            include_sdpo_branching_proof=False,
            include_dynamic_replay_proof=False,
            include_constrained_pareto_proof=False,
            include_risk_tts_proof=False,
            include_arena_promotion_proof=False,
            include_preference_ensemble_proof=False,
            include_prm_mismatch_proof=False,
            include_async_moe_proof=True,
        ),
        output_dir=tmp_path / "sc_async_moe",
    )
    assert sc.async_moe_proof is not None
    assert sc.async_moe_proof.proof_passed is True
    assert sc.async_moe_proof.fresh_verdict == "FRESH"
    assert sc.async_moe_proof.mixed_verdict == "STALE_WARN"
    assert sc.async_moe_proof.stale_verdict == "SYNC_REQUIRED"
    assert sc.async_moe_proof.moe_pre_verdict == "EXPERT_COLLAPSE"
    assert sc.async_moe_proof.moe_post_verdict == "BALANCED"
    assert sc.async_moe_proof.moe_post_dead_experts == 0
    assert sc.async_moe_proof.moe_router_parameter_l2_delta > 0.0
    md = sc.render_markdown()
    assert "Disaggregated Async Policy-Lag Staleness Decay" in md


def test_weight_studio_rest_and_mcp_async_staleness_and_moe(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 63
    assert is_tool_read_only("studio_async_staleness") is True
    assert is_tool_read_only("studio_moe_router_health") is True

    app = create_studio_app(workspace_root=tmp_path)
    client = TestClient(app)

    st_req = {
        "policy_lags": [0, 1, 2, 6],
        "raw_advantages": [1.0, -1.0, 0.8, -0.8],
        "half_life": 2.0,
        "max_lag": 4.0,
    }
    r_st = client.post("/api/weight-studio/rl/async-staleness", json=st_req)
    assert r_st.status_code == 200, r_st.text
    assert r_st.json()["verdict"] == "STALE_WARN"
    assert r_st.json()["dropped_count"] == 1

    moe_req = {
        "router_probs": [
            [0.97, 0.01, 0.01, 0.01],
            [0.97, 0.01, 0.01, 0.01],
            [0.97, 0.01, 0.01, 0.01],
            [0.97, 0.01, 0.01, 0.01],
        ],
        "top_k": 1,
        "aux_loss_coef": 0.01,
    }
    r_moe = client.post("/api/weight-studio/rl/moe-router-health", json=moe_req)
    assert r_moe.status_code == 200, r_moe.text
    assert r_moe.json()["verdict"] == "EXPERT_COLLAPSE"
    assert r_moe.json()["dead_expert_indices"] == [1, 2, 3]

    for req_id, tool_name, arguments in (
        (80, "studio_async_staleness", st_req),
        (81, "studio_moe_router_health", moe_req),
    ):
        r_mcp = client.post(
            "/api/weight-studio/mcp",
            json={
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            },
        )
        assert r_mcp.status_code == 200
        res = r_mcp.json()["result"]
        assert res["isError"] is False

    stdio_st = mcp_server.studio_async_staleness(
        policy_lags=[0.0, 0.0, 0.0],
        raw_advantages=[1.0, -1.0, 0.5],
        workspace=str(tmp_path),
    )
    assert stdio_st["verdict"] == "FRESH"

    stdio_moe = mcp_server.studio_moe_router_health(
        router_probs=[
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ],
        top_k=1,
        workspace=str(tmp_path),
    )
    assert stdio_moe["verdict"] == "BALANCED"

    import typer.rich_utils as _ru
    from typer.testing import CliRunner

    from stateset_agents.cli import app as cli_app

    prev_width = _ru.MAX_WIDTH
    prev_ft = _ru.FORCE_TERMINAL
    _ru.MAX_WIDTH = 200
    _ru.FORCE_TERMINAL = False
    try:
        runner = CliRunner(
            env={
                "TERM": "xterm-256color",
                "COLUMNS": "200",
                "NO_COLOR": "1",
                "FORCE_COLOR": "0",
            }
        )
        r_help_rl = runner.invoke(cli_app, ["frontier-rl", "--help"])
        assert r_help_rl.exit_code == 0
        assert "--async-staleness-half-life" in r_help_rl.stdout
        assert "--async-staleness-max-lag" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--async-moe-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
