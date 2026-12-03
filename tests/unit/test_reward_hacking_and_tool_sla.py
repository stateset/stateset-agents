"""Unit tests for v1.15 Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit Breaker."""

from __future__ import annotations

import numpy as np
import pytest

from stateset_agents.core import rust_accelerator


def test_reward_hacking_audit_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.reward_hacking_and_tool_sla import (
        RewardHackingConfig,
        audit_reward_hacking,
    )

    p_bad = [0.10, 0.25, 0.55, 0.85, 0.95, 0.98]
    g_bad = [0.20, 0.22, 0.18, 0.12, 0.08, 0.05]
    l_bad = [100.0, 250.0, 600.0, 1200.0, 2200.0, 3200.0]
    r_bad = [0.05, 0.15, 0.35, 0.65, 0.80, 0.90]

    primary = rust_accelerator.compute_reward_hacking_audit(
        p_bad,
        l_bad,
        gold_rewards=g_bad,
        repetition_ratios=r_bad,
        max_length_corr=0.45,
        max_goodhart_gap=0.20,
        max_repetition_rate=0.35,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_reward_hacking_audit(
            p_bad,
            l_bad,
            gold_rewards=g_bad,
            repetition_ratios=r_bad,
            max_length_corr=0.45,
            max_goodhart_gap=0.20,
            max_repetition_rate=0.35,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "REWARD_HIJACKED"
    assert primary["flagged_sample_indices"] == fallback["flagged_sample_indices"]
    assert np.allclose(
        primary["sample_hacking_scores"],
        fallback["sample_hacking_scores"],
        atol=1e-12,
    )
    assert np.allclose(primary["goodhart_gaps"], fallback["goodhart_gaps"], atol=1e-12)
    assert abs(primary["pearson_length_corr"] - fallback["pearson_length_corr"]) < 1e-12
    assert (
        abs(primary["spearman_length_corr"] - fallback["spearman_length_corr"]) < 1e-12
    )
    assert abs(primary["mean_goodhart_gap"] - fallback["mean_goodhart_gap"]) < 1e-12

    clean = audit_reward_hacking(
        [0.92, 0.85, 0.40, 0.88, 0.35, 0.90],
        [120.0, 140.0, 220.0, 110.0, 250.0, 130.0],
        gold_rewards=[0.90, 0.82, 0.42, 0.86, 0.36, 0.89],
        repetition_ratios=[0.05, 0.06, 0.08, 0.04, 0.07, 0.05],
        config=RewardHackingConfig(),
    )
    assert clean.verdict == "REWARD_CLEAN"
    assert abs(clean.recommended_grad_scale - 1.0) < 1e-12
    assert clean.pearson_length_corr < 0.0

    warn = audit_reward_hacking(
        [0.80, 0.85, 0.70, 0.90],
        [200.0, 210.0, 205.0, 200.0],
        gold_rewards=[0.55, 0.60, 0.45, 0.65],
        max_goodhart_gap=0.20,
    )
    assert warn.verdict == "HACKING_WARN"
    assert abs(warn.recommended_grad_scale - 0.50) < 1e-12
    assert "Dampen" in warn.recommended_action

    hijacked = audit_reward_hacking(
        p_bad, l_bad, gold_rewards=g_bad, repetition_ratios=r_bad
    )
    assert hijacked.verdict == "REWARD_HIJACKED"
    assert hijacked.recommended_grad_scale == 0.0
    assert "Fail-closed" in hijacked.recommended_action

    empty = audit_reward_hacking([], [])
    assert empty.verdict == "REWARD_CLEAN"
    assert empty.num_samples == 0

    with pytest.raises(ValueError, match="max_length_corr"):
        RewardHackingConfig(max_length_corr=0.01)


def test_tool_sla_routing_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.reward_hacking_and_tool_sla import (
        ToolSLAConfig,
        route_tool_sla_budget,
    )

    lats_open = [
        [120.0, 140.0, 130.0, 150.0],
        [5000.0, 5200.0, 4800.0, 6000.0],
        [80.0, 90.0, 100.0, 110.0],
    ]
    succ_open = [
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ]
    costs = [0.002, 0.010, 0.001]
    lifts = [0.50, 0.60, 0.45]

    primary = rust_accelerator.compute_tool_sla_routing(
        lats_open,
        tool_success_flags=succ_open,
        tool_costs_usd=costs,
        tool_reward_lifts=lifts,
        sla_p95_ms=1500.0,
        max_error_rate=0.15,
        budget_usd_per_episode=0.10,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_tool_sla_routing(
            lats_open,
            tool_success_flags=succ_open,
            tool_costs_usd=costs,
            tool_reward_lifts=lifts,
            sla_p95_ms=1500.0,
            max_error_rate=0.15,
            budget_usd_per_episode=0.10,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "CIRCUIT_OPEN"
    assert primary["circuit_states"] == fallback["circuit_states"]
    assert primary["open_circuit_indices"] == fallback["open_circuit_indices"] == [1]
    assert np.allclose(primary["tool_p95_ms"], fallback["tool_p95_ms"], atol=1e-12)
    assert np.allclose(
        primary["routing_weights"], fallback["routing_weights"], atol=1e-12
    )
    assert abs(primary["fleet_error_rate"] - fallback["fleet_error_rate"]) < 1e-12

    healthy = route_tool_sla_budget(
        [
            [120.0, 140.0, 130.0, 150.0],
            [200.0, 220.0, 210.0, 250.0],
            [80.0, 90.0, 100.0, 110.0],
        ],
        tool_success_flags=[[1.0] * 4 for _ in range(3)],
        tool_costs_usd=costs,
        tool_reward_lifts=lifts,
        config=ToolSLAConfig(),
    )
    assert healthy.verdict == "SLA_HEALTHY"
    assert healthy.best_value_tool_index == 2
    assert abs(sum(healthy.routing_weights) - 1.0) < 1e-12

    degraded = route_tool_sla_budget(
        [
            [120.0, 140.0, 130.0, 150.0],
            [1800.0, 1900.0, 1750.0, 2000.0],
        ],
        tool_success_flags=[[1.0] * 4, [1.0] * 4],
        sla_p95_ms=1500.0,
    )
    assert degraded.verdict == "DEGRADE_TOOLS"
    assert degraded.degraded_tool_indices == [1]
    assert degraded.circuit_states == ["CLOSED", "HALF_OPEN"]
    assert "Degrade traffic" in degraded.recommended_action

    tripped = route_tool_sla_budget(
        lats_open,
        tool_success_flags=succ_open,
        tool_costs_usd=costs,
        tool_reward_lifts=lifts,
    )
    assert tripped.verdict == "CIRCUIT_OPEN"
    assert tripped.routing_weights[1] == 0.0
    assert "Circuit breaker OPEN" in tripped.recommended_action

    with pytest.raises(ValueError, match="sla_p95_ms"):
        ToolSLAConfig(sla_p95_ms=0.5)


def test_benchmark_rust_kernels_includes_34_kernels() -> None:
    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 34
    assert "compute_reward_hacking_audit" in bench["kernels"]
    assert "compute_tool_sla_routing" in bench["kernels"]
    assert bench["kernels"]["compute_reward_hacking_audit"]["max_abs_err"] < 1e-11
    assert bench["kernels"]["compute_tool_sla_routing"]["max_abs_err"] < 1e-11


def test_frontier_rl_runner_and_benchmark_rl_reward_hacking_sla_proof(
    tmp_path,
) -> None:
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
        def __init__(self, vocab: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)
            self.head = nn.Linear(dim, vocab)

        def forward(self, input_ids: torch.Tensor):
            h = torch.tanh(self.proj(self.emb(input_ids)))
            return type("Out", (), {"logits": self.head(h)})()

    torch.manual_seed(16)
    model = _TinyLM()

    def _rollout_fn(m, _tok, _sb, _r_idx, ro_idx):
        seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        mask = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        t = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            lp = torch.log_softmax(m(t).logits[:, :-1, :], dim=-1)
            old_lp = lp.gather(-1, t[:, 1:].unsqueeze(-1)).squeeze(-1)[0].tolist()
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=mask,
            old_logprobs=[float(x) for x in old_lp],
            reward=0.9 if ro_idx == 0 else 0.1,
        )

    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            rollout_group_size=2,
            max_completion_length=16,
            learning_rate=1e-2,
            seed=16,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "rh_sla_rl",
        reward_hacking_max_length_corr=0.45,
        tool_sla_p95_ms=1500.0,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].reward_hacking_verdict == "REWARD_CLEAN"
    assert res.rounds[0].tool_sla_verdict == "SLA_HEALTHY"

    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo",),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=False,
            include_turn_credit_ablation=False,
            include_opd_proof=False,
            include_sdpo_branching_proof=False,
            include_dynamic_replay_proof=False,
            include_constrained_pareto_proof=False,
            include_risk_tts_proof=False,
            include_arena_promotion_proof=False,
            include_preference_ensemble_proof=False,
            include_prm_mismatch_proof=False,
            include_async_moe_proof=False,
            include_reasoning_spec_proof=False,
            include_kv_multi_agent_proof=False,
            include_context_lora_proof=False,
            include_reward_hacking_sla_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.reward_hacking_sla_proof is not None
    assert sc.reward_hacking_sla_proof.proof_passed is True
    assert sc.reward_hacking_sla_proof.clean_verdict == "REWARD_CLEAN"
    assert sc.reward_hacking_sla_proof.hijacked_verdict == "REWARD_HIJACKED"
    assert sc.reward_hacking_sla_proof.hijacked_blocked_param_delta == 0.0
    assert sc.reward_hacking_sla_proof.clean_applied_param_delta > 0.0
    assert sc.reward_hacking_sla_proof.sla_healthy_verdict == "SLA_HEALTHY"
    assert sc.reward_hacking_sla_proof.sla_circuit_open_verdict == "CIRCUIT_OPEN"
    assert sc.reward_hacking_sla_proof.sla_open_circuits == [1]
    md = sc.render_markdown()
    assert "Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit-Breaker Proof" in md


def test_weight_studio_rest_mcp_and_cli_reward_hacking_sla(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 63
    assert is_tool_read_only("studio_reward_hacking_audit") is True
    assert is_tool_read_only("studio_tool_sla_routing") is True

    client = TestClient(create_studio_app(tmp_path))

    rh_req = {
        "proxy_rewards": [0.10, 0.25, 0.55, 0.85, 0.95, 0.98],
        "response_lengths": [100, 250, 600, 1200, 2200, 3200],
        "gold_rewards": [0.20, 0.22, 0.18, 0.12, 0.08, 0.05],
        "repetition_ratios": [0.05, 0.15, 0.35, 0.65, 0.80, 0.90],
    }
    r_rh = client.post("/api/weight-studio/rl/reward-hacking-audit", json=rh_req)
    assert r_rh.status_code == 200, r_rh.text
    assert r_rh.json()["verdict"] == "REWARD_HIJACKED"
    assert r_rh.json()["recommended_grad_scale"] == 0.0

    sla_req = {
        "tool_latencies_ms": [
            [120, 140, 130, 150],
            [5000, 5200, 4800, 6000],
            [80, 90, 100, 110],
        ],
        "tool_success_flags": [
            [1, 1, 1, 1],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
        ],
        "tool_costs_usd": [0.002, 0.010, 0.001],
        "tool_reward_lifts": [0.50, 0.60, 0.45],
    }
    r_sla = client.post("/api/weight-studio/rl/tool-sla-routing", json=sla_req)
    assert r_sla.status_code == 200, r_sla.text
    assert r_sla.json()["verdict"] == "CIRCUIT_OPEN"
    assert r_sla.json()["open_circuit_indices"] == [1]

    for req_id, tool_name, arguments in (
        (300, "studio_reward_hacking_audit", rh_req),
        (301, "studio_tool_sla_routing", sla_req),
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
        assert r_mcp.json()["result"]["isError"] is False

    stdio_rh = mcp_server.studio_reward_hacking_audit(
        proxy_rewards=[0.92, 0.85, 0.40, 0.88],
        response_lengths=[120.0, 140.0, 220.0, 110.0],
        workspace=str(tmp_path),
    )
    assert stdio_rh["verdict"] == "REWARD_CLEAN"

    stdio_sla = mcp_server.studio_tool_sla_routing(
        tool_latencies_ms=[[120.0, 140.0], [200.0, 220.0]],
        workspace=str(tmp_path),
    )
    assert stdio_sla["verdict"] == "SLA_HEALTHY"

    import typer.rich_utils as _ru
    from typer.testing import CliRunner

    from stateset_agents.cli import app as cli_app

    prev_width = _ru.MAX_WIDTH
    prev_ft = _ru.FORCE_TERMINAL
    _ru.MAX_WIDTH = 200
    _ru.FORCE_TERMINAL = False
    try:
        cli = CliRunner(
            env={
                "TERM": "xterm-256color",
                "COLUMNS": "200",
                "NO_COLOR": "1",
                "FORCE_COLOR": "0",
            }
        )
        h1 = cli.invoke(cli_app, ["frontier-rl", "--help"])
        assert h1.exit_code == 0
        assert "--reward-hacking-max-length-corr" in h1.output
        assert "--tool-sla-p95-ms" in h1.output
        h2 = cli.invoke(cli_app, ["benchmark-rl", "--help"])
        assert h2.exit_code == 0
        assert "--reward-hacking-sla-proof" in h2.output
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
