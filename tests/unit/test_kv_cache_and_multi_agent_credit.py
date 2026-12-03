"""Unit and integration tests for v1.13.0 KV-Cache Prefix-Sharing Scheduler,
Multi-Agent Tool-Dependency Credit Attribution & Rust Core v0.14.0 (30-kernel milestone).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_kv_cache_prefix_schedule_verdicts_and_rust_python_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.kv_and_multi_agent import (
        KVCacheScheduleConfig,
        schedule_kv_cache_rollouts,
    )

    with pytest.raises(ValueError, match="kv_budget_gb"):
        KVCacheScheduleConfig(kv_budget_gb=0.0)
    with pytest.raises(ValueError, match="critical_utilization"):
        KVCacheScheduleConfig(warn_utilization=0.85, critical_utilization=0.70)

    prompts = [8192.0, 8192.0, 6144.0, 6144.0, 4096.0]
    comps = [1024.0, 512.0, 768.0, 1024.0, 512.0]
    gids = [10, 10, 20, 20, 30]

    primary = rust_accelerator.compute_kv_cache_prefix_schedule(
        prompts,
        comps,
        prefix_group_ids=gids,
        kv_bytes_per_token=131072.0,
        kv_budget_gb=8.0,
        warn_utilization=0.75,
        critical_utilization=0.90,
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_kv_cache_prefix_schedule(
            prompts,
            comps,
            prefix_group_ids=gids,
            kv_bytes_per_token=131072.0,
            kv_budget_gb=8.0,
            warn_utilization=0.75,
            critical_utilization=0.90,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    for key in ("raw_tokens", "effective_tokens", "saved_tokens"):
        assert np.allclose(primary[key], fallback[key], atol=1e-12)
    assert primary["verdict"] == fallback["verdict"]
    assert primary["unique_prefix_groups"] == fallback["unique_prefix_groups"] == 3
    assert primary["max_safe_concurrency"] == fallback["max_safe_concurrency"]
    for key in (
        "raw_kv_gb",
        "effective_kv_gb",
        "prefix_saved_gb",
        "prefix_sharing_ratio",
        "raw_utilization",
        "effective_utilization",
        "recommended_batch_scale",
    ):
        assert primary[key] == pytest.approx(fallback[key], abs=1e-12)

    # Prefix sharing rescues 8x 8192-token rollouts inside 4 GiB KV pool
    shared = schedule_kv_cache_rollouts(
        [8192.0] * 8,
        [1024.0] * 8,
        prefix_group_ids=[1] * 8,
        kv_bytes_per_token=131072.0,
        kv_budget_gb=4.0,
    )
    assert shared.verdict == "KV_HEALTHY"
    assert shared.prefix_sharing_ratio > 0.75

    unshared = schedule_kv_cache_rollouts(
        [8192.0] * 8,
        [1024.0] * 8,
        prefix_group_ids=list(range(8)),
        kv_bytes_per_token=131072.0,
        kv_budget_gb=4.0,
    )
    assert unshared.verdict == "EVICT_OR_PREEMPT"
    assert unshared.recommended_batch_scale < 0.5


def test_multi_agent_credit_verdicts_and_rust_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.kv_and_multi_agent import (
        MultiAgentCreditConfig,
        attribute_multi_agent_credit,
    )

    with pytest.raises(ValueError, match="dependency_prop_alpha"):
        MultiAgentCreditConfig(dependency_prop_alpha=1.5)
    with pytest.raises(ValueError, match="free_rider_threshold"):
        MultiAgentCreditConfig(free_rider_threshold=0.8)

    local_r = [0.90, 0.70, 0.65, 0.10]
    dep = [
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.2],
        [0.0, 0.0, 0.0, 0.0],
    ]
    costs = [500.0, 800.0, 600.0, 300.0]

    primary = rust_accelerator.compute_multi_agent_credit(
        local_r,
        dependency_matrix=dep,
        team_reward=1.0,
        agent_token_costs=costs,
        dependency_prop_alpha=0.50,
        team_weight=0.60,
        free_rider_threshold=0.05,
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_multi_agent_credit(
            local_r,
            dependency_matrix=dep,
            team_reward=1.0,
            agent_token_costs=costs,
            dependency_prop_alpha=0.50,
            team_weight=0.60,
            free_rider_threshold=0.05,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    for key in (
        "credit_shares",
        "agent_credits",
        "agent_advantages",
        "upstream_influence",
        "cost_adjusted_efficiency",
    ):
        assert np.allclose(primary[key], fallback[key], atol=1e-12)
    assert primary["verdict"] == fallback["verdict"]
    assert primary["free_rider_indices"] == fallback["free_rider_indices"]
    assert primary["bottleneck_agent_index"] == fallback["bottleneck_agent_index"]
    assert primary["credit_gini"] == pytest.approx(fallback["credit_gini"], abs=1e-12)
    assert primary["credit_entropy"] == pytest.approx(
        fallback["credit_entropy"], abs=1e-12
    )
    assert abs(float(np.sum(primary["agent_advantages"]))) < 1e-12
    assert float(np.sum(primary["credit_shares"])) == pytest.approx(1.0, abs=1e-12)

    balanced = attribute_multi_agent_credit(
        [0.80, 0.85, 0.82, 0.80],
        dependency_matrix=[
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        team_reward=1.0,
    )
    assert balanced.verdict == "BALANCED_TEAM"
    assert not balanced.free_rider_indices

    imbal = attribute_multi_agent_credit(
        [0.95, 0.30, 0.25, 0.0],
        dependency_matrix=[
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        team_reward=1.0,
    )
    assert 3 in imbal.free_rider_indices
    assert imbal.bottleneck_agent_index == 0
    assert imbal.verdict in {"FREE_RIDER_WARN", "BOTTLENECK_COLLAPSE"}


def test_frontier_rl_kv_cache_and_benchmark_section_14(tmp_path) -> None:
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

    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.head = nn.Linear(8, 32)

        def forward(self, input_ids: torch.Tensor):
            return type("O", (), {"logits": self.head(self.emb(input_ids))})()

    torch.manual_seed(14)
    model = _ToyLM()

    def _rollout_fn(m, _tok, _sb, _r_idx, ro_idx):
        seq = [1, 2, 3, 4, 5, 6] if ro_idx == 0 else [1, 2, 3, 4, 7, 8]
        mask = [0, 0, 0, 0, 1, 1]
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
            seed=14,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "kv_rl",
        kv_cache_budget_gb=1.0,
        kv_bytes_per_token=131072.0,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].kv_cache_verdict == "KV_HEALTHY"
    assert res.rounds[0].kv_cache_utilization > 0.0
    assert res.rounds[0].kv_prefix_sharing_ratio > 0.0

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
            include_kv_multi_agent_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.kv_multi_agent_proof is not None
    assert sc.kv_multi_agent_proof.proof_passed is True
    assert sc.kv_multi_agent_proof.kv_shared_verdict == "KV_HEALTHY"
    assert sc.kv_multi_agent_proof.kv_unshared_verdict == "EVICT_OR_PREEMPT"
    assert sc.kv_multi_agent_proof.multi_agent_balanced_verdict == "BALANCED_TEAM"
    md = sc.render_markdown()
    assert (
        "KV-Cache Prefix-Sharing Scheduler & Multi-Agent Tool-Dependency Credit Proof"
        in md
    )


def test_weight_studio_rest_and_mcp_kv_schedule_and_multi_agent_credit(
    tmp_path,
) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 65
    assert is_tool_read_only("studio_kv_cache_schedule") is True
    assert is_tool_read_only("studio_multi_agent_credit") is True

    client = TestClient(create_studio_app(tmp_path))

    kv_req = {
        "prompt_tokens": [8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192],
        "completion_tokens": [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024],
        "prefix_group_ids": [1, 1, 1, 1, 1, 1, 1, 1],
        "kv_budget_gb": 4.0,
    }
    r_kv = client.post("/api/weight-studio/rl/kv-cache-schedule", json=kv_req)
    assert r_kv.status_code == 200, r_kv.text
    assert r_kv.json()["verdict"] == "KV_HEALTHY"
    assert r_kv.json()["prefix_sharing_ratio"] > 0.75

    ma_req = {
        "agent_local_rewards": [0.95, 0.30, 0.25, 0.0],
        "dependency_matrix": [
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        "team_reward": 1.0,
    }
    r_ma = client.post("/api/weight-studio/rl/multi-agent-credit", json=ma_req)
    assert r_ma.status_code == 200, r_ma.text
    assert 3 in r_ma.json()["free_rider_indices"]

    for req_id, tool_name, arguments in (
        (100, "studio_kv_cache_schedule", kv_req),
        (101, "studio_multi_agent_credit", ma_req),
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

    stdio_kv = mcp_server.studio_kv_cache_schedule(
        prompt_tokens=[8192.0] * 8,
        completion_tokens=[1024.0] * 8,
        prefix_group_ids=list(range(8)),
        kv_budget_gb=4.0,
        workspace=str(tmp_path),
    )
    assert stdio_kv["verdict"] == "EVICT_OR_PREEMPT"

    stdio_ma = mcp_server.studio_multi_agent_credit(
        agent_local_rewards=[0.80, 0.85, 0.82, 0.80],
        dependency_matrix=[
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        team_reward=1.0,
        workspace=str(tmp_path),
    )
    assert stdio_ma["verdict"] == "BALANCED_TEAM"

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
        assert "--kv-cache-budget-gb" in r_help_rl.stdout
        assert "--kv-bytes-per-token" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--kv-multi-agent-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
