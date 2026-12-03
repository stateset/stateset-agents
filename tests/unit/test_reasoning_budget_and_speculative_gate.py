"""Unit and integration tests for v1.12.0 Adaptive Reasoning-Budget Controller,
Speculative Draft-Verify Rollout Gate & Rust Core v0.13.0 (28 kernels).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_reasoning_budget_verdicts_and_rust_python_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.reasoning_and_speculative import (
        ReasoningBudgetConfig,
        evaluate_reasoning_budget,
    )

    with pytest.raises(ValueError, match="default_budget"):
        ReasoningBudgetConfig(default_budget=0.0)
    with pytest.raises(ValueError, match="efficiency_bonus_weight"):
        ReasoningBudgetConfig(efficiency_bonus_weight=1.5)

    thinking = [300.0, 512.0, 1400.0, 2200.0, 900.0]
    answers = [120.0, 140.0, 110.0, 70.0, 150.0]
    rewards = [1.0, 1.0, 1.0, 0.0, 0.0]

    primary = rust_accelerator.compute_reasoning_budget_efficiency(
        thinking,
        answer_tokens=answers,
        rewards=rewards,
        default_budget=1024.0,
        overthink_ratio_threshold=1.25,
        efficiency_bonus_weight=0.15,
        pass_threshold=0.5,
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_reasoning_budget_efficiency(
            thinking,
            answer_tokens=answers,
            rewards=rewards,
            default_budget=1024.0,
            overthink_ratio_threshold=1.25,
            efficiency_bonus_weight=0.15,
            pass_threshold=0.5,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    for key in ("utilizations", "think_shares", "efficiency_deltas", "shaped_rewards"):
        assert np.allclose(primary[key], fallback[key], atol=1e-12)
    assert primary["overthinking_mask"] == fallback["overthinking_mask"]
    assert primary["verdict"] == fallback["verdict"]
    for key in (
        "mean_thinking_tokens",
        "mean_utilization",
        "p95_utilization",
        "overthinking_fraction",
        "wasted_thinking_tokens",
        "wasted_thinking_fraction",
        "pass_rate",
        "mean_pass_thinking_tokens",
        "recommended_budget",
    ):
        assert primary[key] == pytest.approx(fallback[key], abs=1e-12)

    # Optimal vs Overthinking Collapse vs Under-Budgeted verdicts
    opt = evaluate_reasoning_budget(
        [300, 420, 500, 460],
        answer_tokens=[120, 130, 140, 125],
        rewards=[1.0, 1.0, 0.9, 0.85],
        default_budget=1024.0,
    )
    assert opt.verdict == "BUDGET_OPTIMAL"
    assert opt.overthinking_fraction == 0.0
    assert opt.shaped_rewards[0] > 1.0

    over = evaluate_reasoning_budget(
        [2100, 2450, 1900, 2300],
        answer_tokens=[80, 60, 90, 50],
        rewards=[0.0, 0.0, 1.0, 0.0],
        default_budget=1024.0,
    )
    assert over.verdict == "OVERTHINKING_COLLAPSE"
    assert over.overthinking_fraction == pytest.approx(1.0)
    assert over.wasted_thinking_fraction > 0.70
    assert over.recommended_budget < 1024.0

    under = evaluate_reasoning_budget(
        [980, 1010, 1020, 990],
        answer_tokens=[20, 10, 15, 20],
        rewards=[0.0, 0.0, 0.0, 0.2],
        default_budget=1024.0,
    )
    assert under.verdict == "UNDER_BUDGETED"
    assert under.recommended_budget > 1024.0


def test_speculative_rollout_gate_verdicts_and_rust_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.reasoning_and_speculative import (
        SpeculativeRolloutConfig,
        assess_speculative_rollout,
    )

    with pytest.raises(ValueError, match="target_cost_ratio"):
        SpeculativeRolloutConfig(target_cost_ratio=0.5)
    with pytest.raises(ValueError, match="max_draft_kl"):
        SpeculativeRolloutConfig(max_draft_kl=-0.1)

    acc = [4.0, 3.0, 2.0, 4.0, 1.0]
    prop = [4.0, 4.0, 4.0, 4.0, 4.0]
    d_ms = [1.2, 1.1, 1.3, 1.2, 1.4]
    t_ms = [5.0, 5.2, 4.9, 5.1, 5.0]
    kls = [0.02, 0.05, 0.10, 0.03, 0.14]

    primary = rust_accelerator.compute_speculative_rollout_gate(
        acc,
        prop,
        draft_step_ms=d_ms,
        target_verify_ms=t_ms,
        draft_kl_divs=kls,
        target_cost_ratio=4.0,
        min_acceptance_rate=0.45,
        min_speedup=1.20,
        max_draft_kl=0.25,
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_speculative_rollout_gate(
            acc,
            prop,
            draft_step_ms=d_ms,
            target_verify_ms=t_ms,
            draft_kl_divs=kls,
            target_cost_ratio=4.0,
            min_acceptance_rate=0.45,
            min_speedup=1.20,
            max_draft_kl=0.25,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    for key in ("step_acceptance_rates", "step_speedups"):
        assert np.allclose(primary[key], fallback[key], atol=1e-12)
    assert primary["verdict"] == fallback["verdict"]
    assert primary["recommended_draft_k"] == fallback["recommended_draft_k"]
    for key in (
        "mean_acceptance_rate",
        "mean_emitted_tokens",
        "realized_speedup",
        "mean_draft_kl",
        "max_draft_kl_observed",
    ):
        assert primary[key] == pytest.approx(fallback[key], abs=1e-12)

    fast = assess_speculative_rollout(
        [4, 4, 3, 4], [4, 4, 4, 4], draft_kl_divs=[0.01, 0.02, 0.02, 0.01]
    )
    assert fast.verdict == "SPEC_FAST"
    assert fast.realized_speedup > 2.0
    assert fast.recommended_draft_k >= 5

    degraded = assess_speculative_rollout(
        [2, 1, 2, 1], [4, 4, 4, 4], draft_kl_divs=[0.22, 0.28, 0.24, 0.26]
    )
    assert degraded.verdict == "SPEC_DEGRADED"
    assert degraded.recommended_draft_k == 2

    disabled = assess_speculative_rollout(
        [0, 1, 0, 0], [4, 4, 4, 4], draft_kl_divs=[0.80, 0.72, 0.90, 0.85]
    )
    assert disabled.verdict == "DISABLE_DRAFT"
    assert disabled.realized_speedup < 1.0
    assert disabled.recommended_draft_k == 0


def test_frontier_rl_reasoning_budget_and_benchmark_section_13(tmp_path) -> None:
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

    torch.manual_seed(13)
    model = _ToyLM()

    def _rollout_fn(m, _tok, sandbox, _r_idx, ro_idx):
        if ro_idx == 0:
            seq = [1, 2, 3, 4, 5, 6]
            mask = [0, 0, 1, 1, 1, 1]
            rew = 0.9
        else:
            seq = [1, 2] + [7, 8, 9, 10] * 4
            mask = [0, 0] + [1] * 16
            rew = 0.1
        t = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            lp = torch.log_softmax(m(t).logits[:, :-1, :], dim=-1)
            old_lp = lp.gather(-1, t[:, 1:].unsqueeze(-1)).squeeze(-1)[0].tolist()
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=mask,
            old_logprobs=[float(x) for x in old_lp],
            reward=rew,
        )

    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            rollout_group_size=2,
            max_completion_length=24,
            learning_rate=1e-2,
            seed=13,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )

    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "rb_rl",
        reasoning_target_budget=8.0,
        reasoning_efficiency_weight=0.15,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].reasoning_budget_verdict in {
        "BUDGET_OPTIMAL",
        "BUDGET_WARN",
        "OVERTHINKING_COLLAPSE",
        "UNDER_BUDGETED",
    }
    assert res.rounds[0].reasoning_budget_utilization > 0.0
    assert res.rounds[0].reasoning_recommended_budget > 0.0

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
            include_reasoning_spec_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.reasoning_spec_proof is not None
    assert sc.reasoning_spec_proof.proof_passed is True
    assert sc.reasoning_spec_proof.optimal_verdict == "BUDGET_OPTIMAL"
    assert sc.reasoning_spec_proof.overthink_verdict == "OVERTHINKING_COLLAPSE"
    assert sc.reasoning_spec_proof.spec_fast_verdict == "SPEC_FAST"
    assert sc.reasoning_spec_proof.spec_degraded_verdict == "SPEC_DEGRADED"
    assert sc.reasoning_spec_proof.spec_disable_verdict == "DISABLE_DRAFT"
    md = sc.render_markdown()
    assert (
        "Adaptive Reasoning-Budget Controller & Speculative Draft-Verify Rollout Gate Proof"
        in md
    )


def test_weight_studio_rest_and_mcp_reasoning_budget_and_speculative_gate(
    tmp_path,
) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 63
    assert is_tool_read_only("studio_reasoning_budget") is True
    assert is_tool_read_only("studio_speculative_gate") is True

    client = TestClient(create_studio_app(tmp_path))

    rb_req = {
        "thinking_tokens": [2100, 2450, 1900, 2300],
        "answer_tokens": [80, 60, 90, 50],
        "rewards": [0.0, 0.0, 1.0, 0.0],
        "default_budget": 1024.0,
    }
    r_rb = client.post("/api/weight-studio/rl/reasoning-budget", json=rb_req)
    assert r_rb.status_code == 200, r_rb.text
    assert r_rb.json()["verdict"] == "OVERTHINKING_COLLAPSE"

    sp_req = {
        "accepted_tokens": [4, 4, 3, 4],
        "proposed_tokens": [4, 4, 4, 4],
        "draft_kl_divs": [0.02, 0.01, 0.03, 0.02],
        "target_cost_ratio": 4.0,
    }
    r_sp = client.post("/api/weight-studio/rl/speculative-gate", json=sp_req)
    assert r_sp.status_code == 200, r_sp.text
    assert r_sp.json()["verdict"] == "SPEC_FAST"
    assert r_sp.json()["realized_speedup"] > 2.0

    for req_id, tool_name, arguments in (
        (90, "studio_reasoning_budget", rb_req),
        (91, "studio_speculative_gate", sp_req),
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

    stdio_rb = mcp_server.studio_reasoning_budget(
        thinking_tokens=[300, 420, 500],
        rewards=[1.0, 1.0, 0.9],
        default_budget=1024.0,
        workspace=str(tmp_path),
    )
    assert stdio_rb["verdict"] == "BUDGET_OPTIMAL"

    stdio_sp = mcp_server.studio_speculative_gate(
        accepted_tokens=[0, 1, 0, 0],
        proposed_tokens=[4, 4, 4, 4],
        draft_kl_divs=[0.8, 0.7, 0.9, 0.85],
        workspace=str(tmp_path),
    )
    assert stdio_sp["verdict"] == "DISABLE_DRAFT"
    assert stdio_sp["recommended_draft_k"] == 0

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
        assert "--reasoning-target-budget" in r_help_rl.stdout
        assert "--reasoning-efficiency-weight" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--reasoning-spec-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
