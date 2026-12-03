"""Unit tests for v1.14 Context-Window Compaction Auditor & LoRA Plasticity Guard."""

from __future__ import annotations

import numpy as np
import pytest

from stateset_agents.core import rust_accelerator


def test_context_compaction_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.context_and_lora_plasticity import (
        ContextCompactionConfig,
        plan_context_compaction,
    )

    tokens = [600.0, 1400.0, 1300.0, 500.0, 1000.0, 400.0, 400.0, 400.0]
    rewards = [0.2, 0.0, 0.0, 1.0, 0.0, 0.95, 0.5, 0.8]
    novelty = [0.5, 0.05, 0.05, 0.95, 0.05, 0.90, 0.6, 0.8]

    primary = rust_accelerator.compute_context_compaction_plan(
        tokens,
        turn_reward_signals=rewards,
        turn_novelty_scores=novelty,
        context_budget_tokens=2500.0,
        recency_decay=0.85,
        pin_recent_turns=2,
        min_signal_retention=0.70,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_context_compaction_plan(
            tokens,
            turn_reward_signals=rewards,
            turn_novelty_scores=novelty,
            context_budget_tokens=2500.0,
            recency_decay=0.85,
            pin_recent_turns=2,
            min_signal_retention=0.70,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "COMPACT_TURNS"
    assert primary["keep_mask"] == fallback["keep_mask"]
    assert primary["compacted_turn_indices"] == fallback["compacted_turn_indices"]
    assert np.allclose(
        primary["importance_scores"], fallback["importance_scores"], atol=1e-12
    )
    assert np.allclose(
        primary["density_scores"], fallback["density_scores"], atol=1e-12
    )
    assert abs(primary["compression_ratio"] - fallback["compression_ratio"]) < 1e-12
    assert (
        abs(primary["retained_signal_ratio"] - fallback["retained_signal_ratio"])
        < 1e-12
    )

    fits = plan_context_compaction(
        tokens,
        turn_reward_signals=rewards,
        turn_novelty_scores=novelty,
        config=ContextCompactionConfig(context_budget_tokens=8192.0),
    )
    assert fits.verdict == "CONTEXT_FITS"
    assert fits.compacted_count == 0
    assert abs(fits.retained_signal_ratio - 1.0) < 1e-12

    compact = plan_context_compaction(
        tokens,
        turn_reward_signals=rewards,
        turn_novelty_scores=novelty,
        context_budget_tokens=2500.0,
    )
    assert compact.verdict == "COMPACT_TURNS"
    assert compact.keep_mask[0] is True
    assert compact.keep_mask[3] is True
    assert compact.keep_mask[5] is True
    assert compact.retained_tokens <= 2500.0
    assert compact.compression_ratio > 0.50
    assert compact.retained_signal_ratio >= 0.70
    assert "Compact" in compact.recommended_action

    overflow = plan_context_compaction(
        tokens,
        turn_reward_signals=rewards,
        turn_novelty_scores=novelty,
        context_budget_tokens=1000.0,
    )
    assert overflow.verdict == "OVERFLOW_DROP"
    assert "Context overflow" in overflow.recommended_action

    empty = plan_context_compaction([])
    assert empty.verdict == "CONTEXT_FITS"
    assert empty.num_turns == 0

    with pytest.raises(ValueError, match="context_budget_tokens"):
        ContextCompactionConfig(context_budget_tokens=0.0)


def test_lora_plasticity_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.context_and_lora_plasticity import (
        LoRAPlasticityConfig,
        audit_lora_plasticity,
    )

    sv_healthy = [
        [1.0, 0.45, 0.10, 0.05],
        [0.95, 0.40, 0.12, 0.04],
        [1.05, 0.50, 0.08, 0.03],
        [0.90, 0.42, 0.11, 0.05],
    ]
    base_norms = [28.0, 28.0, 28.0, 28.0]
    sensitivities = [1.0, 1.0, 1.0, 1.0]
    nominal = [4.0, 4.0, 4.0, 4.0]

    primary = rust_accelerator.compute_lora_plasticity_audit(
        sv_healthy,
        base_norms=base_norms,
        anchor_sensitivities=sensitivities,
        nominal_ranks=nominal,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_lora_plasticity_audit(
            sv_healthy,
            base_norms=base_norms,
            anchor_sensitivities=sensitivities,
            nominal_ranks=nominal,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "PLASTICITY_HEALTHY"
    assert np.allclose(
        primary["effective_ranks"], fallback["effective_ranks"], atol=1e-12
    )
    assert np.allclose(
        primary["rank_utilizations"], fallback["rank_utilizations"], atol=1e-12
    )
    assert np.allclose(
        primary["layer_forgetting_drifts"],
        fallback["layer_forgetting_drifts"],
        atol=1e-12,
    )
    assert (
        abs(primary["forgetting_risk_score"] - fallback["forgetting_risk_score"])
        < 1e-12
    )

    healthy = audit_lora_plasticity(
        sv_healthy,
        base_norms=base_norms,
        anchor_sensitivities=sensitivities,
        nominal_ranks=nominal,
        config=LoRAPlasticityConfig(),
    )
    assert healthy.verdict == "PLASTICITY_HEALTHY"
    assert abs(healthy.recommended_lr_scale - 1.0) < 1e-12

    saturated = audit_lora_plasticity(
        [[1.0, 1.0, 1.0, 1.0] for _ in range(4)],
        base_norms=[40.0] * 4,
        nominal_ranks=[4.0] * 4,
    )
    assert saturated.verdict == "RANK_SATURATED"
    assert saturated.saturated_layer_indices == [0, 1, 2, 3]
    assert saturated.recommended_ranks == [8.0, 8.0, 8.0, 8.0]
    assert "Increase LoRA rank" in saturated.recommended_action

    # Low utilization rank pruning branch
    pruned = audit_lora_plasticity(
        [[1.0, 0.0, 0.0, 0.0] for _ in range(4)],
        base_norms=[40.0] * 4,
        nominal_ranks=[16.0] * 4,
    )
    assert pruned.verdict == "PLASTICITY_HEALTHY"
    assert pruned.recommended_ranks == [8.0, 8.0, 8.0, 8.0]

    forgetting = audit_lora_plasticity(
        sv_healthy,
        delta_norms=[4.0] * 4,
        base_norms=[10.0] * 4,
        anchor_sensitivities=[1.5] * 4,
        nominal_ranks=[4.0] * 4,
    )
    assert forgetting.verdict == "FORGETTING_RISK"
    assert forgetting.forgetting_risk_score > 0.50
    assert forgetting.recommended_lr_scale < 0.75
    assert forgetting.drifting_layer_indices == [0, 1, 2, 3]
    assert "Scale adapter LR" in forgetting.recommended_action

    with pytest.raises(ValueError, match="rank_saturation_threshold"):
        LoRAPlasticityConfig(rank_saturation_threshold=0.05)


def test_benchmark_rust_kernels_includes_32_kernels() -> None:
    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 32
    assert "compute_context_compaction_plan" in bench["kernels"]
    assert "compute_lora_plasticity_audit" in bench["kernels"]
    assert bench["kernels"]["compute_context_compaction_plan"]["max_abs_err"] < 1e-11
    assert bench["kernels"]["compute_lora_plasticity_audit"]["max_abs_err"] < 1e-11


def test_frontier_rl_runner_and_benchmark_rl_context_lora_proof(tmp_path) -> None:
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

    torch.manual_seed(15)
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
            seed=15,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "ctx_lora_rl",
        context_budget_tokens=1024.0,
        lora_max_forgetting_drift=0.25,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].context_compaction_verdict == "CONTEXT_FITS"
    assert res.rounds[0].lora_plasticity_verdict in {
        "PLASTICITY_HEALTHY",
        "RANK_SATURATED",
        "FORGETTING_RISK",
    }
    assert res.rounds[0].lora_forgetting_risk >= 0.0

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
            include_context_lora_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.context_lora_proof is not None
    assert sc.context_lora_proof.proof_passed is True
    assert sc.context_lora_proof.context_compact_verdict == "COMPACT_TURNS"
    assert sc.context_lora_proof.context_overflow_verdict == "OVERFLOW_DROP"
    assert sc.context_lora_proof.lora_healthy_verdict == "PLASTICITY_HEALTHY"
    assert sc.context_lora_proof.lora_saturated_verdict == "RANK_SATURATED"
    assert sc.context_lora_proof.lora_forgetting_verdict == "FORGETTING_RISK"
    assert sc.context_lora_proof.lora_parameter_l2_delta > 0.0
    md = sc.render_markdown()
    assert (
        "Context-Window Compaction Auditor & LoRA Plasticity / Forgetting Guard Proof"
        in md
    )


def test_weight_studio_rest_mcp_and_cli_context_lora(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 61
    assert is_tool_read_only("studio_context_compaction") is True
    assert is_tool_read_only("studio_lora_plasticity") is True

    client = TestClient(create_studio_app(tmp_path))

    ctx_req = {
        "turn_tokens": [600, 1400, 1300, 500, 1000, 400, 400, 400],
        "turn_reward_signals": [0.2, 0.0, 0.0, 1.0, 0.0, 0.95, 0.5, 0.8],
        "turn_novelty_scores": [0.5, 0.05, 0.05, 0.95, 0.05, 0.90, 0.6, 0.8],
        "context_budget_tokens": 2500.0,
    }
    r_ctx = client.post("/api/weight-studio/rl/context-compaction", json=ctx_req)
    assert r_ctx.status_code == 200, r_ctx.text
    assert r_ctx.json()["verdict"] == "COMPACT_TURNS"
    assert r_ctx.json()["compression_ratio"] > 0.50

    lora_req = {
        "singular_values": [[1.0, 1.0, 1.0, 1.0] for _ in range(4)],
        "base_norms": [40.0, 40.0, 40.0, 40.0],
        "nominal_ranks": [4.0, 4.0, 4.0, 4.0],
    }
    r_lora = client.post("/api/weight-studio/rl/lora-plasticity", json=lora_req)
    assert r_lora.status_code == 200, r_lora.text
    assert r_lora.json()["verdict"] == "RANK_SATURATED"
    assert r_lora.json()["recommended_ranks"][0] == 8.0

    for req_id, tool_name, arguments in (
        (200, "studio_context_compaction", ctx_req),
        (201, "studio_lora_plasticity", lora_req),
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

    stdio_ctx = mcp_server.studio_context_compaction(
        turn_tokens=[600.0, 1400.0, 1300.0, 500.0, 400.0, 400.0],
        context_budget_tokens=1000.0,
        workspace=str(tmp_path),
    )
    assert stdio_ctx["verdict"] == "OVERFLOW_DROP"

    stdio_lora = mcp_server.studio_lora_plasticity(
        singular_values=[[1.0, 0.45, 0.10, 0.05] for _ in range(4)],
        delta_norms=[4.0, 4.0, 4.0, 4.0],
        base_norms=[10.0, 10.0, 10.0, 10.0],
        anchor_sensitivities=[1.5, 1.5, 1.5, 1.5],
        workspace=str(tmp_path),
    )
    assert stdio_lora["verdict"] == "FORGETTING_RISK"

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
        assert "--context-budget-tokens" in h1.output
        assert "--lora-max-forgetting-drift" in h1.output
        h2 = cli.invoke(cli_app, ["benchmark-rl", "--help"])
        assert h2.exit_code == 0
        assert "--context-lora-proof" in h2.output
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
