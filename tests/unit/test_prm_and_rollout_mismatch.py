"""Unit and integration tests for v1.10.0 PRM Multi-Step Beam Scoring & Early Pruning,
FP8/MXFP4 Rollout-vs-BF16 Trainer Mismatch Calibration (TIS) & Rust Core v0.11.0 (24 kernels).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_prm_beam_scoring_all_aggregations_and_rust_python_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.prm_and_mismatch import score_prm_beam

    step_scores = [
        [0.95, 0.94, 0.92, 0.96, 0.93, 0.95],  # clean high-scoring trajectory
        [0.90, 0.15, 0.80, 0.85, 0.70, 0.80],  # early error at step 1 -> pruned
        [0.12, 0.90, 0.90, 0.90, 0.90, 0.90],  # immediate error at step 0 -> pruned
        [0.88, 0.82, 0.20, 0.92, 0.91, 0.90],  # mid error at step 2 -> pruned
    ]
    step_mask = [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]

    for agg in ("product", "min", "geomean", "last", "discounted"):
        primary = rust_accelerator.compute_prm_beam_scores(
            step_scores,
            step_mask=step_mask,
            aggregation=agg,
            gamma=0.95,
            prune_threshold=0.25,
        )
        was = rust_accelerator._RUST_AVAILABLE
        rust_accelerator._RUST_AVAILABLE = False
        try:
            fallback = rust_accelerator.compute_prm_beam_scores(
                step_scores,
                step_mask=step_mask,
                aggregation=agg,
                gamma=0.95,
                prune_threshold=0.25,
            )
        finally:
            rust_accelerator._RUST_AVAILABLE = was

        assert np.allclose(
            primary["trajectory_scores"], fallback["trajectory_scores"], atol=1e-12
        )
        assert np.allclose(
            primary["min_step_scores"], fallback["min_step_scores"], atol=1e-12
        )
        assert np.allclose(
            primary["product_scores"], fallback["product_scores"], atol=1e-12
        )
        assert np.allclose(
            primary["geomean_scores"], fallback["geomean_scores"], atol=1e-12
        )
        assert primary["pruned_at_step"] == fallback["pruned_at_step"]
        assert primary["executed_steps"] == fallback["executed_steps"]
        assert (
            abs(
                primary["compute_savings_fraction"]
                - fallback["compute_savings_fraction"]
            )
            < 1e-12
        )

    # High-level wrapper with ragged inputs (automatically masked)
    ragged = [
        [0.95, 0.94, 0.92, 0.96],
        [0.12, 0.90, 0.90],
        [0.90, 0.15, 0.85, 0.80, 0.70],
    ]
    res = score_prm_beam(ragged, aggregation="product", prune_threshold=0.25, top_k=2)
    assert res.best_trajectory_index == 0
    assert res.top_k_indices[0] == 0
    assert len(res.top_k_indices) == 2
    assert res.pruned_at_step[0] == -1
    assert res.pruned_at_step[1] == 0
    assert res.pruned_at_step[2] == 1
    assert res.active_steps == [4, 3, 5]
    assert res.executed_steps == [4, 1, 2]
    assert res.compute_savings_fraction == pytest.approx(5.0 / 12.0)


def test_rollout_mismatch_calibration_verdicts_and_rust_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.prm_and_mismatch import assess_rollout_mismatch

    trainer = [
        [-1.0, -1.2, -0.8, -1.5, -1.1, -0.9],
        [-1.3, -0.7, -1.4, -1.0, -0.6, -1.2],
    ]
    mask = [
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    ]
    aligned_roll = [
        [-1.01, -1.21, -0.79, -1.51, -1.09, -0.91],
        [-1.31, -0.69, -1.41, -1.01, -0.61, -9.9],  # masked pad ignored
    ]
    warn_roll = [
        [-1.0, -1.31, -0.69, -1.61, -0.99, -1.01],
        [-1.3, -0.81, -1.29, -1.11, -0.49, -9.9],
    ]
    drift_roll = [
        [-1.0, -2.1, -1.6, -2.5, -0.4, -1.8],
        [-1.3, -1.6, -2.3, -1.9, -1.5, -9.9],
    ]

    for roll, expected_verdict in (
        (aligned_roll, "ALIGNED"),
        (warn_roll, "MISMATCH_WARN"),
        (drift_roll, "FALLBACK_BF16_ROLLOUT"),
    ):
        primary = rust_accelerator.compute_rollout_mismatch_calibration(
            trainer,
            roll,
            mask=mask,
            tis_cap=2.0,
            warn_p95_gap=0.08,
            critical_p95_gap=0.20,
        )
        was = rust_accelerator._RUST_AVAILABLE
        rust_accelerator._RUST_AVAILABLE = False
        try:
            fallback = rust_accelerator.compute_rollout_mismatch_calibration(
                trainer,
                roll,
                mask=mask,
                tis_cap=2.0,
                warn_p95_gap=0.08,
                critical_p95_gap=0.20,
            )
        finally:
            rust_accelerator._RUST_AVAILABLE = was

        assert np.allclose(primary["tis_weights"], fallback["tis_weights"], atol=1e-12)
        assert abs(primary["p95_abs_logp_gap"] - fallback["p95_abs_logp_gap"]) < 1e-12
        assert abs(primary["tis_ess_ratio"] - fallback["tis_ess_ratio"]) < 1e-12
        assert abs(primary["kl_forward_k3"] - fallback["kl_forward_k3"]) < 1e-12
        assert abs(primary["kl_reverse_k3"] - fallback["kl_reverse_k3"]) < 1e-12
        assert primary["verdict"] == fallback["verdict"] == expected_verdict
        assert primary["active_tokens"] == 9
        # Inactive mask positions must be exact 0.0
        assert primary["tis_weights"][0, 0] == 0.0
        assert primary["tis_weights"][1, 5] == 0.0

    rep = assess_rollout_mismatch(
        trainer, drift_roll, mask=mask, tis_cap=2.0, warn_p95_gap=0.08
    )
    assert rep.verdict == "FALLBACK_BF16_ROLLOUT"
    assert rep.tis_clipped_fraction > 0.0
    assert max(max(row) for row in rep.tis_weights) <= 2.0 + 1e-12
    assert "BF16" in rep.recommended_action

    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 24
    assert "compute_prm_beam_scores" in bench["kernels"]
    assert "compute_rollout_mismatch_calibration" in bench["kernels"]
    assert bench["kernels"]["compute_prm_beam_scores"]["max_abs_err"] <= 1e-9
    assert (
        bench["kernels"]["compute_rollout_mismatch_calibration"]["max_abs_err"] <= 1e-9
    )


def test_frontier_rl_rollout_mismatch_and_benchmark_section_11(tmp_path) -> None:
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

    torch.manual_seed(11)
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
        # Inject mild simulated FP8 rollout drift on odd rollouts
        drifted = [float(x) - (0.0 if good else 0.12) for x in olp]
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=drifted,
            reward=0.9 if good else 0.1,
            policy_version=r_idx,
            turn_process_rewards=[0.95, 0.92, 0.94] if good else [0.15, 0.80, 0.70],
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
            seed=11,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "mm_run",
        rollout_mismatch_warn_gap=0.08,
        rollout_mismatch_tis_cap=2.0,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].prm_prune_savings > 0.0
    assert res.rounds[0].rollout_mismatch_p95_gap > 0.08
    assert res.rounds[0].rollout_mismatch_verdict in {
        "MISMATCH_WARN",
        "FALLBACK_BF16_ROLLOUT",
    }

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
            include_prm_mismatch_proof=True,
        ),
        output_dir=tmp_path / "sc_prm_mm",
    )
    assert sc.prm_mismatch_proof is not None
    assert sc.prm_mismatch_proof.proof_passed is True
    assert sc.prm_mismatch_proof.prm_best_index == 0
    assert sc.prm_mismatch_proof.prm_compute_savings_fraction >= 0.45
    assert sc.prm_mismatch_proof.aligned_verdict == "ALIGNED"
    assert sc.prm_mismatch_proof.warn_verdict == "MISMATCH_WARN"
    assert sc.prm_mismatch_proof.fallback_verdict == "FALLBACK_BF16_ROLLOUT"
    assert sc.prm_mismatch_proof.tis_parameter_l2_delta > 0.0
    md = sc.render_markdown()
    assert "PRM Multi-Step Beam Early-Pruning" in md


def test_weight_studio_rest_and_mcp_prm_and_mismatch(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 53
    assert is_tool_read_only("studio_prm_beam") is True
    assert is_tool_read_only("studio_rollout_mismatch") is True

    app = create_studio_app(workspace_root=tmp_path)
    client = TestClient(app)

    prm_req = {
        "step_scores": [
            [0.95, 0.94, 0.92, 0.96],
            [0.90, 0.15, 0.85, 0.80],
        ],
        "aggregation": "product",
        "prune_threshold": 0.25,
        "top_k": 2,
    }
    r_prm = client.post("/api/weight-studio/rl/prm-beam", json=prm_req)
    assert r_prm.status_code == 200, r_prm.text
    assert r_prm.json()["best_trajectory_index"] == 0
    assert r_prm.json()["compute_savings_fraction"] > 0.0

    mm_req = {
        "trainer_logps": [[-1.0, -1.2, -0.8, -1.5]],
        "rollout_logps": [[-1.01, -1.19, -0.81, -1.49]],
        "tis_cap": 2.0,
        "warn_p95_gap": 0.08,
        "include_weights": True,
    }
    r_mm = client.post("/api/weight-studio/rl/rollout-mismatch", json=mm_req)
    assert r_mm.status_code == 200, r_mm.text
    assert r_mm.json()["verdict"] == "ALIGNED"
    assert "tis_weights" in r_mm.json()

    for req_id, tool_name, arguments in (
        (70, "studio_prm_beam", prm_req),
        (71, "studio_rollout_mismatch", mm_req),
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

    stdio_prm = mcp_server.studio_prm_beam(
        step_scores=[[0.95, 0.94, 0.92], [0.12, 0.90, 0.90]],
        aggregation="product",
        prune_threshold=0.25,
        workspace=str(tmp_path),
    )
    assert stdio_prm["best_trajectory_index"] == 0

    stdio_mm = mcp_server.studio_rollout_mismatch(
        trainer_logps=[[-1.0, -1.2, -0.8]],
        rollout_logps=[[-1.9, -2.1, -1.7]],
        tis_cap=2.0,
        warn_p95_gap=0.08,
        workspace=str(tmp_path),
    )
    assert stdio_mm["verdict"] == "FALLBACK_BF16_ROLLOUT"
