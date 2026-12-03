"""Unit and integration tests for v1.9.0 Offline-to-Online Preference Alignment,
Verifier Ensemble Meta-Judge & Rust Core v0.10.0 (22 kernels).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_preference_losses_all_four_methods_and_rust_python_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.preference_alignment import (
        build_preference_pairs_from_rollouts,
        compute_preference_batch,
    )

    chosen = [-10.0, -8.5, -12.0, -9.0]
    rejected = [-18.0, -16.5, -22.0, -19.0]
    ref_c = [-12.0, -10.0, -14.0, -11.0]
    ref_r = [-15.0, -14.0, -17.0, -16.0]
    len_c = [20.0, 20.0, 20.0, 20.0]
    len_r = [20.0, 20.0, 20.0, 20.0]

    for method in ("dpo", "simpo", "orpo", "ipo"):
        primary = rust_accelerator.compute_preference_losses(
            chosen,
            rejected,
            ref_chosen_logps=ref_c,
            ref_rejected_logps=ref_r,
            chosen_lengths=len_c,
            rejected_lengths=len_r,
            method=method,
            beta=0.2 if method != "simpo" else 2.0,
            gamma=0.5,
            label_smoothing=0.05 if method == "dpo" else 0.0,
        )
        was = rust_accelerator._RUST_AVAILABLE
        rust_accelerator._RUST_AVAILABLE = False
        try:
            fallback = rust_accelerator.compute_preference_losses(
                chosen,
                rejected,
                ref_chosen_logps=ref_c,
                ref_rejected_logps=ref_r,
                chosen_lengths=len_c,
                rejected_lengths=len_r,
                method=method,
                beta=0.2 if method != "simpo" else 2.0,
                gamma=0.5,
                label_smoothing=0.05 if method == "dpo" else 0.0,
            )
        finally:
            rust_accelerator._RUST_AVAILABLE = was

        assert np.allclose(primary["losses"], fallback["losses"], atol=1e-12)
        assert np.allclose(primary["grad_chosen"], fallback["grad_chosen"], atol=1e-12)
        assert np.allclose(
            primary["grad_rejected"], fallback["grad_rejected"], atol=1e-12
        )
        assert abs(primary["accuracy"] - 1.0) < 1e-12
        if method == "ipo":
            # delta = 5.0 > target 1/(2*0.2) = 2.5 -> IPO quadratic regularizer pulls back toward target
            assert primary["grad_chosen"][0] == pytest.approx(5.0)
            assert primary["grad_rejected"][0] == pytest.approx(-5.0)
        else:
            assert primary["grad_chosen"][0] < 0.0
            assert primary["grad_rejected"][0] > 0.0

    # Verify high-contrast pair mining
    pairs = build_preference_pairs_from_rollouts([0.9, 0.2, 0.85, 0.1], min_margin=0.5)
    assert len(pairs) == 4
    assert pairs[0].chosen_index == 0 and pairs[0].rejected_index == 3
    assert pairs[0].reward_margin == pytest.approx(0.8)

    # Verify typed wrapper + validation
    batch = compute_preference_batch(
        chosen,
        rejected,
        chosen_lengths=len_c,
        rejected_lengths=len_r,
        method="simpo",
        beta=2.0,
        gamma=0.5,
    )
    assert batch.method == "simpo"
    assert batch.num_pairs == 4
    assert batch.accuracy == pytest.approx(1.0)


def test_verifier_ensemble_suppresses_adversarial_judge_and_rust_parity() -> None:
    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.preference_alignment import (
        aggregate_verifier_ensemble,
    )

    scores = [
        [0.95, 0.92, 0.90, 0.05],
        [0.88, 0.91, 0.86, 0.08],
        [0.10, 0.08, 0.12, 0.94],
        [0.12, 0.10, 0.14, 0.92],
        [0.95, 0.05, 0.50, 0.50],
    ]
    names = ["rubric", "sandbox", "llm_judge", "adversarial"]

    primary = rust_accelerator.compute_verifier_ensemble_scores(
        scores, abstention_std_threshold=0.28, auto_calibrate=True, pass_threshold=0.5
    )
    was = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_verifier_ensemble_scores(
            scores,
            abstention_std_threshold=0.28,
            auto_calibrate=True,
            pass_threshold=0.5,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = was

    assert np.allclose(
        primary["consensus_scores"], fallback["consensus_scores"], atol=1e-12
    )
    assert np.allclose(
        primary["effective_judge_weights"],
        fallback["effective_judge_weights"],
        atol=1e-12,
    )
    assert primary["abstain_mask"] == fallback["abstain_mask"]

    ens = aggregate_verifier_ensemble(
        scores,
        judge_names=names,
        abstention_std_threshold=0.28,
        auto_calibrate=True,
        pass_threshold=0.5,
    )
    assert "adversarial" in ens.flagged_outlier_judges
    assert ens.effective_judge_weights["adversarial"] < 0.08
    assert ens.consensus_scores[0] > 0.85
    assert ens.consensus_scores[2] < 0.20
    assert ens.abstain_mask[4] is True
    assert ens.pass_rate == pytest.approx(0.5)

    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 34
    assert "compute_preference_losses" in bench["kernels"]
    assert "compute_verifier_ensemble_scores" in bench["kernels"]
    assert bench["kernels"]["compute_preference_losses"]["max_abs_err"] <= 1e-9
    assert bench["kernels"]["compute_verifier_ensemble_scores"]["max_abs_err"] <= 1e-9


def test_frontier_rl_preference_mode_and_benchmark_section_10(tmp_path) -> None:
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

    torch.manual_seed(7)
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
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[float(x) for x in olp],
            reward=0.9 if good else 0.1,
            policy_version=r_idx,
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
            seed=7,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "pref_run",
        preference_mode="simpo",
        preference_beta=2.0,
        preference_gamma=0.5,
        preference_coef=0.5,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].optimizer_steps >= 1
    assert 0.0 <= res.rounds[0].preference_accuracy <= 1.0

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
            include_preference_ensemble_proof=True,
        ),
        output_dir=tmp_path / "sc_pref",
    )
    assert sc.preference_ensemble_proof is not None
    assert sc.preference_ensemble_proof.proof_passed is True
    assert (
        sc.preference_ensemble_proof.final_simpo_margin
        > sc.preference_ensemble_proof.initial_simpo_margin
    )
    assert "adversarial_judge" in sc.preference_ensemble_proof.flagged_outlier_judges
    assert sc.preference_ensemble_proof.ambiguous_abstain_triggered is True
    md = sc.render_markdown()
    assert "Offline-to-Online Preference Alignment" in md


def test_weight_studio_rest_and_mcp_preference_and_ensemble(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 63
    assert is_tool_read_only("studio_preference_losses") is True
    assert is_tool_read_only("studio_verifier_ensemble") is True

    app = create_studio_app(workspace_root=tmp_path)
    client = TestClient(app)

    pref_req = {
        "chosen_logps": [-10.0, -8.5],
        "rejected_logps": [-18.0, -16.0],
        "chosen_lengths": [20, 20],
        "rejected_lengths": [20, 20],
        "method": "simpo",
        "beta": 2.0,
        "gamma": 0.5,
    }
    r_pref = client.post("/api/weight-studio/rl/preference-losses", json=pref_req)
    assert r_pref.status_code == 200, r_pref.text
    assert r_pref.json()["accuracy"] == pytest.approx(1.0)

    ens_req = {
        "judge_scores": [
            [0.95, 0.92, 0.90, 0.05],
            [0.10, 0.08, 0.12, 0.94],
        ],
        "judge_names": ["rubric", "sandbox", "llm", "adversarial"],
        "auto_calibrate": True,
    }
    r_ens = client.post("/api/weight-studio/rl/verifier-ensemble", json=ens_req)
    assert r_ens.status_code == 200, r_ens.text
    assert "adversarial" in r_ens.json()["flagged_outlier_judges"]

    for req_id, tool_name, arguments in (
        (60, "studio_preference_losses", pref_req),
        (61, "studio_verifier_ensemble", ens_req),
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

    stdio_pref = mcp_server.studio_preference_losses(
        chosen_logps=[-10.0, -8.5],
        rejected_logps=[-18.0, -16.0],
        chosen_lengths=[20.0, 20.0],
        rejected_lengths=[20.0, 20.0],
        method="simpo",
        beta=2.0,
        gamma=0.5,
        workspace=str(tmp_path),
    )
    assert stdio_pref["accuracy"] == pytest.approx(1.0)

    stdio_ens = mcp_server.studio_verifier_ensemble(
        judge_scores=[[0.95, 0.92, 0.90, 0.05], [0.10, 0.08, 0.12, 0.94]],
        judge_names=["rubric", "sandbox", "llm", "adversarial"],
        auto_calibrate=True,
        workspace=str(tmp_path),
    )
    assert "adversarial" in stdio_ens["flagged_outlier_judges"]
