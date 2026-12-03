"""Unit tests for v1.16 Trajectory Diversity Mode-Collapse Guard & ZPD Curriculum Frontier."""

from __future__ import annotations

import numpy as np
import pytest

from stateset_agents.core import rust_accelerator


def test_trajectory_diversity_audit_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.diversity_and_curriculum import (
        TrajectoryDiversityConfig,
        audit_trajectory_diversity,
    )

    collapsed_embs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.999, 0.01, 0.0, 0.0],
        [0.998, -0.01, 0.0, 0.0],
        [0.997, 0.0, 0.01, 0.0],
    ]
    collapsed_rew = [0.25, 0.90, 0.40, 0.60]

    primary = rust_accelerator.compute_trajectory_diversity_audit(
        collapsed_embs,
        trajectory_rewards=collapsed_rew,
        dup_sim_threshold=0.92,
        collapse_dup_fraction=0.50,
        min_effective_diversity=0.35,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_trajectory_diversity_audit(
            collapsed_embs,
            trajectory_rewards=collapsed_rew,
            dup_sim_threshold=0.92,
            collapse_dup_fraction=0.50,
            min_effective_diversity=0.35,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "MODE_COLLAPSE"
    assert primary["keep_mask"] == fallback["keep_mask"]
    assert primary["duplicate_indices"] == fallback["duplicate_indices"]
    assert primary["unique_count"] == fallback["unique_count"] == 1
    assert primary["keep_mask"][1] is True  # Highest-reward sample kept
    assert np.allclose(primary["dedup_weights"], fallback["dedup_weights"], atol=1e-12)
    assert np.allclose(
        primary["max_neighbor_sims"], fallback["max_neighbor_sims"], atol=1e-12
    )
    assert (
        abs(primary["effective_unique_count"] - fallback["effective_unique_count"])
        < 1e-12
    )
    assert (
        abs(primary["mean_pairwise_similarity"] - fallback["mean_pairwise_similarity"])
        < 1e-12
    )

    healthy = audit_trajectory_diversity(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        trajectory_rewards=[0.8, 0.6, 0.4, 0.2],
        config=TrajectoryDiversityConfig(),
    )
    assert healthy.verdict == "DIVERSITY_HEALTHY"
    assert healthy.unique_count == 4
    assert abs(healthy.effective_unique_count - 4.0) < 1e-9
    assert abs(healthy.recommended_temp_scale - 1.0) < 1e-12
    assert "healthy" in healthy.recommended_action.lower()

    warn = audit_trajectory_diversity(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.999, 0.01, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        trajectory_rewards=[0.9, 0.4, 0.8, 0.7],
        dup_sim_threshold=0.92,
        collapse_dup_fraction=0.50,
    )
    assert warn.verdict == "REDUNDANCY_WARN"
    assert warn.unique_count == 3
    assert warn.duplicate_indices == [1]
    assert abs(warn.recommended_temp_scale - 1.15) < 1e-12
    assert "redundancy" in warn.recommended_action.lower()

    collapsed = audit_trajectory_diversity(
        collapsed_embs,
        trajectory_rewards=collapsed_rew,
    )
    assert collapsed.verdict == "MODE_COLLAPSE"
    assert abs(collapsed.recommended_temp_scale - 1.35) < 1e-12
    assert "Mode collapse" in collapsed.recommended_action

    empty = audit_trajectory_diversity([])
    assert empty.verdict == "DIVERSITY_HEALTHY"
    assert empty.num_trajectories == 0

    with pytest.raises(ValueError, match="dup_sim_threshold"):
        TrajectoryDiversityConfig(dup_sim_threshold=0.2)


def test_curriculum_frontier_schedule_rust_vs_python_exact_parity() -> None:
    from stateset_agents.training.diversity_and_curriculum import (
        CurriculumFrontierConfig,
        schedule_curriculum_frontier,
    )

    prs = [0.50, 0.45, 0.96, 0.01, 0.55]
    rvars = [0.25, 0.24, 0.02, 0.00, 0.24]
    atts = [6.0, 6.0, 10.0, 10.0, 5.0]
    stale = [2.0, 1.0, 0.0, 3.0, 2.0]

    primary = rust_accelerator.compute_curriculum_frontier_schedule(
        prs,
        task_reward_vars=rvars,
        task_attempts=atts,
        task_staleness_rounds=stale,
        mastery_threshold=0.90,
        stuck_threshold=0.05,
        min_attempts_for_retire=4.0,
        exploration_floor=0.02,
    )
    prev = rust_accelerator._RUST_AVAILABLE
    rust_accelerator._RUST_AVAILABLE = False
    try:
        fallback = rust_accelerator.compute_curriculum_frontier_schedule(
            prs,
            task_reward_vars=rvars,
            task_attempts=atts,
            task_staleness_rounds=stale,
            mastery_threshold=0.90,
            stuck_threshold=0.05,
            min_attempts_for_retire=4.0,
            exploration_floor=0.02,
        )
    finally:
        rust_accelerator._RUST_AVAILABLE = prev

    assert primary["verdict"] == fallback["verdict"] == "FRONTIER_OPTIMAL"
    assert primary["task_statuses"] == fallback["task_statuses"]
    assert primary["frontier_indices"] == fallback["frontier_indices"] == [0, 1, 4]
    assert primary["mastered_indices"] == fallback["mastered_indices"] == [2]
    assert primary["stuck_indices"] == fallback["stuck_indices"] == [3]
    assert np.allclose(
        primary["frontier_scores"], fallback["frontier_scores"], atol=1e-12
    )
    assert np.allclose(
        primary["sampling_probs"], fallback["sampling_probs"], atol=1e-12
    )
    assert abs(sum(primary["sampling_probs"]) - 1.0) < 1e-12
    assert abs(primary["expected_info_gain"] - fallback["expected_info_gain"]) < 1e-12

    optimal = schedule_curriculum_frontier(
        prs,
        task_reward_vars=rvars,
        task_attempts=atts,
        task_staleness_rounds=stale,
        config=CurriculumFrontierConfig(),
    )
    assert optimal.verdict == "FRONTIER_OPTIMAL"
    assert sum(optimal.sampling_probs[i] for i in optimal.frontier_indices) > 0.85
    assert optimal.sampling_probs[2] < 0.05
    assert "active ZPD" in optimal.recommended_action

    saturated = schedule_curriculum_frontier(
        [0.95, 0.98, 0.92, 0.50],
        task_attempts=[8, 8, 8, 6],
    )
    assert saturated.verdict == "SATURATED_EASY"
    assert len(saturated.mastered_indices) == 3
    assert "saturated" in saturated.recommended_action.lower()

    stuck = schedule_curriculum_frontier(
        [0.0, 0.01, 0.02, 0.50],
        task_attempts=[8, 8, 8, 6],
    )
    assert stuck.verdict == "STUCK_HARD"
    assert len(stuck.stuck_indices) == 3
    assert "stalled" in stuck.recommended_action.lower()

    empty = schedule_curriculum_frontier([])
    assert empty.verdict == "FRONTIER_OPTIMAL"
    assert empty.num_tasks == 0

    with pytest.raises(ValueError, match="mastery_threshold"):
        CurriculumFrontierConfig(mastery_threshold=0.3)


def test_benchmark_rust_kernels_includes_36_kernels() -> None:
    bench = rust_accelerator.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 36
    assert "compute_trajectory_diversity_audit" in bench["kernels"]
    assert "compute_curriculum_frontier_schedule" in bench["kernels"]
    assert bench["kernels"]["compute_trajectory_diversity_audit"]["max_abs_err"] < 1e-11
    assert (
        bench["kernels"]["compute_curriculum_frontier_schedule"]["max_abs_err"] < 1e-11
    )


def test_frontier_rl_runner_and_benchmark_rl_diversity_curriculum_proof(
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

    torch.manual_seed(17)
    model = _TinyLM()

    def _rollout_fn(m, _tok, _sb, _r_idx, ro_idx):
        seq = [1, 2, 3, 4, 5, 6 + ro_idx, 7 + ro_idx, 8 + ro_idx, 9, 10]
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
            seed=17,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout_fn,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        default_client_matter_tasks()[:1],
        rounds=1,
        output_dir=tmp_path / "div_cur_rl",
        diversity_dup_sim_threshold=0.92,
        curriculum_mastery_threshold=0.90,
    )
    assert len(res.rounds) == 1
    assert res.rounds[0].diversity_verdict in (
        "DIVERSITY_HEALTHY",
        "REDUNDANCY_WARN",
        "MODE_COLLAPSE",
    )
    assert res.rounds[0].curriculum_frontier_verdict == "FRONTIER_OPTIMAL"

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
            include_reward_hacking_sla_proof=False,
            include_diversity_curriculum_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.diversity_curriculum_proof is not None
    assert sc.diversity_curriculum_proof.proof_passed is True
    assert sc.diversity_curriculum_proof.diverse_verdict == "DIVERSITY_HEALTHY"
    assert sc.diversity_curriculum_proof.collapsed_verdict == "MODE_COLLAPSE"
    assert sc.diversity_curriculum_proof.collapsed_unique_count == 1
    assert sc.diversity_curriculum_proof.dedup_weighted_param_delta > 0.0
    assert (
        sc.diversity_curriculum_proof.curriculum_optimal_verdict == "FRONTIER_OPTIMAL"
    )
    assert sc.diversity_curriculum_proof.curriculum_frontier_prob_sum > 0.80
    assert (
        sc.diversity_curriculum_proof.curriculum_saturated_verdict == "SATURATED_EASY"
    )
    assert sc.diversity_curriculum_proof.curriculum_stuck_verdict == "STUCK_HARD"
    md = sc.render_markdown()
    assert (
        "Trajectory Diversity Collapse Guard & Verifiable ZPD Curriculum Frontier Proof"
        in md
    )


def test_weight_studio_rest_mcp_and_cli_diversity_curriculum(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    assert len(STUDIO_MCP_TOOLS) == 65
    assert is_tool_read_only("studio_trajectory_diversity") is True
    assert is_tool_read_only("studio_curriculum_frontier") is True

    client = TestClient(create_studio_app(tmp_path))

    div_req = {
        "trajectory_embeddings": [
            [1.0, 0.0, 0.0, 0.0],
            [0.999, 0.01, 0.0, 0.0],
            [0.998, -0.01, 0.0, 0.0],
            [0.997, 0.0, 0.01, 0.0],
        ],
        "trajectory_rewards": [0.25, 0.90, 0.40, 0.60],
        "dup_sim_threshold": 0.92,
    }
    r_div = client.post("/api/weight-studio/rl/trajectory-diversity", json=div_req)
    assert r_div.status_code == 200, r_div.text
    assert r_div.json()["verdict"] == "MODE_COLLAPSE"
    assert r_div.json()["unique_count"] == 1

    cur_req = {
        "task_pass_rates": [0.50, 0.45, 0.96, 0.01, 0.55],
        "task_attempts": [6, 6, 10, 10, 5],
        "mastery_threshold": 0.90,
    }
    r_cur = client.post("/api/weight-studio/rl/curriculum-frontier", json=cur_req)
    assert r_cur.status_code == 200, r_cur.text
    assert r_cur.json()["verdict"] == "FRONTIER_OPTIMAL"
    assert r_cur.json()["mastered_indices"] == [2]
    assert r_cur.json()["stuck_indices"] == [3]

    for req_id, tool_name, arguments in (
        (310, "studio_trajectory_diversity", div_req),
        (311, "studio_curriculum_frontier", cur_req),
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

    stdio_div = mcp_server.studio_trajectory_diversity(
        trajectory_embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        workspace=str(tmp_path),
    )
    assert stdio_div["verdict"] == "DIVERSITY_HEALTHY"

    stdio_cur = mcp_server.studio_curriculum_frontier(
        task_pass_rates=[0.5, 0.45, 0.95],
        task_attempts=[6, 6, 8],
        workspace=str(tmp_path),
    )
    assert stdio_cur["verdict"] == "FRONTIER_OPTIMAL"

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
        assert "--diversity-dup-sim-threshold" in h1.output
        assert "--curriculum-mastery-threshold" in h1.output
        h2 = cli.invoke(cli_app, ["benchmark-rl", "--help"])
        assert h2.exit_code == 0
        assert "--diversity-curriculum-proof" in h2.output
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
