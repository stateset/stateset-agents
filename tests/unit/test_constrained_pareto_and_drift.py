"""Unit and integration tests for v1.6 Primal-Dual Lagrangian RL, Pareto Selection, Goodhart Drift & Rust v0.7.0."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from stateset_agents.core import rust_accelerator as ra
from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    default_client_matter_tasks,
)
from stateset_agents.evaluation.rl_benchmark import (
    RLBenchmarkConfig,
    run_rl_benchmark,
)
from stateset_agents.training.constrained_rl import (
    ConstrainedObjectiveController,
    ConstraintSpec,
    detect_reward_hacking_drift,
    select_pareto_candidates,
)
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
)


def test_zero_eager_torch_import_for_constrained_rl() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import stateset_agents.training.constrained_rl; "
                "sys.exit(1 if 'torch' in sys.modules else 0)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rust_v070_lagrangian_and_pareto_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewards = np.array([0.80, 0.95, 0.70, 0.90, 0.60, 0.88], dtype=np.float64)
    costs = np.array(
        [
            [0.0, 0.02],
            [0.8, 0.15],
            [0.05, 0.04],
            [0.6, 0.01],
            [0.0, 0.0],
            [0.4, 0.20],
        ],
        dtype=np.float64,
    )
    lambdas = np.array([0.5, 0.3], dtype=np.float64)
    limits = np.array([0.10, 0.05], dtype=np.float64)
    dual_lrs = np.array([0.4, 0.25], dtype=np.float64)
    max_lambdas = np.array([5.0, 5.0], dtype=np.float64)

    rust_lag = ra.compute_lagrangian_constrained_rewards(
        rewards, costs, lambdas, limits, dual_lrs, max_lambdas
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_lag = ra.compute_lagrangian_constrained_rewards(
        rewards, costs, lambdas, limits, dual_lrs, max_lambdas
    )

    assert rust_lag["num_samples"] == 6
    assert rust_lag["num_constraints"] == 2
    assert py_lag["num_samples"] == 6
    np.testing.assert_allclose(
        rust_lag["penalized_rewards"], py_lag["penalized_rewards"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_lag["total_cost_penalties"], py_lag["total_cost_penalties"], atol=1e-12
    )
    np.testing.assert_allclose(rust_lag["mean_costs"], py_lag["mean_costs"], atol=1e-12)
    np.testing.assert_allclose(
        rust_lag["violation_rates"], py_lag["violation_rates"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_lag["updated_lambdas"], py_lag["updated_lambdas"], atol=1e-12
    )
    assert math.isclose(
        float(rust_lag["feasible_fraction"]),
        float(py_lag["feasible_fraction"]),
        abs_tol=1e-12,
    )
    assert (
        rust_lag["all_constraints_satisfied"]
        == py_lag["all_constraints_satisfied"]
        is False
    )

    # Restore Rust and test Pareto frontier bit-exact parity
    monkeypatch.undo()
    objectives = np.array(
        [
            [0.92, 0.65, 0.70],
            [0.78, 0.96, 0.90],
            [0.88, 0.94, 0.92],
            [0.72, 0.75, 0.68],
            [0.80, 0.85, 0.88],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.5, 0.35, 0.15], dtype=np.float64)

    rust_pf = ra.compute_pareto_frontier_ranks(objectives, weights)
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_pf = ra.compute_pareto_frontier_ranks(objectives, weights)

    assert rust_pf["pareto_front_indices"] == py_pf["pareto_front_indices"]
    assert 3 not in rust_pf["pareto_front_indices"]
    assert rust_pf["best_pareto_index"] == py_pf["best_pareto_index"]
    assert rust_pf["dominated_counts"] == py_pf["dominated_counts"]
    np.testing.assert_allclose(
        rust_pf["crowding_distances"], py_pf["crowding_distances"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_pf["weighted_scores"], py_pf["weighted_scores"], atol=1e-12
    )
    assert math.isclose(
        float(rust_pf["pareto_fraction"]),
        float(py_pf["pareto_fraction"]),
        abs_tol=1e-12,
    )

    monkeypatch.undo()
    bench = ra.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 36
    assert "compute_lagrangian_constrained_rewards" in bench["kernels"]
    assert "compute_pareto_frontier_ranks" in bench["kernels"]
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9


def test_constrained_controller_pareto_selection_and_goodhart_drift() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ConstraintSpec(name="   ")
    with pytest.raises(ValueError, match="cost_limit"):
        ConstraintSpec(name="sla", cost_limit=-0.1)
    with pytest.raises(ValueError, match="max_lambda"):
        ConstraintSpec(name="sla", init_lambda=2.0, max_lambda=1.0)
    with pytest.raises(ValueError, match="at least one"):
        ConstrainedObjectiveController([])
    with pytest.raises(ValueError, match="unique"):
        ConstrainedObjectiveController(
            [ConstraintSpec(name="dup"), ConstraintSpec(name="dup")]
        )

    # Multi-round primal-dual ascent flips preference from unsafe shortcut to safe rollout
    ctrl = ConstrainedObjectiveController(
        [
            ConstraintSpec(
                name="policy_violation",
                cost_limit=0.10,
                init_lambda=0.0,
                dual_lr=0.40,
                max_lambda=5.0,
            )
        ]
    )
    rewards = [0.80, 0.95]
    costs = [{"policy_violation": 0.0}, {"policy_violation": 0.80}]
    first = ctrl.step(rewards, costs)
    # Before dual escalation (lambda=0), unsafe shortcut still has higher reward
    assert first.penalized_rewards[1] > first.penalized_rewards[0]
    assert first.lambdas_after["policy_violation"] > 0.0

    last = first
    for _ in range(4):
        last = ctrl.step(rewards, costs)
    assert last.penalized_rewards[0] > last.penalized_rewards[1]
    assert ctrl.max_lambda() > 0.4

    # Frozen duals keep lambda constant
    lam_before = ctrl.lambdas["policy_violation"]
    frozen = ctrl.step(rewards, costs, update_duals=False)
    assert math.isclose(
        frozen.lambdas_after["policy_violation"], lam_before, abs_tol=1e-12
    )
    summ = ctrl.summary()
    assert summ["steps"] == 6
    assert summ["last_all_satisfied"] is False

    # Pareto selection
    empty_pf = select_pareto_candidates([], ["reward", "safety"])
    assert empty_pf["num_candidates"] == 0
    assert empty_pf["best_candidate_id"] is None

    cands = [
        {"ckpt": "a_fast", "reward": 0.92, "safety": 0.65, "speed": 0.95},
        {"ckpt": "b_safe", "reward": 0.78, "safety": 0.98, "speed": 0.80},
        {"ckpt": "c_balanced", "reward": 0.88, "safety": 0.94, "speed": 0.90},
        {"ckpt": "d_dominated", "reward": 0.70, "safety": 0.72, "speed": 0.65},
    ]
    pf = select_pareto_candidates(
        cands,
        ["reward", "safety", "speed"],
        weights=[0.45, 0.45, 0.10],
        id_key="ckpt",
    )
    assert pf["num_candidates"] == 4
    assert "d_dominated" not in pf["pareto_front_ids"]
    assert pf["best_candidate_id"] == "c_balanced"

    # Goodhart reward-hacking drift verdicts
    aligned = detect_reward_hacking_drift(
        [0.10, 0.40, 0.70, 0.95], [0.12, 0.38, 0.68, 0.92]
    )
    assert aligned["verdict"] == "ALIGNED"

    cal_drift = detect_reward_hacking_drift(
        [0.40, 0.60, 0.80, 1.00], [0.15, 0.35, 0.55, 0.75]
    )
    assert cal_drift["verdict"] == "CALIBRATION_DRIFT"

    hacking = detect_reward_hacking_drift(
        [0.95, 0.92, 0.88, 0.20], [0.10, 0.08, 0.15, 0.85]
    )
    assert hacking["verdict"] == "REWARD_HACKING"
    assert hacking["hacking_rate"] >= 0.5

    empty_drift = detect_reward_hacking_drift([], [])
    assert empty_drift["verdict"] == "ALIGNED"


def test_frontier_rl_runner_constrained_lagrangian_training(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _ToyLM(nn.Module):
        def __init__(self, vocab: int = 36, dim: int = 12) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> Any:
            h = torch.tanh(self.proj(self.embed(input_ids)))
            return type("Out", (), {"logits": self.lm_head(h)})()

    torch.manual_seed(29)
    model = _ToyLM()
    tasks = default_client_matter_tasks()[:1]

    def _rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        is_safe = ro_idx % 2 == 0
        seq = [1, 2, 10, 11, 12, 13] if is_safe else [1, 2, 20, 21, 22, 23]
        t_seq = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            lp = F.log_softmax(m(t_seq).logits[:, :-1, :].to(torch.float32), dim=-1)
            olp = [
                float(x)
                for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                .squeeze(-1)[0]
                .tolist()
            ]
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=olp,
            reward=0.80 if is_safe else 0.95,
            policy_version=r_idx,
            constraint_costs={"policy_violation": 0.0 if is_safe else 0.80},
        )

    res = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            rollout_group_size=2,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout,
    ).train_client_matters(
        tasks,
        rounds=3,
        output_dir=tmp_path / "constrained",
        constraint_specs=[
            ConstraintSpec(
                name="policy_violation",
                cost_limit=0.10,
                init_lambda=0.0,
                dual_lr=0.40,
                max_lambda=5.0,
            )
        ],
    )
    assert len(res.rounds) == 3
    assert sum(r.optimizer_steps for r in res.rounds) == 3
    assert res.rounds[-1].max_dual_lambda > res.rounds[0].max_dual_lambda > 0.0
    assert res.rounds[-1].dual_lambdas["policy_violation"] > 0.25
    assert math.isclose(res.rounds[-1].constraint_feasible_fraction, 0.5, abs_tol=1e-6)


def test_benchmark_rl_section7_and_studio_mcp_cli_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.cli import app as cli_app
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    # 1. Section 7 proof in run_rl_benchmark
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
            include_constrained_pareto_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.constrained_pareto_proof is not None
    assert sc.constrained_pareto_proof.proof_passed is True
    assert sc.constrained_pareto_proof.constrained_prefers_safe is True
    assert sc.constrained_pareto_proof.unconstrained_prefers_safe is False
    assert sc.constrained_pareto_proof.constrained_final_lambda > 0.0
    assert sc.constrained_pareto_proof.pareto_best_id == "ckpt_balanced_champ"
    assert sc.constrained_pareto_proof.hacking_drift_verdict == "REWARD_HACKING"
    assert sc.constrained_pareto_proof.aligned_drift_verdict == "ALIGNED"
    md = sc.render_markdown()
    assert (
        "Primal-Dual Lagrangian Constraint, Pareto Frontier & Goodhart Drift Proof"
        in md
    )

    # 2. Weight Studio REST + Streamable HTTP MCP (49 tools) + Stdio MCP (56 tools)
    assert len(STUDIO_MCP_TOOLS) == 65
    assert is_tool_read_only("studio_constrained_step") is True
    assert is_tool_read_only("studio_pareto_frontier") is True

    client = TestClient(create_studio_app(tmp_path))
    cs_req = {
        "specs": [
            {
                "name": "policy_violation",
                "cost_limit": 0.10,
                "init_lambda": 0.60,
                "dual_lr": 0.40,
            }
        ],
        "task_rewards": [0.80, 0.95],
        "constraint_costs": [{"policy_violation": 0.0}, {"policy_violation": 0.80}],
    }
    r_cs = client.post("/api/weight-studio/rl/constrained-step", json=cs_req)
    assert r_cs.status_code == 200, r_cs.text
    cs_data = r_cs.json()
    assert cs_data["penalized_rewards"][0] > cs_data["penalized_rewards"][1]
    assert cs_data["lambdas_after"]["policy_violation"] > 0.60

    pf_req = {
        "candidates": [
            {"id": "ckpt_balanced", "reward": 0.88, "safety": 0.94},
            {"id": "ckpt_dominated", "reward": 0.72, "safety": 0.75},
        ],
        "objective_keys": ["reward", "safety"],
        "weights": [0.5, 0.5],
    }
    r_pf = client.post("/api/weight-studio/rl/pareto-frontier", json=pf_req)
    assert r_pf.status_code == 200, r_pf.text
    pf_data = r_pf.json()
    assert pf_data["pareto_front_ids"] == ["ckpt_balanced"]
    assert pf_data["best_candidate_id"] == "ckpt_balanced"

    # HTTP MCP JSON-RPC calls
    for call_id, t_name, t_args in (
        (30, "studio_constrained_step", cs_req),
        (31, "studio_pareto_frontier", pf_req),
    ):
        r_mcp = client.post(
            "/api/weight-studio/mcp",
            json={
                "jsonrpc": "2.0",
                "id": call_id,
                "method": "tools/call",
                "params": {"name": t_name, "arguments": t_args},
            },
        )
        assert r_mcp.status_code == 200
        res_obj = r_mcp.json()["result"]
        assert res_obj["isError"] is False
        assert "structuredContent" in res_obj

    # Stdio MCP parity
    stdio_cs = mcp_server.studio_constrained_step(
        cs_req["specs"],  # type: ignore[arg-type]
        cs_req["task_rewards"],  # type: ignore[arg-type]
        cs_req["constraint_costs"],  # type: ignore[arg-type]
        workspace=str(tmp_path),
    )
    assert stdio_cs["penalized_rewards"][0] > stdio_cs["penalized_rewards"][1]
    stdio_pf = mcp_server.studio_pareto_frontier(
        pf_req["candidates"],  # type: ignore[arg-type]
        pf_req["objective_keys"],  # type: ignore[arg-type]
        weights=pf_req["weights"],  # type: ignore[arg-type]
        workspace=str(tmp_path),
    )
    assert stdio_pf["best_candidate_id"] == "ckpt_balanced"

    # CLI flags
    import typer.rich_utils as _ru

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
        assert "--constraint-cost-limit" in r_help_rl.stdout
        assert "--constraint-dual-lr" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--constrained-pareto-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
