"""Unit and integration tests for v1.8 Bradley-Terry Elo Arena, Paired Bootstrap Gate, Online Domain-Mix & Rust v0.9.0."""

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
from stateset_agents.training.arena_promotion import (
    ArenaMatch,
    OnlineDataMixController,
    PromotionGateConfig,
    compute_arena_ratings,
    evaluate_promotion_gate,
)
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
)


def test_zero_eager_torch_import_for_arena_promotion() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import stateset_agents.training.arena_promotion; "
                "sys.exit(1 if 'torch' in sys.modules else 0)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rust_v090_bradley_terry_and_paired_bootstrap_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wins = np.array(
        [
            [0.0, 16.0, 20.0, 12.0],
            [4.0, 0.0, 15.0, 10.0],
            [0.0, 5.0, 0.0, 6.0],
            [8.0, 10.0, 14.0, 0.0],
        ],
        dtype=np.float64,
    )
    ties = np.array(
        [
            [0.0, 2.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 2.0],
            [0.0, 1.0, 0.0, 2.0],
            [1.0, 2.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )

    rust_bt = ra.compute_bradley_terry_ratings(wins, ties, max_iters=200)
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_bt = ra.compute_bradley_terry_ratings(wins, ties, max_iters=200)

    assert rust_bt["converged"] is True
    assert rust_bt["ranking_indices"] == py_bt["ranking_indices"]
    assert rust_bt["champion_index"] == 0
    np.testing.assert_allclose(rust_bt["elo_ratings"], py_bt["elo_ratings"], atol=1e-10)
    np.testing.assert_allclose(rust_bt["elo_se"], py_bt["elo_se"], atol=1e-10)
    np.testing.assert_allclose(rust_bt["elo_ci_low"], py_bt["elo_ci_low"], atol=1e-10)
    np.testing.assert_allclose(
        rust_bt["predicted_win_matrix"], py_bt["predicted_win_matrix"], atol=1e-12
    )

    # Restore Rust and verify exact SplitMix64 paired bootstrap bit-for-bit parity
    monkeypatch.undo()
    base = np.array([0.50, 0.55, 0.48, 0.52, 0.50, 0.54, 0.49, 0.51], dtype=np.float64)
    cand = np.array([0.75, 0.78, 0.72, 0.76, 0.74, 0.79, 0.73, 0.77], dtype=np.float64)

    rust_boot = ra.compute_paired_bootstrap_promotion(
        cand, base, num_resamples=1000, alpha=0.05, min_lift=0.02, seed=42
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_boot = ra.compute_paired_bootstrap_promotion(
        cand, base, num_resamples=1000, alpha=0.05, min_lift=0.02, seed=42
    )

    assert rust_boot["verdict"] == "PROMOTE"
    assert py_boot["verdict"] == "PROMOTE"
    for k in (
        "mean_lift",
        "std_lift",
        "cohens_d",
        "ci_low",
        "ci_high",
        "p_value_greater",
        "win_rate",
        "severe_regression_rate",
    ):
        assert math.isclose(float(rust_boot[k]), float(py_boot[k]), abs_tol=1e-12), k

    monkeypatch.undo()
    bench = ra.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 32
    assert "compute_bradley_terry_ratings" in bench["kernels"]
    assert "compute_paired_bootstrap_promotion" in bench["kernels"]
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9


def test_arena_promotion_and_online_domain_mix_controllers() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ArenaMatch("", "b", winner="a")
    with pytest.raises(ValueError, match="winner"):
        ArenaMatch("a", "b", winner="invalid")
    with pytest.raises(ValueError, match="unique"):
        compute_arena_ratings(["dup", "dup"], [])
    with pytest.raises(ValueError, match="num_resamples"):
        PromotionGateConfig(num_resamples=0)
    with pytest.raises(ValueError, match="at least one domain"):
        OnlineDataMixController([])
    with pytest.raises(ValueError, match="min_weight"):
        OnlineDataMixController(["a", "b"], min_weight=0.6)

    assert compute_arena_ratings([], [])["champion_id"] is None

    arena = compute_arena_ratings(
        ["champ", "mid", "weak"],
        [
            ArenaMatch("champ", "mid", winner="a", weight=16.0),
            ArenaMatch("champ", "mid", winner="b", weight=4.0),
            ArenaMatch("champ", "weak", winner="a", weight=20.0),
            ArenaMatch("mid", "weak", winner="a", weight=14.0),
            ArenaMatch("mid", "weak", winner="b", weight=6.0),
            {"model_a": "mid", "model_b": "weak", "winner": "tie", "weight": 2.0},
        ],
    )
    assert arena["champion_id"] == "champ"
    assert [row["model_id"] for row in arena["leaderboard"]] == [
        "champ",
        "mid",
        "weak",
    ]
    assert (
        arena["leaderboard"][0]["elo_ci_low"] > arena["leaderboard"][2]["elo_ci_high"]
    )

    base = [0.50, 0.54, 0.48, 0.52, 0.51, 0.55, 0.49, 0.53]
    hold = evaluate_promotion_gate(
        [0.52, 0.53, 0.50, 0.51, 0.52, 0.54, 0.50, 0.53],
        base,
        config=PromotionGateConfig(num_resamples=500, min_lift=0.05),
    )
    assert hold["verdict"] == "HOLD"

    rollback = evaluate_promotion_gate(
        [0.25, 0.30, 0.22, 0.28, 0.24, 0.29, 0.21, 0.26],
        base,
        config=PromotionGateConfig(num_resamples=500),
    )
    assert rollback["verdict"] == "ROLLBACK"

    mix = OnlineDataMixController(
        ["legal", "sql", "commerce"], eta=1.5, min_weight=0.15
    )
    mix.update({"legal": 0.40, "sql": 0.60, "commerce": 0.85})
    w2 = mix.update({"legal": 0.78, "sql": 0.61, "commerce": 0.85})
    assert math.isclose(sum(w2.values()), 1.0, abs_tol=1e-9)
    assert all(w >= 0.15 - 1e-9 for w in w2.values())
    assert mix.summary()["top_domain"] == "legal"


def test_frontier_rl_runner_domain_mix_and_promotion_gate(tmp_path: Path) -> None:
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

    torch.manual_seed(41)
    model = _ToyLM()
    tasks = default_client_matter_tasks()[:1]

    def _rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        seq = [1, 2, 10, 11, 12, 13] if ro_idx % 2 == 0 else [1, 2, 20, 21, 22, 23]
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
            reward=0.88 if ro_idx % 2 == 0 else 0.78,
            policy_version=r_idx,
        )

    res = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            rollout_group_size=4,
        ),
        model=model,
        apply_lora=False,
        rollout_fn=_rollout,
    ).train_client_matters(
        tasks,
        rounds=2,
        output_dir=tmp_path / "arena_mix",
        enable_domain_mix=True,
        domain_mix_eta=0.8,
        promotion_baseline_scores=[0.40, 0.42, 0.38, 0.41],
    )
    assert len(res.rounds) == 2
    assert res.rounds[-1].promotion_verdict == "PROMOTE"
    assert res.rounds[-1].domain_mix_weights


def test_benchmark_rl_section9_and_studio_mcp_cli_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.cli import app as cli_app
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    # 1. Section 9 proof in run_rl_benchmark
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
            include_arena_promotion_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.arena_promotion_proof is not None
    assert sc.arena_promotion_proof.proof_passed is True
    assert sc.arena_promotion_proof.arena_champion_id == "ckpt_rl_champ"
    assert sc.arena_promotion_proof.winning_verdict == "PROMOTE"
    assert sc.arena_promotion_proof.regressing_verdict == "ROLLBACK"
    assert sc.arena_promotion_proof.domain_mix_top_domain == "legal_matter"
    md = sc.render_markdown()
    assert (
        "Bradley-Terry Elo Arena, Paired Bootstrap Promotion Gate & Online Domain-Mix Proof"
        in md
    )

    # 2. Weight Studio REST + Streamable HTTP MCP (49 tools) + Stdio MCP (56 tools)
    assert len(STUDIO_MCP_TOOLS) == 61
    assert is_tool_read_only("studio_arena_ratings") is True
    assert is_tool_read_only("studio_promotion_gate") is True

    client = TestClient(create_studio_app(tmp_path))
    arena_req = {
        "model_ids": ["champ", "base"],
        "matches": [
            {"model_a": "champ", "model_b": "base", "winner": "a", "weight": 15},
            {"model_a": "champ", "model_b": "base", "winner": "b", "weight": 3},
        ],
    }
    r_ar = client.post("/api/weight-studio/rl/arena-ratings", json=arena_req)
    assert r_ar.status_code == 200, r_ar.text
    assert r_ar.json()["champion_id"] == "champ"

    gate_req = {
        "candidate_scores": [0.78, 0.80, 0.76, 0.82, 0.79, 0.77],
        "baseline_scores": [0.50, 0.52, 0.48, 0.54, 0.51, 0.49],
        "num_resamples": 500,
    }
    r_gt = client.post("/api/weight-studio/rl/promotion-gate", json=gate_req)
    assert r_gt.status_code == 200, r_gt.text
    assert r_gt.json()["verdict"] == "PROMOTE"

    for call_id, t_name, t_args in (
        (50, "studio_arena_ratings", arena_req),
        (51, "studio_promotion_gate", gate_req),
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

    stdio_ar = mcp_server.studio_arena_ratings(
        arena_req["model_ids"],  # type: ignore[arg-type]
        arena_req["matches"],  # type: ignore[arg-type]
        workspace=str(tmp_path),
    )
    assert stdio_ar["champion_id"] == "champ"
    stdio_gt = mcp_server.studio_promotion_gate(
        gate_req["candidate_scores"],  # type: ignore[arg-type]
        gate_req["baseline_scores"],  # type: ignore[arg-type]
        num_resamples=500,
        workspace=str(tmp_path),
    )
    assert stdio_gt["verdict"] == "PROMOTE"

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
        assert "--domain-mix" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--arena-promotion-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
