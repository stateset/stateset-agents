"""Unit and integration tests for v1.7 CVaR tail-safe RL, Adaptive KL, Best-of-N TTS & Rust v0.8.0."""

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
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
)
from stateset_agents.training.risk_and_tts import (
    AdaptiveKLController,
    CVaRConfig,
    compute_cvar_advantages,
    evaluate_test_time_scaling,
    select_best_of_n_candidate,
)


def test_zero_eager_torch_import_for_risk_and_tts() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import stateset_agents.training.risk_and_tts; "
                "sys.exit(1 if 'torch' in sys.modules else 0)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rust_v080_cvar_and_test_time_scaling_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewards = np.array(
        [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45, 0.2, 0.8, 0.8, -0.4],
        dtype=np.float64,
    )
    gs = np.array([4, 4, 4], dtype=np.int64)

    rust_cvar = ra.compute_cvar_risk_advantages(
        rewards, gs, alpha=0.25, risk_weight=0.50, normalize_std=False
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_cvar = ra.compute_cvar_risk_advantages(
        rewards, gs, alpha=0.25, risk_weight=0.50, normalize_std=False
    )

    assert rust_cvar["num_groups"] == 3
    assert rust_cvar["num_samples"] == 12
    np.testing.assert_allclose(
        rust_cvar["advantages"], py_cvar["advantages"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_cvar["group_means"], py_cvar["group_means"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_cvar["group_cvars"], py_cvar["group_cvars"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_cvar["group_blended_scores"], py_cvar["group_blended_scores"], atol=1e-12
    )
    assert math.isclose(
        float(rust_cvar["tail_shortfall"]),
        float(py_cvar["tail_shortfall"]),
        abs_tol=1e-12,
    )
    # Zero-sum baseline in every group
    for g_idx in range(3):
        sl = rust_cvar["advantages"][g_idx * 4 : (g_idx + 1) * 4]
        assert abs(float(np.sum(sl))) < 1e-12

    # Restore Rust and test Best-of-N test-time scaling + calibration bit-exact parity
    monkeypatch.undo()
    scores = np.array(
        [
            [0.08, 0.12, 0.22, 0.22, 0.35, 0.88, 0.94, 0.96],
            [0.10, 0.15, 0.20, 0.25, 0.80, 0.80, 0.91, 0.97],
        ],
        dtype=np.float64,
    )
    labels = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    ns = np.array([1, 2, 4, 8], dtype=np.int64)

    rust_tts = ra.compute_test_time_scaling_metrics(scores, labels, ns, num_bins=5)
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_tts = ra.compute_test_time_scaling_metrics(scores, labels, ns, num_bins=5)

    np.testing.assert_allclose(
        rust_tts["best_of_n_scores"], py_tts["best_of_n_scores"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_tts["oracle_scores"], py_tts["oracle_scores"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_tts["reranker_lifts"], py_tts["reranker_lifts"], atol=1e-12
    )
    for k in ("mean_pass_at_1", "ece", "brier_score", "aurc"):
        assert math.isclose(float(rust_tts[k]), float(py_tts[k]), abs_tol=1e-12), k
    assert rust_tts["best_of_n_scores"][-1] > rust_tts["best_of_n_scores"][0]

    monkeypatch.undo()
    bench = ra.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 36
    assert "compute_cvar_risk_advantages" in bench["kernels"]
    assert "compute_test_time_scaling_metrics" in bench["kernels"]
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9


def test_cvar_adaptive_kl_and_best_of_n_helpers() -> None:
    with pytest.raises(ValueError, match="alpha"):
        CVaRConfig(alpha=0.0)
    with pytest.raises(ValueError, match="risk_weight"):
        CVaRConfig(risk_weight=1.5)
    with pytest.raises(ValueError, match="target_kl"):
        AdaptiveKLController(target_kl=0.0)
    with pytest.raises(ValueError, match="max_kl_coef"):
        AdaptiveKLController(min_kl_coef=0.5, max_kl_coef=0.1)

    # CVaR prefers tail-safe policy over high-mean/catastrophic-tail policy
    res_risk = compute_cvar_advantages(
        [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45],
        [4, 4],
        alpha=0.25,
        risk_weight=0.5,
    )
    assert res_risk.group_blended_scores[1] > res_risk.group_blended_scores[0]
    res_neutral = compute_cvar_advantages(
        [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45],
        [4, 4],
        alpha=0.25,
        risk_weight=0.0,
    )
    assert res_neutral.group_blended_scores[0] > res_neutral.group_blended_scores[1]

    # Adaptive KL controller escalates, holds, and relaxes
    ctrl = AdaptiveKLController(init_kl_coef=0.05, target_kl=0.02, horizon=5.0)
    hi = ctrl.update(0.08)
    assert hi["action"] == "INCREASE_KL_PENALTY"
    assert hi["kl_coef_after"] > hi["kl_coef_before"]
    hold = ctrl.update(0.0205)
    assert hold["action"] == "HOLD"
    lo = ctrl.update(0.002)
    assert lo["action"] == "RELAX_KL_PENALTY"
    assert lo["kl_coef_after"] < lo["kl_coef_before"]
    summ = ctrl.summary()
    assert summ["steps"] == 3
    assert summ["increase_events"] == 1
    assert summ["relax_events"] == 1

    # Best-of-N vs weighted-majority selection
    cands = [
        {"id": "c1", "score": 0.90, "answer": "wrong"},
        {"id": "c2", "score": 0.65, "answer": "42"},
        {"id": "c3", "score": 0.60, "answer": "42"},
    ]
    bon = select_best_of_n_candidate(cands, answer_key="answer", mode="best_of_n")
    assert bon["selected_id"] == "c1"
    wm = select_best_of_n_candidate(
        cands, answer_key="answer", mode="weighted_majority"
    )
    assert wm["selected_answer"] == "42"
    assert wm["selected_id"] == "c2"
    assert select_best_of_n_candidate([])["selected_index"] == -1

    tts = evaluate_test_time_scaling(
        [[0.1, 0.2, 0.85, 0.95]], [[0.0, 0.0, 1.0, 1.0]], ns=(1, 2, 4), num_bins=4
    )
    assert tts["best_of_n_scores"][-1] == 1.0


def test_frontier_rl_runner_cvar_and_adaptive_kl(tmp_path: Path) -> None:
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

    torch.manual_seed(37)
    model = _ToyLM()
    tasks = default_client_matter_tasks()[:1]

    def _rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        rewards_g = [1.0, 1.0, 0.9, -1.0]
        seq = [1, 2, 10, 11, 12, 13] if ro_idx < 3 else [1, 2, 20, 21, 22, 23]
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
            reward=rewards_g[ro_idx % 4],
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
        output_dir=tmp_path / "cvar_kl",
        cvar_alpha=0.25,
        cvar_risk_weight=0.50,
        adaptive_kl_target=0.02,
    )
    assert len(res.rounds) == 2
    assert sum(r.optimizer_steps for r in res.rounds) == 2
    assert math.isclose(res.rounds[0].cvar_tail_reward, -1.0, abs_tol=1e-6)
    assert res.rounds[-1].adaptive_kl_coef > 0.0


def test_benchmark_rl_section8_and_studio_mcp_cli_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.cli import app as cli_app
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    # 1. Section 8 proof in run_rl_benchmark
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
            include_risk_tts_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.risk_tts_proof is not None
    assert sc.risk_tts_proof.proof_passed is True
    assert sc.risk_tts_proof.cvar_prefers_tail_safe is True
    assert sc.risk_tts_proof.mean_only_prefers_tail_safe is False
    assert sc.risk_tts_proof.best_of_8_score > sc.risk_tts_proof.pass_at_1
    assert sc.risk_tts_proof.calibrated_ece < sc.risk_tts_proof.miscalibrated_ece
    md = sc.render_markdown()
    assert "CVaR Tail-Safe RL, Adaptive KL & Best-of-N Test-Time Scaling Proof" in md

    # 2. Weight Studio REST + Streamable HTTP MCP (49 tools) + Stdio MCP (56 tools)
    assert len(STUDIO_MCP_TOOLS) == 65
    assert is_tool_read_only("studio_cvar_advantages") is True
    assert is_tool_read_only("studio_test_time_scaling") is True

    client = TestClient(create_studio_app(tmp_path))
    cvar_req = {
        "rewards": [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45],
        "group_sizes": [4, 4],
        "alpha": 0.25,
        "risk_weight": 0.5,
    }
    r_cv = client.post("/api/weight-studio/rl/cvar-advantages", json=cvar_req)
    assert r_cv.status_code == 200, r_cv.text
    cv_data = r_cv.json()
    assert cv_data["group_blended_scores"][1] > cv_data["group_blended_scores"][0]

    tts_req = {
        "candidate_scores": [[0.1, 0.2, 0.85, 0.95]],
        "verifier_labels": [[0.0, 0.0, 1.0, 1.0]],
        "ns": [1, 2, 4],
        "num_bins": 5,
    }
    r_tts = client.post("/api/weight-studio/rl/test-time-scaling", json=tts_req)
    assert r_tts.status_code == 200, r_tts.text
    tts_data = r_tts.json()
    assert tts_data["best_of_n_scores"][-1] == 1.0
    assert tts_data["reranker_lifts"][-1] > 0.49

    # HTTP MCP JSON-RPC calls
    for call_id, t_name, t_args in (
        (40, "studio_cvar_advantages", cvar_req),
        (41, "studio_test_time_scaling", tts_req),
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
    stdio_cv = mcp_server.studio_cvar_advantages(
        cvar_req["rewards"],  # type: ignore[arg-type]
        cvar_req["group_sizes"],  # type: ignore[arg-type]
        alpha=0.25,
        risk_weight=0.5,
        workspace=str(tmp_path),
    )
    assert stdio_cv["group_blended_scores"][1] > stdio_cv["group_blended_scores"][0]
    stdio_tts = mcp_server.studio_test_time_scaling(
        tts_req["candidate_scores"],  # type: ignore[arg-type]
        tts_req["verifier_labels"],  # type: ignore[arg-type]
        ns=[1, 2, 4],
        num_bins=5,
        workspace=str(tmp_path),
    )
    assert stdio_tts["best_of_n_scores"][-1] == 1.0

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
        assert "--cvar-alpha" in r_help_rl.stdout
        assert "--cvar-risk-weight" in r_help_rl.stdout
        assert "--adaptive-kl-target" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--risk-tts-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
