"""Unit and integration tests for v1.5 DAPO dynamic sampling, verified replay, soft overlong shaping & Rust v0.6.0 entropy watchdog."""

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
from stateset_agents.training.dynamic_sampling import (
    DynamicSamplingConfig,
    EntropyCollapseWatchdog,
    OverlongShapingConfig,
    VerifiedReplayBuffer,
    apply_dapo_overlong_shaping,
    has_reward_variance,
    rescue_zero_variance_group,
)
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
)


def test_zero_eager_torch_import_for_dynamic_sampling() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import stateset_agents.training.dynamic_sampling; "
                "sys.exit(1 if 'torch' in sys.modules else 0)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rust_v060_overlong_shaping_and_entropy_health_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewards = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.25], dtype=np.float64)
    lengths = np.array([40, 80, 90, 100, 140, 85], dtype=np.int64)

    rust_ov = ra.compute_dapo_overlong_shaping(
        rewards, lengths, max_length=100, cache_length=20, max_penalty=1.0
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_ov = ra.compute_dapo_overlong_shaping(
        rewards, lengths, max_length=100, cache_length=20, max_penalty=1.0
    )

    assert rust_ov["num_samples"] == 6
    assert py_ov["num_samples"] == 6
    np.testing.assert_allclose(
        rust_ov["shaped_rewards"], py_ov["shaped_rewards"], atol=1e-12
    )
    np.testing.assert_allclose(rust_ov["penalties"], py_ov["penalties"], atol=1e-12)
    assert math.isclose(rust_ov["penalties"][1], 0.0, abs_tol=1e-12)
    assert math.isclose(rust_ov["penalties"][2], -0.5, abs_tol=1e-12)
    assert math.isclose(rust_ov["penalties"][3], -1.0, abs_tol=1e-12)
    assert math.isclose(rust_ov["penalties"][5], -0.25, abs_tol=1e-12)
    assert math.isclose(rust_ov["mean_penalty"], py_ov["mean_penalty"], abs_tol=1e-12)
    assert math.isclose(rust_ov["p95_length"], py_ov["p95_length"], abs_tol=1e-12)

    # Restore Rust and test entropy health watchdog verdicts + bit-exact parity
    monkeypatch.undo()
    h = np.array([[0.02, 0.03, 0.01, 2.0], [0.04, 0.02, 0.05, 0.01]], dtype=np.float64)
    lp_cur = np.array(
        [[-0.5, -0.5, -1.5, -1.0], [-1.0, -1.0, -1.0, -1.0]], dtype=np.float64
    )
    lp_old = np.array(
        [[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]], dtype=np.float64
    )
    adv = np.array([[1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]], dtype=np.float64)
    mask = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)

    rust_eh = ra.compute_entropy_health_stats(
        h, lp_cur, lp_old, adv, mask, clip_low=0.2, clip_high=0.28
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_eh = ra.compute_entropy_health_stats(
        h, lp_cur, lp_old, adv, mask, clip_low=0.2, clip_high=0.28
    )

    assert rust_eh["verdict"] == "ENTROPY_COLLAPSING"
    assert py_eh["verdict"] == rust_eh["verdict"]
    assert rust_eh["active_tokens"] == 7
    assert py_eh["active_tokens"] == 7
    for key in (
        "mean_entropy",
        "std_entropy",
        "min_entropy",
        "max_entropy",
        "low_entropy_fraction",
        "clip_high_pos_fraction",
        "clip_low_neg_fraction",
        "recommended_entropy_coef_scale",
    ):
        assert math.isclose(float(rust_eh[key]), float(py_eh[key]), abs_tol=1e-12), key

    # Exploding and clip-saturated regimes
    monkeypatch.undo()
    h_exp = np.full((1, 4), 3.2, dtype=np.float64)
    exp_res = ra.compute_entropy_health_stats(
        h_exp, lp_old[:1], lp_old[:1], adv[:1], np.ones((1, 4))
    )
    assert exp_res["verdict"] == "ENTROPY_EXPLODING"
    assert exp_res["recommended_entropy_coef_scale"] == 0.5

    h_ok = np.full((1, 4), 0.7, dtype=np.float64)
    sat_res = ra.compute_entropy_health_stats(
        h_ok, lp_cur[:1], lp_old[:1], adv[:1], mask[:1]
    )
    assert sat_res["verdict"] == "CLIP_SATURATED"
    assert math.isclose(sat_res["clip_high_pos_fraction"], 1.0, abs_tol=1e-12)
    assert math.isclose(sat_res["clip_low_neg_fraction"], 1.0, abs_tol=1e-12)

    bench = ra.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 36
    assert "compute_dapo_overlong_shaping" in bench["kernels"]
    assert "compute_entropy_health_stats" in bench["kernels"]
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9


def test_verified_replay_buffer_dynamic_rescue_and_watchdog() -> None:
    with pytest.raises(ValueError, match="cache_length"):
        OverlongShapingConfig(max_length=100, cache_length=120, max_penalty=1.0)
    with pytest.raises(ValueError, match="capacity_per_task"):
        DynamicSamplingConfig(replay_capacity_per_task=0)

    assert has_reward_variance([0.0, 0.0]) is False
    assert has_reward_variance([0.0, 1.0]) is True

    buf = VerifiedReplayBuffer(min_reward=0.75, max_staleness=2, capacity_per_task=2)
    s_low = FrontierRolloutSample([1, 2, 3], [0, 1, 1], [-1.0, -1.0], reward=0.2)
    s_good_a = FrontierRolloutSample(
        [1, 2, 10], [0, 1, 1], [-1.0, -1.0], reward=0.9, policy_version=0
    )
    s_good_b = FrontierRolloutSample(
        [1, 2, 11], [0, 1, 1], [-1.0, -1.0], reward=1.0, policy_version=1
    )
    s_good_c = FrontierRolloutSample(
        [1, 2, 12], [0, 1, 1], [-1.0, -1.0], reward=0.8, policy_version=1
    )

    assert buf.add("t1", s_low, 0.2, policy_version=0) is False
    assert buf.add("t1", s_good_a, 0.9, policy_version=0) is True
    # Duplicate fingerprint rejected when older/lower
    assert buf.add("t1", s_good_a, 0.85, policy_version=0) is False
    assert buf.add("t1", s_good_b, 1.0, policy_version=1) is True
    assert buf.add("t1", s_good_c, 0.8, policy_version=1) is True
    # Bounded capacity keeps top 2 (1.0 and 0.9)
    assert buf.size("t1") == 2

    # Stage 1: dynamic resample finds contrasting sample before falling back to replay
    cfg_dyn = DynamicSamplingConfig(
        enable_dynamic_sampling=True,
        max_extra_resamples=3,
        enable_verified_replay=True,
    )
    res_dyn = rescue_zero_variance_group(
        "t1",
        [s_low, s_low],
        [0.0, 0.0],
        config=cfg_dyn,
        current_round=1,
        resample_fn=lambda i: (s_good_b if i == 1 else s_low, 1.0 if i == 1 else 0.0),
        replay_buffer=buf,
    )
    assert res_dyn.rescue_mode == "dynamic_resample"
    assert res_dyn.extra_episodes_sampled == 2
    assert res_dyn.has_variance is True

    # Stage 2: when dynamic resamples stay flat, verified replay rescues the group
    res_rep = rescue_zero_variance_group(
        "t1",
        [s_low, s_low],
        [0.0, 0.0],
        config=cfg_dyn,
        current_round=2,
        resample_fn=lambda _i: (s_low, 0.0),
        replay_buffer=buf,
    )
    assert res_rep.rescue_mode == "verified_replay"
    assert res_rep.replay_injected_count == 1
    assert res_rep.rewards[-1] == 1.0
    assert res_rep.has_variance is True

    # Staleness pruning evicts entries older than max_staleness=2
    pruned = buf.prune_stale(current_round=5)
    assert pruned == 2
    assert buf.size() == 0

    # EntropyCollapseWatchdog adapts entropy coef upward on collapse and downward on explosion
    wd = EntropyCollapseWatchdog(
        entropy_floor=0.08,
        entropy_ceiling=2.5,
        base_entropy_coef=0.01,
        min_entropy_coef=0.002,
        max_entropy_coef=0.05,
    )
    lp = np.full((1, 4), -1.0, dtype=np.float64)
    adv = np.array([[1.0, -1.0, 1.0, -1.0]], dtype=np.float64)
    ev1 = wd.assess(np.full((1, 4), 0.02), lp, lp, adv)
    assert ev1["verdict"] == "ENTROPY_COLLAPSING"
    assert math.isclose(wd.current_entropy_coef, 0.015, abs_tol=1e-9)
    ev2 = wd.assess(np.full((1, 4), 3.1), lp, lp, adv)
    assert ev2["verdict"] == "ENTROPY_EXPLODING"
    assert math.isclose(wd.current_entropy_coef, 0.0075, abs_tol=1e-9)
    summ = wd.summary()
    assert summ["collapse_events"] == 1
    assert summ["explode_events"] == 1


def test_frontier_rl_runner_verified_replay_dynamic_sampling_and_overlong(
    tmp_path: Path,
) -> None:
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

    torch.manual_seed(19)
    base = _ToyLM()
    init_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    tasks = default_client_matter_tasks()[:1]

    def _make_sample(
        m: nn.Module, seq: list[int], reward: float, pv: int
    ) -> FrontierRolloutSample:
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
            response_mask=[0, 0] + [1] * (len(seq) - 2),
            old_logprobs=olp,
            reward=reward,
            policy_version=pv,
        )

    def _sparse_rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        ok = r_idx == 0 and ro_idx == 0
        seq = [1, 2, 10, 11, 12, 13] if ok else [1, 2, 20, 21, 22, 23]
        return _make_sample(m, seq, 1.0 if ok else 0.0, r_idx)

    # 1. Verified Replay rescues rounds 1 & 2 (3 steps vs 1 step control)
    m_rep = _ToyLM()
    m_rep.load_state_dict(init_state)
    res_rep = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            rollout_group_size=2,
        ),
        model=m_rep,
        apply_lora=False,
        rollout_fn=_sparse_rollout,
    ).train_client_matters(
        tasks,
        rounds=3,
        output_dir=tmp_path / "replay",
        enable_verified_replay=True,
        replay_min_reward=0.75,
        replay_max_staleness=4,
    )
    assert sum(r.optimizer_steps for r in res_rep.rounds) == 3
    assert sum(r.rescued_groups_replay for r in res_rep.rounds) == 2
    assert res_rep.rounds[-1].replay_buffer_size == 1
    assert all(r.mean_policy_entropy > 0.0 for r in res_rep.rounds)

    # 2. Dynamic Sampling + Soft Overlong Shaping
    def _dyn_rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        # Initial group (ro_idx 0, 1) all fail with long length (8 response tokens),
        # extra dynamic sample (ro_idx == 2) succeeds with concise length (4 tokens).
        if ro_idx >= 2:
            return _make_sample(m, [1, 2, 10, 11, 12, 13], 1.0, r_idx)
        return _make_sample(m, [1, 2, 20, 21, 22, 23, 24, 25, 26, 27], 0.0, r_idx)

    m_dyn = _ToyLM()
    m_dyn.load_state_dict(init_state)
    res_dyn = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            rollout_group_size=2,
        ),
        model=m_dyn,
        apply_lora=False,
        rollout_fn=_dyn_rollout,
    ).train_client_matters(
        tasks,
        rounds=1,
        output_dir=tmp_path / "dyn",
        enable_dynamic_sampling=True,
        dynamic_sampling_max_resamples=2,
        overlong_max_length=8,
        overlong_cache_length=2,
        overlong_penalty=0.5,
    )
    assert res_dyn.rounds[0].rescued_groups_dynamic == 1
    assert res_dyn.rounds[0].optimizer_steps == 1
    assert res_dyn.rounds[0].mean_overlong_penalty < 0.0


def test_benchmark_rl_section6_and_studio_mcp_cli_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.cli import app as cli_app
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    # 1. Section 6 proof in run_rl_benchmark
    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo",),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=False,
            include_turn_credit_ablation=False,
            include_opd_proof=False,
            include_sdpo_branching_proof=False,
            include_dynamic_replay_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.dynamic_replay_proof is not None
    assert sc.dynamic_replay_proof.proof_passed is True
    assert sc.dynamic_replay_proof.replay_optimizer_steps == 3
    assert sc.dynamic_replay_proof.control_optimizer_steps == 1
    assert sc.dynamic_replay_proof.replay_rescued_groups == 2
    assert sc.dynamic_replay_proof.collapsed_entropy_verdict == "ENTROPY_COLLAPSING"
    md = sc.render_markdown()
    assert (
        "DAPO Verified Replay Rescue, Soft Overlong Shaping & Entropy Watchdog Proof"
        in md
    )

    # 2. Weight Studio REST + Streamable HTTP MCP (49 tools) + Stdio MCP (56 tools)
    assert len(STUDIO_MCP_TOOLS) == 65
    assert is_tool_read_only("studio_overlong_shaping") is True
    assert is_tool_read_only("studio_entropy_health") is True

    client = TestClient(create_studio_app(tmp_path))
    ov_req = {
        "base_rewards": [1.0, 1.0, 1.0],
        "response_lengths": [80, 90, 120],
        "max_length": 100,
        "cache_length": 20,
        "max_penalty": 1.0,
    }
    r_ov = client.post("/api/weight-studio/rl/overlong-shaping", json=ov_req)
    assert r_ov.status_code == 200, r_ov.text
    ov_data = r_ov.json()
    assert ov_data["num_samples"] == 3
    assert math.isclose(ov_data["penalties"][1], -0.5, abs_tol=1e-12)

    eh_req = {
        "token_entropies": [[0.02, 0.03, 0.01, 0.02]],
        "logp_cur": [[-1.0, -1.0, -1.0, -1.0]],
        "logp_old": [[-1.0, -1.0, -1.0, -1.0]],
        "advantages": [[1.0, -1.0, 1.0, -1.0]],
    }
    r_eh = client.post("/api/weight-studio/rl/entropy-health", json=eh_req)
    assert r_eh.status_code == 200, r_eh.text
    eh_data = r_eh.json()
    assert eh_data["verdict"] == "ENTROPY_COLLAPSING"

    # HTTP MCP JSON-RPC calls
    for call_id, t_name, t_args in (
        (20, "studio_overlong_shaping", ov_req),
        (21, "studio_entropy_health", eh_req),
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
    stdio_ov = mcp_server.studio_overlong_shaping(
        [1.0, 1.0, 1.0],
        [80, 90, 120],
        max_length=100,
        cache_length=20,
        max_penalty=1.0,
        workspace=str(tmp_path),
    )
    assert math.isclose(stdio_ov["penalties"][1], -0.5, abs_tol=1e-12)
    stdio_eh = mcp_server.studio_entropy_health(
        [[0.02, 0.03, 0.01, 0.02]],
        [[-1.0, -1.0, -1.0, -1.0]],
        [[-1.0, -1.0, -1.0, -1.0]],
        [[1.0, -1.0, 1.0, -1.0]],
        workspace=str(tmp_path),
    )
    assert stdio_eh["verdict"] == "ENTROPY_COLLAPSING"

    # Helper sanity check
    shaped = apply_dapo_overlong_shaping(
        [1.0, 1.0], [80, 90], max_length=100, cache_length=20, max_penalty=1.0
    )
    assert isinstance(shaped["shaped_rewards"], list)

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
        assert "--dynamic-sampling" in r_help_rl.stdout
        assert "--verified-replay" in r_help_rl.stdout
        assert "--overlong-penalty" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--dynamic-replay-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
