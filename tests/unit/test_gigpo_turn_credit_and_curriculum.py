"""Tests for GiGPO step-level credit, Rust v0.4.0 kernels, Adaptive Curriculum, and Studio/MCP parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stateset_agents.core import rust_accelerator as ra
from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    default_client_matter_tasks,
)
from stateset_agents.training.turn_credit import (
    compute_gigpo_turn_advantages,
    expand_turn_advantages_to_tokens,
    hash_anchor_state,
)


def test_rust_v040_gigpo_and_expand_parity_and_invariants() -> None:
    """Verify bit-exact parity between Rust v0.4.0 and pure-Python fallback + math invariants."""
    ep_rewards = [0.25, 0.50, 0.75, 0.10]
    step_rewards = [
        [0.30, -0.10, 0.05],
        [-0.25, 0.15, 0.10],
        [0.25, 0.20, 0.15],
        [-0.20, -0.15, 0.00],
    ]
    anchors = [
        [1001, 2001, 3001],
        [1001, 2002, 3002],
        [1001, 2001, 3003],
        [1001, 2002, 3004],
    ]
    spans = [
        [(2, 5), (7, 10), (12, 16)],
        [(2, 6), (8, 11), (13, 15)],
        [(1, 4), (6, 9), (11, 14)],
        [(3, 5), (7, 9), (10, 13)],
    ]

    for normalize_std in (False, True):
        primary = ra.compute_gigpo_step_advantages(
            ep_rewards,
            step_rewards,
            anchors,
            episode_weight=0.8,
            step_weight=1.0,
            gamma=0.95,
            normalize_std=normalize_std,
        )
        orig_flag = ra._RUST_AVAILABLE
        ra._RUST_AVAILABLE = False
        try:
            fallback = ra.compute_gigpo_step_advantages(
                ep_rewards,
                step_rewards,
                anchors,
                episode_weight=0.8,
                step_weight=1.0,
                gamma=0.95,
                normalize_std=normalize_std,
            )
        finally:
            ra._RUST_AVAILABLE = orig_flag

        assert primary["anchor_group_count"] == fallback["anchor_group_count"] == 3
        assert (
            abs(primary["shared_step_fraction"] - fallback["shared_step_fraction"])
            < 1e-12
        )
        for r1, r2 in zip(
            primary["turn_advantages"], fallback["turn_advantages"], strict=True
        ):
            for x, y in zip(r1, r2, strict=True):
                assert abs(x - y) < 1e-12

        # Zero-sum within shared anchor group 1001
        assert abs(sum(primary["step_advantages"][i][0] for i in range(4))) < 1e-12
        # Singleton anchors (turn 2) receive exact 0.0 micro step advantage
        for i in range(4):
            assert primary["step_advantages"][i][2] == 0.0

    # Negative anchor hashes must not crash Rust u64 conversion
    neg = ra.compute_gigpo_step_advantages(
        [0.2, 0.8],
        [[0.3], [-0.2]],
        [[-42], [-42]],
        episode_weight=0.5,
        step_weight=1.0,
    )
    assert neg["anchor_group_count"] == 1
    assert neg["step_advantages"][0][0] > 0.0
    assert neg["step_advantages"][1][0] < 0.0

    # Token expansion parity + zero masking on non-span tokens
    expanded_primary = ra.batch_expand_turn_advantages(
        primary["turn_advantages"], spans, 20
    )
    orig_flag = ra._RUST_AVAILABLE
    ra._RUST_AVAILABLE = False
    try:
        expanded_fallback = ra.batch_expand_turn_advantages(
            primary["turn_advantages"], spans, 20
        )
    finally:
        ra._RUST_AVAILABLE = orig_flag

    assert expanded_primary.shape == (4, 20)
    assert float(np.max(np.abs(expanded_primary - expanded_fallback))) == 0.0
    # Uncovered prompt tokens 0..1 on row 0 remain exact 0.0
    assert expanded_primary[0, 0] == 0.0
    assert expanded_primary[0, 1] == 0.0
    assert expanded_primary[0, 5] == 0.0
    assert abs(expanded_primary[0, 2] - primary["turn_advantages"][0][0]) < 1e-12


def test_benchmark_rust_kernels_covers_all_8_kernels() -> None:
    bench = ra.benchmark_rust_kernels(repeats=1)
    expected = {
        "compute_dr_grpo_advantages",
        "compute_dr_cispo_batch_loss",
        "batch_score_hierarchical_rubrics",
        "batch_compute_gae",
        "compute_token_kl_divergence",
        "compute_sequence_ratio_stats",
        "compute_gigpo_step_advantages",
        "batch_expand_turn_advantages",
    }
    assert expected <= set(bench["kernels"])
    for kname in expected:
        assert bench["kernels"][kname]["max_abs_err"] < 1e-9


def test_turn_credit_helpers_and_sandbox_fingerprint_and_scoring() -> None:
    tasks = default_client_matter_tasks()
    sb1 = ClientMatterSandbox(tasks[0])
    sb2 = ClientMatterSandbox(tasks[0])
    assert sb1.state_fingerprint() == sb2.state_fingerprint()

    # Order-invariant evidentiary state hash across key docs
    key_docs = list(tasks[0].key_filenames[:2])
    r1a = sb1.call_tool("read_document", {"filename": key_docs[0]})
    assert sb1.score_tool_step("read_document", {"filename": key_docs[0]}, r1a) == 0.25
    # Repeat read yields 0.0 (anti-farming)
    r1a_dup = sb1.call_tool("read_document", {"filename": key_docs[0]})
    assert (
        sb1.score_tool_step("read_document", {"filename": key_docs[0]}, r1a_dup) == 0.0
    )
    sb1.call_tool("read_document", {"filename": key_docs[1]})

    sb2.call_tool("read_document", {"filename": key_docs[1]})
    sb2.call_tool("read_document", {"filename": key_docs[0]})
    assert sb1.state_fingerprint() == sb2.state_fingerprint()

    # Traversal error penalized
    bad = sb1.call_tool("read_document", {"filename": "../etc/passwd"})
    assert (
        sb1.score_tool_step("read_document", {"filename": "../etc/passwd"}, bad)
        == -0.25
    )

    # High-level turn_credit helpers
    batch = compute_gigpo_turn_advantages(
        [
            {
                "terminal_reward": 0.25,
                "turn_process_rewards": [0.30, -0.10],
                "turn_state_hashes": ["anchor_init", "state_a"],
            },
            {
                "terminal_reward": 0.50,
                "turn_process_rewards": [-0.25, 0.15],
                "turn_state_hashes": ["anchor_init", "state_b"],
            },
        ],
        episode_weight=0.5,
        step_weight=1.0,
        gamma=0.9,
    )
    assert batch.anchor_group_count == 1
    assert batch.episodes[0].turn_advantages[0] > 0.0
    assert batch.episodes[1].turn_advantages[0] < 0.0
    assert hash_anchor_state("anchor_init") == hash_anchor_state("anchor_init")

    grid = expand_turn_advantages_to_tokens(
        [ep.turn_advantages for ep in batch.episodes],
        [[(1, 3), (4, 6)], [(1, 3), (4, 6)]],
        seq_len=8,
    )
    assert len(grid) == 2 and len(grid[0]) == 8
    assert grid[0][0] == 0.0 and grid[0][3] == 0.0
    assert grid[0][1] > 0.0 and grid[1][1] < 0.0


def test_frontier_rl_runner_gigpo_turn_credit_and_adaptive_curriculum(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
    )

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: Any) -> Any:
            h = torch.tanh(self.q_proj(self.embed(input_ids)))
            return type("Out", (), {"logits": self.lm_head(h)})()

    tasks = default_client_matter_tasks()[:2]

    # 1. Constant terminal rewards (both 0.50) would normally skip the group under scalar RL,
    #    but GiGPO rescues the group via shared-anchor micro step advantages!
    torch.manual_seed(7)
    model_gigpo = _TinyLM()
    init_state = {k: v.detach().clone() for k, v in model_gigpo.state_dict().items()}

    def _constant_terminal_different_steps(
        _m: Any, _t: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        return FrontierRolloutSample(
            input_ids=[1, 2, 10, 11, 3, 12, 13],
            response_mask=[0, 0, 1, 1, 0, 1, 1],
            old_logprobs=[-1.0] * 6,
            deliverable_text="constant terminal",
            reward=0.50,
            turn_token_spans=[(1, 3), (4, 6)],
            turn_process_rewards=[0.30, -0.05] if ro_idx == 0 else [-0.25, 0.10],
            turn_state_hashes=[999, 1000 + ro_idx],
            policy_version=r_idx,
        )

    cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-2,
        rollout_group_size=2,
        seed=7,
    )
    runner_gigpo = FrontierRLRunner(
        cfg,
        model=model_gigpo,
        apply_lora=False,
        rollout_fn=_constant_terminal_different_steps,
    )
    res_gigpo = runner_gigpo.train_client_matters(
        tasks[:1],
        rounds=1,
        output_dir=tmp_path / "gigpo_run",
        turn_credit_mode="gigpo",
        step_credit_weight=1.0,
    )
    assert res_gigpo.rounds[0].turn_credit_mode == "gigpo"
    assert res_gigpo.rounds[0].retained_groups == 1
    assert res_gigpo.rounds[0].optimizer_steps == 1
    assert res_gigpo.rounds[0].anchor_group_count == 1
    assert res_gigpo.rounds[0].shared_step_fraction == 0.5
    delta_gigpo = math.sqrt(
        sum(
            float(torch.sum((p.detach() - init_state[n]) ** 2).item())
            for n, p in model_gigpo.named_parameters()
        )
    )
    assert delta_gigpo > 0.0

    # 2. Invalid turn_credit_mode fails closed
    with pytest.raises(ValueError, match="Unsupported turn_credit_mode"):
        runner_gigpo.train_client_matters(
            tasks[:1],
            rounds=1,
            output_dir=tmp_path / "bad_mode",
            turn_credit_mode="invalid_mode",
        )

    # 3. Adaptive Difficulty Curriculum prioritizes tasks & synthesizes self-play variants on mastery
    model_curr = _TinyLM()
    model_curr.load_state_dict(init_state)

    def _mastery_rollout(
        _m: Any, _t: Any, sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        is_first = sb.task.matter_id == tasks[0].matter_id
        # Task 0 mastered (pass_rate=1.0 -> triggers self-play synthesis!), Task 1 frontier (50%)
        reward = 0.95 if is_first else (0.90 if ro_idx == 0 else 0.10)
        return FrontierRolloutSample(
            input_ids=[1, 2, 10, 11, 12],
            response_mask=[0, 0, 1, 1, 1],
            old_logprobs=[-1.0, -1.0, -1.0, -1.0],
            deliverable_text="curriculum",
            reward=reward,
            all_criteria_passed=(reward >= 0.90),
            turn_token_spans=[(1, 4)],
            turn_process_rewards=[0.25 if ro_idx == 0 else -0.10],
            turn_state_hashes=[555],
            policy_version=r_idx,
        )

    runner_curr = FrontierRLRunner(
        cfg,
        model=model_curr,
        apply_lora=False,
        rollout_fn=_mastery_rollout,
    )
    res_curr = runner_curr.train_client_matters(
        tasks,
        rounds=2,
        output_dir=tmp_path / "curriculum_run",
        turn_credit_mode="hybrid",
        use_adaptive_curriculum=True,
        curriculum_synthesize_self_play=True,
    )
    assert len(res_curr.rounds) == 2
    assert res_curr.rounds[0].curriculum_frontier_fraction is not None
    assert res_curr.rounds[0].curriculum_synthesized_variants >= 1


def test_rl_benchmark_includes_passing_gigpo_turn_credit_ablation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from stateset_agents.evaluation.rl_benchmark import (
        RLBenchmarkConfig,
        run_rl_benchmark,
    )

    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo", "grpo"),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=True,
            include_rust_kernel_bench=False,
            include_turn_credit_ablation=True,
        ),
        output_dir=tmp_path / "bench_v13",
    )
    assert sc.turn_credit_ablation is not None
    tc = sc.turn_credit_ablation
    assert tc.proof_passed is True
    assert tc.gigpo_step_credit_accuracy == 1.0
    assert tc.scalar_step_credit_accuracy == 0.0
    assert tc.zero_prompt_leakage is True
    assert tc.gigpo_good_early_turn_adv > 0.0
    assert tc.gigpo_bad_early_turn_adv < 0.0
    assert tc.scalar_good_early_turn_adv < 0.0
    assert tc.scalar_bad_early_turn_adv > 0.0
    md = sc.render_markdown()
    assert "Multi-Turn Credit Ablation" in md
    assert "GiGPO" in md


def test_studio_rest_http_mcp_and_stdio_mcp_turn_credit_parity(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.router import create_studio_app

    app = create_studio_app(tmp_path)
    client = TestClient(app)

    payload = {
        "episodes": [
            {
                "terminal_reward": 0.25,
                "turn_process_rewards": [0.30, -0.10],
                "turn_state_hashes": [1001, 2001],
            },
            {
                "terminal_reward": 0.50,
                "turn_process_rewards": [-0.25, 0.15],
                "turn_state_hashes": [1001, 2002],
            },
        ],
        "episode_weight": 0.5,
        "step_weight": 1.0,
        "gamma": 0.9,
        "turn_spans": [[[1, 3], [4, 6]], [[1, 3], [4, 6]]],
        "seq_len": 8,
    }

    # 1. REST POST /api/weight-studio/rl/turn-credit
    r_rest = client.post("/api/weight-studio/rl/turn-credit", json=payload)
    assert r_rest.status_code == 200
    rest_data = r_rest.json()
    assert rest_data["anchor_group_count"] == 1
    assert rest_data["episodes"][0]["turn_advantages"][0] > 0.0
    assert rest_data["episodes"][1]["turn_advantages"][0] < 0.0
    assert len(rest_data["token_advantages"]) == 2
    assert len(rest_data["token_advantages"][0]) == 8
    assert rest_data["token_advantages"][0][0] == 0.0

    # 2. Streamable HTTP MCP tools/call for studio_turn_credit_audit
    r_mcp = client.post(
        "/api/weight-studio/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "studio_turn_credit_audit", "arguments": payload},
        },
    )
    assert r_mcp.status_code == 200
    mcp_res = r_mcp.json()["result"]
    assert not mcp_res.get("isError")
    mcp_data = json.loads(mcp_res["content"][0]["text"])
    assert mcp_data["anchor_group_count"] == 1
    assert mcp_data["token_advantages"] == rest_data["token_advantages"]

    # 3. Stdio MCP tool parity
    stdio_data = mcp_server.studio_turn_credit_audit(
        episodes=payload["episodes"],
        episode_weight=0.5,
        step_weight=1.0,
        gamma=0.9,
        turn_spans=payload["turn_spans"],
        seq_len=8,
        workspace=str(tmp_path),
    )
    assert stdio_data["anchor_group_count"] == 1
    assert stdio_data["token_advantages"] == rest_data["token_advantages"]
