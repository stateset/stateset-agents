"""Tests for On-Policy Reverse-KL Distillation (OPD), TreeRPO branching credit, Rust v0.4.0 parity, and Studio/MCP."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stateset_agents.core import rust_accelerator as ra
from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    default_client_matter_tasks,
)
from stateset_agents.training.on_policy_distill import (
    OPDConfig,
    TreeRolloutNode,
    compute_hybrid_opd_advantages,
    compute_tree_rpo_credits,
    create_openai_teacher_logprob_fn,
)


def test_rust_v040_opd_and_tree_rpo_bit_exact_parity() -> None:
    """Verify bit-exact parity between Rust v0.4.0 and NumPy/Python fallbacks for OPD & TreeRPO."""
    rng = np.random.default_rng(123)
    student = -rng.random((8, 16), dtype=np.float64) * 3.0 - 0.1
    teacher = student + rng.normal(0.0, 1.2, size=(8, 16))
    mask = (rng.random((8, 16)) > 0.25).astype(np.float64)
    rl_adv = rng.normal(0.0, 0.8, size=(8, 16))

    for center in (False, True):
        primary = ra.compute_opd_reverse_kl_advantages(
            student,
            teacher,
            mask,
            rl_advantages=rl_adv,
            opd_coef=0.75,
            rl_coef=1.0,
            adv_clip=2.0,
            center_per_token=center,
        )
        orig = ra._RUST_AVAILABLE
        ra._RUST_AVAILABLE = False
        try:
            fallback = ra.compute_opd_reverse_kl_advantages(
                student,
                teacher,
                mask,
                rl_advantages=rl_adv,
                opd_coef=0.75,
                rl_coef=1.0,
                adv_clip=2.0,
                center_per_token=center,
            )
        finally:
            ra._RUST_AVAILABLE = orig

        assert primary["active_tokens"] == fallback["active_tokens"]
        assert abs(primary["reverse_kl_mean"] - fallback["reverse_kl_mean"]) < 1e-12
        assert abs(primary["mean_logprob_gap"] - fallback["mean_logprob_gap"]) < 1e-12
        assert abs(primary["clipped_fraction"] - fallback["clipped_fraction"]) < 1e-12
        assert (
            float(np.max(np.abs(primary["advantages"] - fallback["advantages"])))
            < 1e-12
        )
        # Inactive mask positions must be exact 0.0
        assert float(np.max(np.abs(primary["advantages"][mask <= 0.0]))) == 0.0

    # TreeRPO depth-2 branching tree parity & mathematical invariants
    parents = [-1, 0, 0, 1, 1, 2, 2]
    rewards = [0.0, 0.0, 0.0, 1.0, 0.6, 0.2, 0.0]
    leaves = [False, False, False, True, True, True, True]

    for norm_std, loo in ((False, False), (True, False), (False, True)):
        p_tree = ra.compute_tree_branch_advantages(
            parents,
            rewards,
            leaves,
            gamma=0.95,
            normalize_std=norm_std,
            leave_one_out=loo,
        )
        orig = ra._RUST_AVAILABLE
        ra._RUST_AVAILABLE = False
        try:
            f_tree = ra.compute_tree_branch_advantages(
                parents,
                rewards,
                leaves,
                gamma=0.95,
                normalize_std=norm_std,
                leave_one_out=loo,
            )
        finally:
            ra._RUST_AVAILABLE = orig

        assert p_tree["branch_point_count"] == f_tree["branch_point_count"] == 3
        assert p_tree["leaf_count"] == f_tree["leaf_count"] == 4
        assert p_tree["max_depth"] == f_tree["max_depth"] == 2
        assert abs(p_tree["prefix_sharing_savings"] - 0.25) < 1e-12
        for a, b in zip(p_tree["node_values"], f_tree["node_values"], strict=True):
            assert abs(a - b) < 1e-12
        for a, b in zip(
            p_tree["node_advantages"], f_tree["node_advantages"], strict=True
        ):
            assert abs(a - b) < 1e-12
        # Exact zero-sum across siblings at every fork
        assert abs(p_tree["node_advantages"][1] + p_tree["node_advantages"][2]) < 1e-12
        assert abs(p_tree["node_advantages"][3] + p_tree["node_advantages"][4]) < 1e-12
        assert abs(p_tree["node_advantages"][5] + p_tree["node_advantages"][6]) < 1e-12

    # Cycle rejected fail-closed in both Rust & fallback
    with pytest.raises(ValueError):
        ra.compute_tree_branch_advantages([1, 0], [0.0, 0.0], [False, False])


def test_opd_config_tree_rpo_wrapper_and_remote_teacher_ssrf_guard() -> None:
    with pytest.raises(ValueError, match="opd_coef"):
        OPDConfig(opd_coef=-0.1)
    with pytest.raises(ValueError, match="adv_clip"):
        OPDConfig(adv_clip=0.0)

    # Reject remote plaintext HTTP teacher server (SSRF / cleartext guard)
    with pytest.raises(ValueError, match="HTTPS"):
        create_openai_teacher_logprob_fn("http://teacher.example.com/v1", "ergo-bf16")

    # Localhost mock vLLM echo-logprob teacher server works cleanly
    class _EchoTeacherHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt_ids = req["prompt"]
            # Echo logprobs has None at pos 0, then -0.5 for each predicted token
            resp = {
                "choices": [
                    {
                        "logprobs": {
                            "token_logprobs": [None] + [-0.5] * (len(prompt_ids) - 1)
                        }
                    }
                ]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _EchoTeacherHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        scorer = create_openai_teacher_logprob_fn(
            f"http://127.0.0.1:{port}/v1", "Amazon-FMR/Ergo-bf16"
        )
        lps = scorer([1, 2, 3, 4, 5])
        assert lps == [-0.5, -0.5, -0.5, -0.5]
    finally:
        server.shutdown()
        server.server_close()

    # High-level TreeRolloutNode wrapper
    tree_res = compute_tree_rpo_credits(
        [
            TreeRolloutNode(0, -1, 0.0, False),
            TreeRolloutNode(1, 0, 0.8, True),
            TreeRolloutNode(2, 0, 0.2, True),
        ]
    )
    assert tree_res.branch_point_count == 1
    assert abs(tree_res.node_advantages[1] - 0.3) < 1e-12
    assert abs(tree_res.node_advantages[2] - (-0.3)) < 1e-12

    # High-level hybrid OPD helper
    hybrid = compute_hybrid_opd_advantages(
        [[-2.0, -1.0]],
        [[-1.0, -1.0]],
        [[1.0, 1.0]],
        rl_advantages=[[0.5, -0.5]],
        config=OPDConfig(opd_coef=0.5, rl_coef=1.0),
    )
    assert abs(float(hybrid["advantages"][0, 0]) - 1.0) < 1e-12
    assert abs(float(hybrid["advantages"][0, 1]) - (-0.5)) < 1e-12


def test_frontier_rl_runner_hybrid_gigpo_plus_opd_and_benchmark_opd_proof(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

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
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: Any) -> Any:
            h = torch.tanh(self.q_proj(self.embed(input_ids)))
            return type("Out", (), {"logits": self.lm_head(h)})()

    torch.manual_seed(11)
    student = _TinyLM()
    tasks = default_client_matter_tasks()[:1]

    # Sample-provided teacher_logprobs + GiGPO turn credit on constant-zero terminal reward
    def _hybrid_rollout(
        _m: Any, _t: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        return FrontierRolloutSample(
            input_ids=[1, 2, 10, 11, 3, 12, 13],
            response_mask=[0, 0, 1, 1, 0, 1, 1],
            old_logprobs=[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
            teacher_logprobs=[-0.5, -0.5, -0.5, -0.5, -0.5, -0.5],
            deliverable_text="hybrid",
            reward=0.0,
            turn_token_spans=[(1, 3), (4, 6)],
            turn_process_rewards=[0.25, -0.1] if ro_idx == 0 else [-0.25, 0.1],
            turn_state_hashes=[700, 701 + ro_idx],
            policy_version=r_idx,
        )

    cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-2,
        rollout_group_size=2,
        seed=11,
    )
    runner = FrontierRLRunner(
        cfg, model=student, apply_lora=False, rollout_fn=_hybrid_rollout
    )
    res = runner.train_client_matters(
        tasks,
        rounds=2,
        output_dir=tmp_path / "hybrid_opd_gigpo",
        turn_credit_mode="gigpo",
        opd_coef=0.5,
        opd_rl_coef=1.0,
    )
    assert res.rounds[0].optimizer_steps == 1
    assert res.rounds[0].opd_active_tokens == 8
    assert res.rounds[0].opd_reverse_kl > 0.0
    assert res.rounds[0].anchor_group_count == 1

    # End-to-end benchmark-rl OPD convergence proof
    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo",),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=False,
            include_rust_kernel_bench=False,
            include_turn_credit_ablation=False,
            include_opd_proof=True,
        ),
        output_dir=tmp_path / "bench_opd",
    )
    assert sc.opd_distillation_proof is not None
    opd = sc.opd_distillation_proof
    assert opd.proof_passed is True
    assert opd.opd_optimizer_steps == 4
    assert opd.outcome_only_optimizer_steps == 0
    assert opd.outcome_only_parameter_l2_delta == 0.0
    assert opd.final_reverse_kl_k3 < opd.initial_reverse_kl_k3
    assert opd.kl_reduction_pct > 25.0
    assert "On-Policy Reverse-KL Distillation Proof" in sc.render_markdown()


def test_studio_rest_http_mcp_and_stdio_mcp_opd_and_tree_parity(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.weight_studio.router import create_studio_app

    app = create_studio_app(tmp_path)
    client = TestClient(app)

    opd_req = {
        "student_logprobs": [[-2.0, -1.0, -0.5]],
        "teacher_logprobs": [[-1.0, -1.0, -2.0]],
        "mask": [[1.0, 1.0, 0.0]],
        "rl_advantages": [[0.2, -0.2, 5.0]],
        "opd_coef": 0.5,
        "rl_coef": 1.0,
    }
    r_opd = client.post("/api/weight-studio/rl/opd-preview", json=opd_req)
    assert r_opd.status_code == 200
    opd_data = r_opd.json()
    assert opd_data["active_tokens"] == 2
    assert opd_data["advantages"][0][2] == 0.0
    assert abs(opd_data["advantages"][0][0] - 0.7) < 1e-6

    r_mcp_opd = client.post(
        "/api/weight-studio/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {"name": "studio_opd_preview", "arguments": opd_req},
        },
    )
    assert r_mcp_opd.status_code == 200
    mcp_opd_data = json.loads(r_mcp_opd.json()["result"]["content"][0]["text"])
    assert mcp_opd_data["advantages"] == opd_data["advantages"]

    stdio_opd = mcp_server.studio_opd_preview(
        student_logprobs=opd_req["student_logprobs"],
        teacher_logprobs=opd_req["teacher_logprobs"],
        mask=opd_req["mask"],
        rl_advantages=opd_req["rl_advantages"],
        opd_coef=0.5,
        rl_coef=1.0,
        workspace=str(tmp_path),
    )
    assert stdio_opd["advantages"] == opd_data["advantages"]

    tree_req = {
        "nodes": [
            {"parent_id": -1, "reward": 0.0, "is_leaf": False},
            {"parent_id": 0, "reward": 0.0, "is_leaf": False},
            {"parent_id": 0, "reward": 0.0, "is_leaf": False},
            {"parent_id": 1, "reward": 1.0, "is_leaf": True},
            {"parent_id": 1, "reward": 0.6, "is_leaf": True},
            {"parent_id": 2, "reward": 0.2, "is_leaf": True},
            {"parent_id": 2, "reward": 0.0, "is_leaf": True},
        ],
        "gamma": 1.0,
    }
    r_tree = client.post("/api/weight-studio/rl/tree-credit", json=tree_req)
    assert r_tree.status_code == 200
    tree_data = r_tree.json()
    assert tree_data["branch_point_count"] == 3
    assert tree_data["prefix_sharing_savings"] == 0.25

    r_mcp_tree = client.post(
        "/api/weight-studio/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {"name": "studio_tree_credit_audit", "arguments": tree_req},
        },
    )
    assert r_mcp_tree.status_code == 200
    mcp_tree_data = json.loads(r_mcp_tree.json()["result"]["content"][0]["text"])
    assert mcp_tree_data == tree_data

    stdio_tree = mcp_server.studio_tree_credit_audit(
        nodes=tree_req["nodes"], gamma=1.0, workspace=str(tmp_path)
    )
    assert stdio_tree == tree_data
