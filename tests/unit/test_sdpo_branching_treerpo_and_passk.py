"""Unit and integration tests for v1.4 SDPO, entropy-guided branching TreeRPO, and Rust v0.5.0 pass@k/fork-point kernels."""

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
from stateset_agents.training.on_policy_distill import (
    SDPOConfig,
    build_hindsight_feedback,
    collect_branching_tree_rollouts,
    compute_sdpo_hindsight_logprobs,
    compute_teacher_logprobs_local,
)


def test_zero_eager_torch_imports_for_sdpo_and_benchmark() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import stateset_agents.training.on_policy_distill; "
                "import stateset_agents.evaluation.rl_benchmark; "
                "import stateset_agents.core.client_matter_sandbox; "
                "sys.exit(1 if 'torch' in sys.modules else 0)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rust_v050_fork_points_and_pass_at_k_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    u = np.array(
        [
            [0.10, 0.20, 1.95, 2.15, 0.25, 0.15],
            [0.05, 0.10, 0.15, 0.20, 1.50, 1.70],
        ],
        dtype=np.float64,
    )
    m = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    spans = [
        [(0, 2), (2, 4), (4, 6)],
        [(0, 2), (2, 4), (4, 6)],
    ]

    rust_fp = ra.select_entropy_fork_points(
        u, m, spans, max_forks_per_episode=1, min_uncertainty=0.8
    )
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_fp = ra.select_entropy_fork_points(
        u, m, spans, max_forks_per_episode=1, min_uncertainty=0.8
    )

    assert rust_fp["fork_turn_indices"] == [[1], [2]]
    assert py_fp["fork_turn_indices"] == rust_fp["fork_turn_indices"]
    assert rust_fp["total_forks_selected"] == 2
    assert py_fp["total_forks_selected"] == 2
    assert math.isclose(
        rust_fp["mean_prefix_reuse_fraction"],
        py_fp["mean_prefix_reuse_fraction"],
        abs_tol=1e-12,
    )
    np.testing.assert_allclose(
        rust_fp["turn_mean_uncertainty"], py_fp["turn_mean_uncertainty"], atol=1e-12
    )
    np.testing.assert_allclose(
        rust_fp["turn_max_uncertainty"], py_fp["turn_max_uncertainty"], atol=1e-12
    )

    # Restore Rust and test pass@k + τ-bench pass^k + large-N overflow stability
    monkeypatch.undo()
    tot = [8, 8, 4, 1000]
    cor = [4, 0, 4, 500]
    ks = [1, 2, 4, 8, 50]
    rust_pk = ra.compute_pass_at_k_batch(tot, cor, ks)
    monkeypatch.setattr(ra, "_RUST_AVAILABLE", False)
    py_pk = ra.compute_pass_at_k_batch(tot, cor, ks)

    assert rust_pk["ks"] == ks
    assert rust_pk["eligible_tasks"] == [4, 4, 4, 3, 1]
    assert py_pk["eligible_tasks"] == rust_pk["eligible_tasks"]
    np.testing.assert_allclose(rust_pk["pass_at_k"], py_pk["pass_at_k"], atol=1e-12)
    np.testing.assert_allclose(rust_pk["pass_pow_k"], py_pk["pass_pow_k"], atol=1e-12)
    np.testing.assert_allclose(
        rust_pk["pass_pow_k_iid"], py_pk["pass_pow_k_iid"], atol=1e-12
    )
    # Exact Chen et al. pass@1 on [4/8, 0/8, 4/4, 500/1000] = (0.5 + 0 + 1 + 0.5)/4 = 0.5
    assert math.isclose(rust_pk["pass_at_k"][0], 0.5, abs_tol=1e-12)
    # Overflow-free finite probability at n=1000, c=500, k=50
    assert 0.999999 < rust_pk["pass_at_k"][4] <= 1.0
    assert 0.0 <= rust_pk["pass_pow_k"][4] < 1e-12

    monkeypatch.undo()
    bench = ra.benchmark_rust_kernels(repeats=1)
    assert len(bench["kernels"]) == 32
    assert "select_entropy_fork_points" in bench["kernels"]
    assert "compute_pass_at_k_batch" in bench["kernels"]
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9


def test_client_matter_sandbox_snapshot_clone_isolation_and_validation() -> None:
    tasks = default_client_matter_tasks()
    sb = ClientMatterSandbox(tasks[0])
    sb.call_tool("list_matter_files", {})
    sb.call_tool("read_document", {"filename": tasks[0].key_filenames[0]})
    fp_before = sb.state_fingerprint()
    snap = sb.snapshot()

    # Clone & mutate independently; original and second sibling must remain untouched
    sib_a = ClientMatterSandbox.from_snapshot(tasks[0], snap)
    sib_b = sb.clone()
    assert sib_a.state_fingerprint() == fp_before
    assert sib_b.state_fingerprint() == fp_before

    sib_a.call_tool(
        "draft_work_product",
        {"title": "Sibling A Memo", "content": "Draft A content with details."},
    )
    sib_a.call_tool("signal_complete", {"summary": "A done"})

    assert sb.completed is False
    assert sb.deliverable == ""
    assert sb.steps_taken == 2
    assert sib_b.completed is False
    assert sib_b.deliverable == ""
    assert sib_b.steps_taken == 2
    assert sib_a.completed is True
    assert sib_a.steps_taken == 4

    # Cross-matter snapshot restoration fails closed
    with pytest.raises(ValueError, match="matter_id"):
        ClientMatterSandbox.from_snapshot(tasks[1], snap)


def test_collect_branching_tree_rollouts_entropy_fork_and_zero_sum_siblings() -> None:
    task = default_client_matter_tasks()[0]
    base_sb = ClientMatterSandbox(task)
    key_doc = task.key_filenames[0]

    def _pilot(sb: ClientMatterSandbox) -> dict[str, Any]:
        snaps: list[dict[str, Any]] = []
        snaps.append(sb.snapshot())
        sb.call_tool("list_matter_files", {})
        snaps.append(sb.snapshot())
        sb.call_tool("read_document", {"filename": key_doc})
        snaps.append(sb.snapshot())
        sb.call_tool("draft_work_product", {"content": "minimal pilot draft"})
        sb.call_tool("signal_complete", {})
        return {
            "turn_entropies": [[0.1, 0.15], [2.1, 2.3], [0.2, 0.18]],
            "turn_snapshots": snaps,
            "turn_rewards": [0.08, 0.1, 0.0],
            "terminal_reward": 0.2,
            "payload": "pilot",
        }

    def _branch(sb: ClientMatterSandbox, fork_t: int, b_idx: int) -> dict[str, Any]:
        assert fork_t == 1
        assert sb.steps_taken == 1
        sb.call_tool("read_document", {"filename": key_doc})
        sb.call_tool("draft_work_product", {"content": f"branch {b_idx}"})
        return {
            "turn_rewards": [0.1, 0.0],
            "terminal_reward": 1.0 if b_idx == 0 else 0.0,
            "payload": f"branch_{b_idx}",
        }

    res = collect_branching_tree_rollouts(
        base_sb,
        pilot_rollout_fn=_pilot,
        branch_rollout_fn=_branch,
        branch_factor=3,
        max_forks=1,
        min_uncertainty=0.8,
    )
    assert base_sb.steps_taken == 0
    assert res.fork_turn_indices == (1,)
    assert res.credits.branch_point_count == 1
    assert res.credits.leaf_count == 3
    assert res.credits.prefix_sharing_savings > 0.0
    assert len(res.leaf_rewards) == 3

    # Exact zero-sum sibling advantages at the fork parent (node 1)
    sibs = [n.node_id for n in res.nodes if n.parent_id == 1]
    assert len(sibs) == 3
    sib_sum = sum(res.credits.node_advantages[cid] for cid in sibs)
    assert abs(sib_sum) < 1e-12


def test_zero_teacher_sdpo_config_hindsight_and_plateau_escape(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = SDPOConfig(sdpo_coef=1.0, rl_coef=0.5, adv_clip=4.0)
    assert cfg.to_dict()["sdpo_coef"] == 1.0
    with pytest.raises(ValueError, match="sdpo_coef"):
        SDPOConfig(sdpo_coef=-0.1)

    fb = build_hindsight_feedback(
        ["Cite First Amendment Section 3"],
        passed_criteria=["Identify $50M threshold"],
        hint_text="Include $1,500 fee.",
    )
    assert "First Amendment Section 3" in fb
    assert "$1,500 fee" in fb

    # Validate FrontierRolloutSample fail-closed hindsight response alignment
    with pytest.raises(ValueError, match="active tokens"):
        FrontierRolloutSample(
            input_ids=[1, 2, 3, 4],
            response_mask=[0, 0, 1, 1],
            old_logprobs=[-1.0, -1.0, -1.0],
            hindsight_input_ids=[9, 8, 1, 2, 3, 4],
            hindsight_response_mask=[0, 0, 0, 0, 0, 1],
        )

    class _CausalToyLM(nn.Module):
        def __init__(self, vocab: int = 40, dim: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
            self.v = nn.Linear(dim, dim, bias=False)
            self.o = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> Any:
            h = self.embed(input_ids)
            attn = F.scaled_dot_product_attention(
                self.q(h).unsqueeze(1),
                self.k(h).unsqueeze(1),
                self.v(h).unsqueeze(1),
                is_causal=True,
            ).squeeze(1)
            return type("Out", (), {"logits": self.lm_head(self.o(h + attn))})()

    torch.manual_seed(77)
    base = _CausalToyLM()
    with torch.no_grad():
        for p in base.parameters():
            p.mul_(1.6)
    init_state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    stu_ids = torch.tensor(
        [[1, 2, 10, 11, 12, 13], [1, 3, 20, 21, 22, 23]], dtype=torch.long
    )
    stu_mask = torch.tensor(
        [[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.float32
    )
    hind_ids = torch.tensor(
        [[30, 31, 32, 1, 2, 10, 11, 12, 13], [33, 34, 35, 1, 3, 20, 21, 22, 23]],
        dtype=torch.long,
    )
    hind_mask = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1, 1]],
        dtype=torch.float32,
    )

    def _kl_gap(m: nn.Module) -> float:
        s_lp = (
            compute_teacher_logprobs_local(m, stu_ids, stu_mask)
            .cpu()
            .to(torch.float64)
            .numpy()
        )
        h_lp = (
            compute_sdpo_hindsight_logprobs(m, stu_mask, hind_ids, hind_mask)
            .cpu()
            .to(torch.float64)
            .numpy()
        )
        kl, _, _ = ra.compute_token_kl_divergence(
            s_lp, h_lp, stu_mask[:, 1:].cpu().to(torch.float64).numpy(), estimator="k3"
        )
        return float(kl)

    def _rollout(
        m: Any, _tok: Any, _sb: ClientMatterSandbox, r_idx: int, ro_idx: int
    ) -> FrontierRolloutSample:
        i = ro_idx % 2
        seq = stu_ids[i].tolist()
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
            response_mask=[int(x) for x in stu_mask[i].tolist()],
            old_logprobs=olp,
            reward=0.0,
            policy_version=r_idx,
            hindsight_input_ids=hind_ids[i].tolist(),
            hindsight_response_mask=[int(x) for x in hind_mask[i].tolist()],
        )

    tasks = default_client_matter_tasks()[:1]
    init_kl = _kl_gap(base)

    # Zero-teacher SDPO arm (all-zero outcome rewards, no external teacher!)
    m_sdpo = _CausalToyLM()
    m_sdpo.load_state_dict(init_state)
    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=2e-2,
            rollout_group_size=2,
        ),
        model=m_sdpo,
        apply_lora=False,
        rollout_fn=_rollout,
    )
    res_sdpo = runner.train_client_matters(
        tasks,
        rounds=4,
        output_dir=tmp_path / "sdpo",
        sdpo_coef=1.0,
        sdpo_rl_coef=0.0,
    )
    assert sum(r.optimizer_steps for r in res_sdpo.rounds) == 4
    assert all(r.sdpo_active_tokens > 0 for r in res_sdpo.rounds)
    assert _kl_gap(m_sdpo) < init_kl

    # Outcome-only control stays completely stalled at 0 steps
    m_ctrl = _CausalToyLM()
    m_ctrl.load_state_dict(init_state)
    ctrl_runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=4,
            lora_alpha=8,
            learning_rate=2e-2,
            rollout_group_size=2,
        ),
        model=m_ctrl,
        apply_lora=False,
        rollout_fn=_rollout,
    )
    res_ctrl = ctrl_runner.train_client_matters(
        tasks, rounds=4, output_dir=tmp_path / "ctrl", sdpo_coef=0.0
    )
    assert sum(r.optimizer_steps for r in res_ctrl.rounds) == 0


def test_benchmark_rl_sdpo_branching_proof_and_studio_mcp_parity(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents import mcp_server
    from stateset_agents.cli import app as cli_app
    from stateset_agents.weight_studio.mcp_bridge import (
        STUDIO_MCP_TOOLS,
        is_tool_read_only,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    # 1. Section 5 proof in run_rl_benchmark
    sc = run_rl_benchmark(
        RLBenchmarkConfig(
            objectives=("dr_cispo",),
            rounds=1,
            group_size=2,
            include_poisoned_stress_test=False,
            include_turn_credit_ablation=False,
            include_opd_proof=False,
            include_sdpo_branching_proof=True,
            include_rust_kernel_bench=False,
        )
    )
    assert sc.sdpo_branching_proof is not None
    assert sc.sdpo_branching_proof.proof_passed is True
    assert sc.sdpo_branching_proof.sdpo_kl_reduction_pct > 0.0
    assert sc.sdpo_branching_proof.prefix_sharing_savings > 0.0
    assert sc.sdpo_branching_proof.max_sibling_advantage_sum_abs < 1e-12
    md = sc.render_markdown()
    assert "Zero-Teacher SDPO & Entropy-Guided Branching TreeRPO Proof" in md

    # 2. Weight Studio REST + Streamable HTTP MCP (49 tools) + Stdio MCP (56 tools)
    assert len(STUDIO_MCP_TOOLS) == 61
    assert is_tool_read_only("studio_pass_at_k") is True
    assert is_tool_read_only("studio_select_fork_points") is True

    client = TestClient(create_studio_app(tmp_path))
    pk_req = {"total_samples": [8, 8], "correct_samples": [4, 2], "ks": [1, 2, 4]}
    r_pk = client.post("/api/weight-studio/rl/pass-at-k", json=pk_req)
    assert r_pk.status_code == 200, r_pk.text
    pk_data = r_pk.json()
    assert pk_data["num_tasks"] == 2
    assert math.isclose(pk_data["pass_at_k"][0], 0.375, abs_tol=1e-12)

    fp_req = {
        "token_uncertainties": [[0.1, 0.2, 1.9, 2.1, 0.2]],
        "turn_spans": [[[0, 2], [2, 4], [4, 5]]],
        "max_forks_per_episode": 1,
        "min_uncertainty": 0.8,
    }
    r_fp = client.post("/api/weight-studio/rl/fork-points", json=fp_req)
    assert r_fp.status_code == 200, r_fp.text
    fp_data = r_fp.json()
    assert fp_data["fork_turn_indices"] == [[1]]

    # HTTP MCP JSON-RPC calls
    for call_id, t_name, t_args in (
        (10, "studio_pass_at_k", pk_req),
        (11, "studio_select_fork_points", fp_req),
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

    # Stdio MCP functions parity
    stdio_pk = mcp_server.studio_pass_at_k(
        [8, 8], [4, 2], [1, 2, 4], workspace=str(tmp_path)
    )
    assert math.isclose(stdio_pk["pass_at_k"][0], 0.375, abs_tol=1e-12)
    stdio_fp = mcp_server.studio_select_fork_points(
        [[0.1, 0.2, 1.9, 2.1, 0.2]],
        [[[0, 2], [2, 4], [4, 5]]],
        max_forks_per_episode=1,
        min_uncertainty=0.8,
        workspace=str(tmp_path),
    )
    assert stdio_fp["fork_turn_indices"] == [[1]]

    # CLI help exposes --sdpo-coef on frontier-rl and --sdpo-branching-proof on benchmark-rl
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
        assert "--sdpo-coef" in r_help_rl.stdout
        r_help_bench = runner.invoke(cli_app, ["benchmark-rl", "--help"])
        assert r_help_bench.exit_code == 0
        assert "--sdpo-branching-proof" in r_help_bench.stdout
    finally:
        _ru.MAX_WIDTH = prev_width
        _ru.FORCE_TERMINAL = prev_ft
