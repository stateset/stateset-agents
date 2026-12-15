"""Unit tests for fused tiled linear+logprob+entropy, TreeRolloutEngine, Golden Path, and GPU readiness."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest


def test_fused_tiled_linear_logprob_entropy_matches_full_autograd() -> None:
    torch = pytest.importorskip("torch")
    from stateset_agents.training.chunked_rl_loss import (
        chunked_rl_policy_loss,
        fused_linear_logprob_entropy,
    )

    torch.manual_seed(31)
    n_rows, hidden_dim, vocab = 14, 12, 64

    for use_bias in (True, False):
        h1 = torch.randn(n_rows, hidden_dim, requires_grad=True)
        w1 = torch.randn(vocab, hidden_dim, requires_grad=True)
        b1 = torch.randn(vocab, requires_grad=True) if use_bias else None

        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        b2 = b1.detach().clone().requires_grad_(True) if b1 is not None else None

        labels = torch.randint(0, vocab, (n_rows,))
        mask = torch.ones(n_rows)
        mask[0] = 0.0
        mask[5] = 0.0
        mask[11] = 0.0

        # Reference full-logit forward + backward with BOTH lp and entropy gradients
        logits = torch.nn.functional.linear(h1, w1, b1)
        scores = logits - logits.amax(dim=-1, keepdim=True).detach()
        inactive = mask == 0
        scores = scores.masked_fill(inactive.unsqueeze(-1), 0.0)
        safe_labels = labels.masked_fill(inactive, 0)
        lse = torch.logsumexp(scores, dim=-1)
        log_p = scores - lse.unsqueeze(-1)
        probs = torch.exp(log_p)
        lp_ref = log_p.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask
        ent_ref = -(probs * log_p).sum(dim=-1) * mask

        g_lp = torch.randn(n_rows)
        g_ent = torch.randn(n_rows)
        (g_lp * lp_ref + g_ent * ent_ref).sum().backward()

        # Fused tiled-vocab kernel (uneven vocab_block_size=19)
        lp_fused, ent_fused = fused_linear_logprob_entropy(
            h2, w2, labels, mask, lm_head_bias=b2, vocab_block_size=19
        )
        (g_lp * lp_fused + g_ent * ent_fused).sum().backward()

        assert torch.allclose(lp_ref, lp_fused, atol=1e-5, rtol=1e-4)
        assert torch.allclose(ent_ref, ent_fused, atol=1e-5, rtol=1e-4)
        assert h1.grad is not None and h2.grad is not None
        assert w1.grad is not None and w2.grad is not None
        assert torch.allclose(h1.grad, h2.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)
        if b1 is not None and b2 is not None:
            assert b1.grad is not None and b2.grad is not None
            assert torch.allclose(b1.grad, b2.grad, atol=1e-4, rtol=1e-4)

    # End-to-end chunked_rl_policy_loss with vocab_block_size reports fused_tiled_linear
    h_seq = torch.randn(2, 16, hidden_dim, requires_grad=True)
    w_seq = torch.randn(vocab, hidden_dim, requires_grad=True)
    ids = torch.randint(0, vocab, (2, 16))
    rmask = torch.ones(2, 16)
    rmask[:, :4] = 0.0
    old_lp = torch.zeros(2, 15)
    adv = torch.tensor([1.0, -1.0])

    out = chunked_rl_policy_loss(
        h_seq,
        w_seq,
        ids,
        rmask,
        old_lp,
        adv,
        algorithm="dr_cispo",
        entropy_coef=0.05,
        chunk_size=6,
        vocab_block_size=19,
    )
    assert out["kernel_backend"] == "fused_tiled_linear"
    out["loss"].backward()
    assert h_seq.grad is not None and torch.isfinite(h_seq.grad).all()
    assert w_seq.grad is not None and torch.isfinite(w_seq.grad).all()


def test_tree_rollout_engine_prefix_branching_kv_savings_and_credit() -> None:
    from stateset_agents.core.mcp_rl_env import (
        CommerceLedgerSandbox,
        MCPRLEnvironment,
    )
    from stateset_agents.core.trajectory import ConversationTurn
    from stateset_agents.training.tree_rollouts import (
        TreeRolloutConfig,
        TreeRolloutEngine,
    )

    def _make_env() -> MCPRLEnvironment:
        sb = CommerceLedgerSandbox()
        return MCPRLEnvironment(
            tool_executor=sb.call_tool,
            state_verifier=lambda st, _h: sb.verify_order_refunded(
                "ORD-77701", should_be_refunded=True
            ),
            max_turns=4,
        )

    async def _policy(
        obs: str, meta: dict[str, Any], turn_idx: int
    ) -> ConversationTurn:
        if turn_idx == 0:
            # Shared prefix turn: inspect order before branching
            return ConversationTurn(
                role="assistant",
                content='<tool_call>{"name": "get_order", "arguments": {"order_id": "ORD-77701"}}</tool_call>',
            )
        b_idx = int(meta.get("branch_index", 0))
        if b_idx % 2 == 0:
            # Winning sibling branches issue the refund and confirm
            if turn_idx == 1:
                return ConversationTurn(
                    role="assistant",
                    content='<tool_call>{"name": "issue_refund", "arguments": {"order_id": "ORD-77701", "reason": "damaged"}}</tool_call>',
                )
            return ConversationTurn(
                role="assistant", content="Refund issued for ORD-77701."
            )
        # Losing sibling branches refuse without refunding
        return ConversationTurn(role="assistant", content="Unable to refund.")

    engine = TreeRolloutEngine(
        TreeRolloutConfig(
            branch_factor=4,
            branch_at_turn=1,
            max_turns=4,
            advantage_mode="group_mean",
        )
    )
    res = asyncio.run(
        engine.run_tree_episode(
            env_factory=_make_env,
            scenario={"target_order_id": "ORD-77701", "prompt": "Refund ORD-77701"},
            policy_fn=_policy,
            episode_id="tree-commerce-1",
            domain="commerce",
        )
    )
    assert res.branch_factor == 4
    assert res.shared_prefix_turns == 1
    assert res.prefix_cache_savings_pct > 0.0
    assert res.total_tokens_generated < res.naive_tokens_without_prefix_cache
    assert res.verified_pass_rate == pytest.approx(0.5)
    assert len(res.branches) == 4
    # Even branches succeeded (positive mean adv), odd branches failed (negative mean adv)
    assert res.branches[0].verified is True
    assert res.branches[1].verified is False
    assert res.branches[0].mean_advantage > res.branches[1].mean_advantage


def test_golden_path_rl_facade_exports_all_symbols() -> None:
    import stateset_agents.rl as rl

    assert len(rl.__all__) >= 20
    for name in rl.__all__:
        obj = getattr(rl, name)
        assert obj is not None


def test_prepare_a_plus_gpu_run_script(tmp_path: Path) -> None:
    from scripts.prepare_a_plus_gpu_run import build_a_plus_readiness_bundle

    rep = build_a_plus_readiness_bundle(tmp_path, cloud="runpod", gpus=4)
    assert (tmp_path / "flagship_qwen3_8b_plan.json").is_file()
    assert (tmp_path / "qwen4_35b_a3b_bundle" / "launch.sh").is_file()
    assert (tmp_path / "readiness_report.json").is_file()
    assert rep["bundles"]["frontier_qwen4_35b_a3b"]["recommended_nodes"] == 1


@pytest.mark.parametrize(
    "algo", ("grpo", "dr_grpo", "gspo", "dapo", "cispo", "dr_cispo")
)
def test_chunked_and_fused_policy_loss_match_objectives_policy_loss(algo: str) -> None:
    """Verify exact numerical parity between chunked_rl_policy_loss and objectives.policy_loss."""
    torch = pytest.importorskip("torch")
    from stateset_agents.training.chunked_rl_loss import chunked_rl_policy_loss
    from stateset_agents.training.objectives import OBJECTIVES, policy_loss
    from stateset_agents.training.rl_losses import gather_token_logprobs

    torch.manual_seed(101)
    bsz, seq_len, hidden_dim, vocab = 3, 14, 10, 48
    h_ref = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, requires_grad=True)
    ids = torch.randint(0, vocab, (bsz, seq_len))
    rmask = torch.ones(bsz, seq_len)
    rmask[:, :4] = 0.0

    # Slightly perturbed old/ref logprobs to exercise clipping, ratios, and KL
    with torch.no_grad():
        base_logits = torch.nn.functional.linear(h_ref, w_ref)
        base_lp, shift_mask = gather_token_logprobs(base_logits, ids, rmask)
        old_lp = base_lp + 0.05 * torch.randn_like(base_lp)
        ref_lp = base_lp - 0.03 * torch.randn_like(base_lp)
    adv = torch.tensor([1.2, -0.7, 0.3], dtype=torch.float32)

    # Reference via declarative PolicyObjective
    obj = OBJECTIVES[algo]
    kl_coef = 0.05 if obj.kl == "k3_sequence" else 0.0
    if obj.aggregate == "seq_sum_const":
        obj = obj.with_(max_completion_length=seq_len - 1)
    if kl_coef > 0.0:
        obj = obj.with_(kl_coef=kl_coef)

    logits_ref = torch.nn.functional.linear(h_ref, w_ref)
    lp_ref, mask_ref = gather_token_logprobs(logits_ref, ids, rmask)
    ref_out = policy_loss(
        logp_cur=lp_ref,
        mask=mask_ref,
        advantages=adv,
        objective=obj,
        logp_old=old_lp,
        logp_ref=ref_lp if kl_coef > 0.0 else None,
    )
    ref_out.loss.backward()
    assert h_ref.grad is not None and w_ref.grad is not None

    # Compare both torch_chunked and fused_tiled_linear backends against PolicyObjective
    for v_block in (None, 17):
        h_c = h_ref.detach().clone().requires_grad_(True)
        w_c = w_ref.detach().clone().requires_grad_(True)
        out = chunked_rl_policy_loss(
            h_c,
            w_c,
            ids,
            rmask,
            old_lp,
            adv,
            algorithm=algo,
            ref_logprobs=ref_lp if kl_coef > 0.0 else None,
            kl_coef=kl_coef,
            chunk_size=5,
            max_completion_length=seq_len - 1,
            vocab_block_size=v_block,
        )
        out["loss"].backward()
        assert torch.allclose(out["loss"], ref_out.loss, atol=1e-5, rtol=1e-4)
        assert out["clip_fraction"] == pytest.approx(
            ref_out.metrics["clip_fraction"], abs=1e-5
        )
        assert h_c.grad is not None and w_c.grad is not None
        assert torch.allclose(h_c.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(w_c.grad, w_ref.grad, atol=1e-4, rtol=1e-4)
