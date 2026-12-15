"""Unit tests for Open-Weight RL kernel, CAA surgery, flywheel guard, and sandbox hardening."""

from __future__ import annotations

import math
from typing import Any

import pytest


def test_triton_analytical_backward_formula_matches_autograd() -> None:
    """Verify the exact SRAM backward formula used by `_bwd_kernel` matches PyTorch autograd."""
    torch = pytest.importorskip("torch")

    torch.manual_seed(123)
    n_rows, vocab = 12, 64
    logits = torch.randn(n_rows, vocab, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (n_rows,))
    mask = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])

    # Reference PyTorch forward + backward
    scores = logits - logits.amax(dim=-1, keepdim=True).detach()
    lse = torch.logsumexp(scores, dim=-1)
    log_p = scores - lse.unsqueeze(-1)
    p = torch.exp(log_p)
    selected = log_p.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * mask
    ent = -(p * log_p).sum(dim=-1) * mask

    g_lp = torch.randn(n_rows)
    g_ent = torch.randn(n_rows)
    loss = (g_lp * selected + g_ent * ent).sum()
    (grad_ref,) = torch.autograd.grad(loss, logits)

    # Analytical SRAM backward formula implemented in `_bwd_kernel`:
    # d_z_j = mask * (g_lp * (1_{j==y} - p_j) - g_ent * p_j * (log_p_j + H))
    with torch.no_grad():
        one_hot = torch.nn.functional.one_hot(labels, num_classes=vocab).to(
            torch.float32
        )
        h_unmasked = -(p * log_p).sum(dim=-1, keepdim=True)
        grad_analytical = mask.unsqueeze(-1) * (
            g_lp.unsqueeze(-1) * (one_hot - p)
            - g_ent.unsqueeze(-1) * p * (log_p + h_unmasked)
        )

    assert torch.allclose(grad_ref, grad_analytical, atol=1e-5, rtol=1e-5)


def test_chunked_loss_use_triton_flag_and_liger_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from stateset_agents.training import chunked_rl_loss as mod
    from stateset_agents.training import (
        chunked_rl_policy_loss,
        liger_fused_linear_ce_available,
    )

    assert isinstance(liger_fused_linear_ce_available(), bool)

    torch.manual_seed(9)
    h = torch.randn(2, 16, 8, requires_grad=True)
    w = torch.randn(32, 8, requires_grad=True)
    ids = torch.randint(0, 32, (2, 16))
    mask = torch.ones(2, 16)
    mask[:, :4] = 0.0
    old_lp = torch.zeros(2, 15)
    adv = torch.tensor([1.0, -1.0])

    # Even if Triton availability is monkeypatched True, use_triton=False must report torch_chunked.
    monkeypatch.setattr(mod, "triton_chunked_logprobs_available", lambda: True)
    out = chunked_rl_policy_loss(
        h,
        w,
        ids,
        mask,
        old_lp,
        adv,
        algorithm="gspo",
        entropy_coef=0.05,
        chunk_size=5,
        use_triton=False,
    )
    assert out["kernel_backend"] == "torch_chunked"
    out["loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()


def test_gpu_surgery_multimodal_layers_attention_mask_and_peft_base_layer() -> None:
    torch = pytest.importorskip("torch")
    from stateset_agents.weight_studio.gpu_surgery import (
        bake_torch_caa_steering,
        extract_torch_caa_vector,
        find_transformer_layers,
    )

    nn_module: Any = torch.nn.Module

    class _FakePEFTLinear(nn_module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.base_layer(x)

    class _FakeBlock(nn_module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = _FakePEFTLinear(dim)

        def forward(self, x: Any) -> Any:
            return x + self.mlp.down_proj(x)

    class _FakeMultimodalLM(nn_module):
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, dim)
            with torch.no_grad():
                # Make pad token id=0 have huge activation so masking is clearly tested
                self.embed.weight[0].fill_(1000.0)
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList(
                [_FakeBlock(dim), _FakeBlock(dim)]
            )

        def forward(self, input_ids: Any, attention_mask: Any | None = None) -> Any:
            h = self.embed(input_ids)
            for layer in self.language_model.layers:
                h = layer(h)
            return h

    torch.manual_seed(42)
    model = _FakeMultimodalLM()
    layers = find_transformer_layers(model)
    assert len(layers) == 2

    # Padded batches: token 0 is pad (huge norm=1000); mask zeros it out
    pos_ids = torch.tensor([[1, 2, 0, 0]])
    neg_ids = torch.tensor([[3, 4, 0, 0]])
    pos_mask = torch.tensor([[1, 1, 0, 0]])
    neg_mask = torch.tensor([[1, 1, 0, 0]])

    caa_masked = extract_torch_caa_vector(
        model,
        pos_ids,
        neg_ids,
        positive_attention_mask=pos_mask,
        negative_attention_mask=neg_mask,
    )
    caa_unpadded = extract_torch_caa_vector(
        model,
        torch.tensor([[1, 2]]),
        torch.tensor([[3, 4]]),
    )
    assert torch.allclose(
        caa_masked["direction_tensor"],
        caa_unpadded["direction_tensor"],
        atol=1e-4,
        rtol=1e-4,
    )

    # Bake into PEFT-wrapped base_layer and verify exact rollback
    orig_w = layers[0].mlp.down_proj.base_layer.weight.detach().clone()
    baked = bake_torch_caa_steering(
        model,
        caa_masked["direction_tensor"],
        layer_index=0,
        alpha=0.5,
    )
    assert baked["baked"] is True
    assert baked["mode"] == "rank1_weight_bake"
    assert not torch.allclose(layers[0].mlp.down_proj.base_layer.weight, orig_w)
    baked["rollback"]()
    assert torch.allclose(layers[0].mlp.down_proj.base_layer.weight, orig_w)


def test_flywheel_guard_nan_entropy_and_zero_kl_floor() -> None:
    from stateset_agents.training.rl_flywheel_guard import (
        GuardThresholds,
        OnlineRewardHackingGuard,
    )

    guard = OnlineRewardHackingGuard(
        thresholds=GuardThresholds(min_entropy=0.1, min_kl_floor=0.02)
    )
    rollouts = [{"prompt": "hi", "response": "hello world", "token_count": 10}]

    # Non-finite entropy must trigger HALT_AND_ROLLBACK and bump KL from 0.0
    rep_nan = guard.check_step(
        1, rollouts, current_kl_coef=0.0, mean_entropy=float("nan")
    )
    assert rep_nan["action"] == "HALT_AND_ROLLBACK"
    assert rep_nan["recommended_kl_coef"] > 0.0
    assert any("Non-finite" in a for a in rep_nan["alerts"])

    rep_inf = guard.check_step(2, rollouts, current_kl_coef=0.0, mean_entropy=math.inf)
    assert rep_inf["action"] == "HALT_AND_ROLLBACK"

    # Low finite entropy with current_kl_coef=0.0 must still bump above 0.0
    rep_low = guard.check_step(3, rollouts, current_kl_coef=0.0, mean_entropy=0.01)
    assert rep_low["action"] == "INCREASE_KL"
    assert rep_low["recommended_kl_coef"] == pytest.approx(0.03)


def test_sandbox_pool_docker_code_scenario_flag() -> None:
    from stateset_agents.core.sandbox_pool import MultiDomainSandboxPool

    pool = MultiDomainSandboxPool(max_concurrency=2)
    env = pool._build_env("docker_code", max_turns=3, scenario={"use_docker": False})
    assert env is not None


def test_vllm_sleep_wake_always_wakes_on_push_error_and_aborts_on_sleep_failure(
    tmp_path: Any,
) -> None:
    from stateset_agents.training.disaggregated_rl import (
        DisaggregatedRLConfig,
        DisaggregatedRLRuntime,
    )
    from stateset_agents.weight_studio.live_serving import LiveServingBridge

    # Case 1: sleep fails -> weight_push_fn must NOT run and wake_up is skipped
    calls_fail: list[str] = []
    pushed = {"called": False}

    def http_sleep_fail(
        url: str, payload: dict, headers: dict, timeout: float
    ) -> tuple[int, dict]:
        calls_fail.append(url)
        return 503, {"error": "busy"}

    rt1 = DisaggregatedRLRuntime(
        DisaggregatedRLConfig(live_vllm_endpoint="http://127.0.0.1:8000/v1"),
        workspace_root=tmp_path,
        serving_bridge=LiveServingBridge(tmp_path, http_caller=http_sleep_fail),
    )
    res1 = rt1.sync_vllm_sleep_wake(
        level=1, weight_push_fn=lambda: pushed.update({"called": True}) or {"ok": True}
    )
    assert res1 is not None
    assert res1["synced"] is False
    assert pushed["called"] is False
    assert len(calls_fail) == 1 and calls_fail[0].endswith("/sleep")

    # Case 2: sleep succeeds, weight_push_fn raises -> wake_up MUST still execute
    calls_err: list[str] = []

    def http_ok(
        url: str, payload: dict, headers: dict, timeout: float
    ) -> tuple[int, dict]:
        calls_err.append(url)
        return 200, {"ok": True}

    rt2 = DisaggregatedRLRuntime(
        DisaggregatedRLConfig(live_vllm_endpoint="http://127.0.0.1:8000/v1"),
        workspace_root=tmp_path,
        serving_bridge=LiveServingBridge(tmp_path, http_caller=http_ok),
    )

    def _boom() -> dict[str, Any]:
        raise RuntimeError("NCCL broadcast failed")

    with pytest.raises(RuntimeError, match="NCCL broadcast failed"):
        rt2.sync_vllm_sleep_wake(level=1, weight_push_fn=_boom)

    assert len(calls_err) == 2
    assert calls_err[0].endswith("/sleep")
    assert calls_err[1].endswith("/wake_up")
    assert rt2.metrics.weight_syncs_completed == 0


def test_adaptive_sandbox_loop_halts_early_on_guard_rollback() -> None:
    import asyncio

    from stateset_agents.core.sandbox_pool import MultiDomainSandboxPool
    from stateset_agents.core.trajectory import ConversationTurn
    from stateset_agents.training.adaptive_curriculum import (
        AdaptiveDifficultyCurriculum,
        CurriculumTask,
    )
    from stateset_agents.training.disaggregated_rl import DisaggregatedRLRuntime
    from stateset_agents.training.rl_flywheel_guard import OnlineRewardHackingGuard

    pool = MultiDomainSandboxPool(max_concurrency=2)
    curriculum = AdaptiveDifficultyCurriculum(
        [
            CurriculumTask(
                task_id="t1",
                domain="commerce",
                prompt="Refund ORD-77701",
                scenario={"target_order_id": "ORD-77701"},
            )
        ]
    )
    rt = DisaggregatedRLRuntime()
    guard = OnlineRewardHackingGuard()

    async def _policy(
        obs: str, meta: dict[str, Any], turn_idx: int
    ) -> ConversationTurn:
        return ConversationTurn(role="assistant", content="Done.")

    async def _learner(episodes: list[dict[str, Any]], step: int) -> dict[str, Any]:
        # Emit NaN entropy on step 1 -> guard triggers HALT_AND_ROLLBACK
        return {"loss": 0.1, "entropy": float("nan")}

    out = asyncio.run(
        rt.run_adaptive_sandbox_loop(
            pool=pool,
            curriculum=curriculum,
            policy_fn=_policy,
            learner_step_fn=_learner,
            num_steps=5,
            batch_size=1,
            hacking_guard=guard,
            synthesize_self_play=False,
        )
    )
    assert out["halted_early"] is True
    assert len(out["steps"]) == 1
    assert out["steps"][0]["guard_action"] == "HALT_AND_ROLLBACK"


def test_studio_callback_rejects_nan_snapshot_and_rolls_back_on_guard_halt(
    tmp_path: Any,
) -> None:
    torch = pytest.importorskip("torch")
    from stateset_agents.training.studio_callback import StudioTelemetryCallback

    model = torch.nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)

    cb = StudioTelemetryCallback(run_name="rollback-test", workspace_root=tmp_path)
    # Step 1: healthy improvement -> saved as best snapshot
    r1 = cb.enforce_step(model, 1, {"reward": 0.8})
    assert r1["rolled_back"] is False
    assert cb._best_reward == pytest.approx(0.8)

    # Corrupt weights + NaN reward -> must NOT overwrite best snapshot
    with torch.no_grad():
        model.weight.fill_(99.0)
    assert cb.snapshot_model(model, step=2, reward=float("nan")) is False
    assert cb._best_reward == pytest.approx(0.8)

    # Guard HALT_AND_ROLLBACK -> must restore the step-1 healthy weights
    r2 = cb.enforce_step(
        model,
        2,
        {"reward": float("nan")},
        guard_report={"action": "HALT_AND_ROLLBACK", "alerts": ["entropy NaN"]},
    )
    assert r2["rolled_back"] is True
    assert cb.rollbacks_executed == 1
    assert torch.allclose(model.weight, torch.ones_like(model.weight))


def test_every_frontier_rl_model_has_explicit_cluster_node_recommendation() -> None:
    from stateset_agents.training.frontier_rl import (
        _RECOMMENDED_CLUSTER_NODES,
        FRONTIER_RL_MODELS,
    )

    missing = set(FRONTIER_RL_MODELS) - set(_RECOMMENDED_CLUSTER_NODES)
    assert not missing, f"Missing _RECOMMENDED_CLUSTER_NODES entries: {sorted(missing)}"
    assert _RECOMMENDED_CLUSTER_NODES["qwen4-35b-a3b"] == 1


def test_chunked_model_multimodal_extraction_and_exact_fallback_entropy() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from stateset_agents.training.chunked_rl_loss import (
        chunked_gather_token_logprobs,
        chunked_model_token_logprobs,
        extract_lm_head_and_backbone,
    )

    nn_module: Any = torch.nn.Module

    class _PEFTHead(nn_module):
        def __init__(self, hidden: int, vocab: int) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(hidden, vocab, bias=False)

    class _NestedMultimodal(nn_module):
        def __init__(self, vocab: int = 32, hidden: int = 8) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Embedding(vocab, hidden)
            self.lm_head = _PEFTHead(hidden, vocab)

    mm = _NestedMultimodal()
    parts = extract_lm_head_and_backbone(mm)
    assert parts is not None
    assert parts[0] is mm.model.language_model
    assert parts[1] is mm.lm_head.base_layer.weight

    # Monolithic model (no backbone/lm_head split) exercises fallback path with exact entropy
    class _MonolithicLM(nn_module):
        def __init__(self, vocab: int = 32, hidden: int = 8) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, hidden)
            self.proj = torch.nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: Any) -> Any:
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    torch.manual_seed(17)
    mono = _MonolithicLM()
    ids = torch.randint(0, 32, (2, 10))
    mask = torch.ones(2, 10)
    mask[:, :3] = 0.0

    lp_fb, m_fb, ent_fb = chunked_model_token_logprobs(
        mono, ids, mask, return_entropy=True
    )
    lp_ref, m_ref, ent_ref = chunked_gather_token_logprobs(
        mono.emb(ids), mono.proj.weight, ids, mask, return_entropy=True
    )
    assert float(ent_fb.sum().item()) > 0.0
    assert torch.allclose(lp_fb, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(m_fb, m_ref)
    assert torch.allclose(ent_fb, ent_ref, atol=1e-5, rtol=1e-5)


def test_turn_credit_rejects_non_finite_and_supports_group_mean_mode() -> None:
    from stateset_agents.training.turn_credit import compute_turn_level_advantages

    with pytest.raises(ValueError, match="finite"):
        compute_turn_level_advantages(
            [{"turn_process_rewards": [1.0, float("nan")], "terminal_reward": 1.0}]
        )

    res = compute_turn_level_advantages(
        [
            {"turn_process_rewards": [1.0], "terminal_reward": 1.0},
            {"turn_process_rewards": [0.0], "terminal_reward": 0.0},
        ],
        advantage_mode="group_mean",
    )
    assert res[0].turn_advantages == pytest.approx((0.5,))
    assert res[1].turn_advantages == pytest.approx((-0.5,))
