"""Deterministic offline unit tests for the training spine:
base_trainer, distributed_trainer, and trl_grpo_entrypoints."""

from __future__ import annotations

import asyncio
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from stateset_agents.core.trajectory import ConversationTurn, MultiTurnTrajectory
from stateset_agents.training import base_trainer as bt_mod
from stateset_agents.training import distributed_trainer as dt_mod
from stateset_agents.training import trl_grpo_entrypoints as trl_ep
from stateset_agents.training.config import TrainingConfig
from stateset_agents.training.trl_grpo_config import TRLGRPOConfig


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab)
        self.config = SimpleNamespace(use_cache=True)
        self.grad_ckpt_enabled = False
        self.input_grads_enabled = False
        self.saved_paths: list[str] = []

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))

    def gradient_checkpointing_enable(self) -> None:
        self.grad_ckpt_enabled = True

    def enable_input_require_grads(self) -> None:
        self.input_grads_enabled = True

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.saved_paths.append(path)


class _TinyTokenizer:
    def __init__(self) -> None:
        self.eos_token = "<eos>"
        self.pad_token: str | None = None
        self.saved_paths: list[str] = []

    def save_pretrained(self, path: str) -> None:
        self.saved_paths.append(path)


# ---------------------------------------------------------------------------
# 1. stateset_agents.training.base_trainer
# ---------------------------------------------------------------------------


def test_base_trainer_model_manager_generator_and_utilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = bt_mod.BaseTrainerConfig.from_dict(
        {
            "model_name": "Qwen/Qwen3-8B",
            "learning_rate": 2e-5,
            "num_epochs": 2,
            "num_episodes": 4,
            "logging_steps": 1,
            "output_dir": str(tmp_path / "bt_out"),
            "use_lora": True,
            "beta": 0.05,
            "use_reference_model": True,
            "unknown_extra_field": "ignored",
        }
    )
    assert cfg.to_dict()["model_name"] == "Qwen/Qwen3-8B"

    # _enable_input_require_grads: explicit method + fallback forward hook
    m_method = _TinyCausalLM()
    bt_mod._enable_input_require_grads(m_method)
    assert m_method.input_grads_enabled is True
    bt_mod._enable_input_require_grads(m_method)  # idempotent

    class _HookOnlyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 4)

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

    m_hook = _HookOnlyModel()
    bt_mod._enable_input_require_grads(m_hook)
    emb_out = m_hook.emb(torch.tensor([1, 2]))
    assert emb_out.requires_grad is True

    # BaseModelManager: mocked transformers + PEFT + LoRA target modules + reference model
    fake_tok = _TinyTokenizer()
    fake_model = _TinyCausalLM()
    fake_ref = _TinyCausalLM()
    call_count = {"n": 0}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(_name: str, **_kw: Any) -> _TinyCausalLM:
            call_count["n"] += 1
            return fake_model if call_count["n"] == 1 else fake_ref

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(_name: str, **_kw: Any) -> _TinyTokenizer:
            return fake_tok

    monkeypatch.setattr(bt_mod, "_transformers_loaded", True)
    monkeypatch.setattr(bt_mod, "_AutoModelForCausalLM", _FakeAutoModel)
    monkeypatch.setattr(bt_mod, "_AutoTokenizer", _FakeAutoTok)
    monkeypatch.setattr(
        bt_mod,
        "_get_cosine_schedule_with_warmup",
        lambda opt, num_warmup_steps=0, num_training_steps=1: torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda _s: 1.0
        ),
    )

    def _fake_peft() -> tuple[Any, Any, Any, Any]:
        class _LC:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        class _TT:
            CAUSAL_LM = "CAUSAL_LM"

        def _get_peft(base: Any, _lc: Any) -> Any:
            base.print_trainable_parameters = lambda: None
            return base

        return _LC, _TT, _get_peft, lambda m: m

    monkeypatch.setattr(bt_mod, "_load_peft", _fake_peft)

    mgr = bt_mod.BaseModelManager(cfg)
    assert mgr._get_lora_target_modules() == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert bt_mod.BaseModelManager(
        bt_mod.BaseTrainerConfig(model_name="gpt2")
    )._get_lora_target_modules() == ["c_attn", "c_proj"]
    assert bt_mod.BaseModelManager(
        bt_mod.BaseTrainerConfig(model_name="gemma-4")
    )._get_lora_target_modules() == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert bt_mod.BaseModelManager(
        bt_mod.BaseTrainerConfig(model_name="custom")
    )._get_lora_target_modules() == ["q_proj", "v_proj"]
    assert (
        bt_mod.BaseModelManager(bt_mod.BaseTrainerConfig(fp16=True))._get_dtype()
        == torch.float16
    )
    assert (
        bt_mod.BaseModelManager(
            bt_mod.BaseTrainerConfig(fp16=False, bf16=False)
        )._get_dtype()
        == torch.float32
    )

    loaded_m, loaded_t = mgr.load_model_and_tokenizer()
    assert loaded_m is fake_model and loaded_t is fake_tok
    assert fake_tok.pad_token == "<eos>"
    assert fake_model.grad_ckpt_enabled is True
    assert mgr.ref_model is fake_ref
    assert all(not p.requires_grad for p in fake_ref.parameters())

    # BaseTrajectoryGenerator with mocked vLLM backend
    class _FakeVLLMGen:
        def __init__(self, _cfg: Any) -> None:
            self.ok = False

        async def initialize(self) -> bool:
            self.ok = True
            return True

    monkeypatch.setattr(bt_mod, "_load_vllm_backend", lambda: True)
    monkeypatch.setattr(bt_mod, "_VLLMConfig", lambda **kw: kw)
    monkeypatch.setattr(bt_mod, "_VLLMGenerator", _FakeVLLMGen)
    gen = bt_mod.BaseTrajectoryGenerator(bt_mod.BaseTrainerConfig(use_vllm=True))
    assert asyncio.run(gen.initialize_vllm()) is True
    assert asyncio.run(gen.initialize_vllm()) is True
    assert gen.using_vllm is True

    # Concrete BaseTrainer subclass exercising log_probs, KL, gradients, logging (step=0 & logging_steps=0), checkpoint
    class _ConcreteTrainer(bt_mod.BaseTrainer[bt_mod.BaseTrainerConfig]):
        async def train_step(self, batch: Any) -> dict[str, float]:
            del batch
            return {"policy_loss": 0.1}

        async def train(self) -> dict[str, Any]:
            return {"done": True}

    trainer = _ConcreteTrainer(cfg, fake_model, fake_tok, lambda _p, _r: 1.0)
    ids = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)
    attn = torch.ones_like(ids)
    rmask = bt_mod.create_response_mask(ids, [2, 1])
    tok_lp, seq_lp = trainer.compute_token_log_probs(ids, attn, rmask)
    assert tok_lp.shape == (2, 3) and seq_lp.shape == (2,)

    cur_logits = fake_model(ids).logits
    ref_logits = fake_ref(ids).logits
    kl_unmasked = trainer.compute_kl_divergence(cur_logits, ref_logits)
    kl_masked = trainer.compute_kl_divergence(cur_logits, ref_logits, mask=rmask)
    assert kl_unmasked.item() >= -1e-5 and kl_masked.item() >= -1e-5

    (-seq_lp.mean()).backward()
    grad_stats = trainer.get_gradient_stats()
    assert grad_stats["grad_norm"] > 0.0
    assert trainer.clip_gradients() >= 0.0
    metrics_snap = trainer.get_training_metrics()
    assert metrics_snap["learning_rate"] == pytest.approx(2e-5)

    # Step=0 bugfix & logging_steps=0 ZeroDivisionError guard
    trainer.global_step = 5
    trainer.log_metrics({"policy_loss": 0.25}, step=0)
    assert trainer.metrics_history["policy_loss"][-1] == 0.25
    trainer.config.logging_steps = 0
    trainer.log_metrics({"policy_loss": 0.20})

    ckpt_path = trainer.save_checkpoint()
    assert (Path(ckpt_path) / "training_state.pt").is_file()

    # Advantage utilities
    assert bt_mod.normalize_advantages(torch.tensor([5.0])).item() == 0.0
    assert torch.allclose(
        bt_mod.normalize_advantages(torch.tensor([2.0, 2.0])), torch.zeros(2)
    )
    assert bt_mod.compute_group_advantages([]) == []
    assert bt_mod.compute_group_advantages([1.0, 3.0], "mean") == [-1.0, 1.0]
    assert bt_mod.compute_group_advantages([1.0, 2.0, 9.0], "median") == [
        -1.0,
        0.0,
        7.0,
    ]
    with pytest.raises(ValueError, match="Unknown baseline"):
        bt_mod.compute_group_advantages([1.0, 2.0], "invalid")


# ---------------------------------------------------------------------------
# 2. stateset_agents.training.distributed_trainer
# ---------------------------------------------------------------------------


def test_distributed_trainer_lifecycle_mocked_ddp_and_utilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CPU-safe get_optimal_distributed_config + estimate_memory_usage
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    opt_cpu = dt_mod.get_optimal_distributed_config()
    assert opt_cpu.world_size == 0 and opt_cpu.gradient_accumulation_steps == 4
    assert (
        dt_mod.get_optimal_distributed_config(2, 12.0).gradient_accumulation_steps == 2
    )
    assert dt_mod.get_optimal_distributed_config(4, 80.0).mixed_precision is False
    assert dt_mod.estimate_memory_usage(1_000_000, 4, 128, mixed_precision=True) > 0.0
    assert dt_mod.estimate_memory_usage(1_000_000, 4, 128, mixed_precision=False) > 0.0

    # Mocked dist + DDP + W&B lifecycle
    dist_calls: list[str] = []
    monkeypatch.setattr(
        dt_mod.dist, "init_process_group", lambda **kw: dist_calls.append(kw["backend"])
    )
    monkeypatch.setattr(dt_mod.dist, "barrier", lambda: dist_calls.append("barrier"))
    monkeypatch.setattr(
        dt_mod.dist,
        "destroy_process_group",
        lambda: dist_calls.append("destroy"),
    )

    def _fake_all_gather(out: list[Any], item: Any) -> None:
        for i in range(len(out)):
            out[i] = item

    monkeypatch.setattr(dt_mod.dist, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(dt_mod, "DDP", lambda m, **_kw: m)
    monkeypatch.setattr(dt_mod, "WANDB_AVAILABLE", False)

    model = _TinyCausalLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    class _StubAgent:
        def __init__(self) -> None:
            self.model = model

        def get_model(self) -> nn.Module:
            return model

        def get_optimizer(self) -> torch.optim.Optimizer:
            return optimizer

        async def generate_response(self, history: Any, context: Any) -> str:
            del history, context
            return "ok"

        def reset(self) -> None:
            return None

    class _StubEnv:
        async def run_episode(
            self, agent_fn: Any, scenario: dict[str, Any]
        ) -> MultiTurnTrajectory:
            await agent_fn([], scenario)
            return MultiTurnTrajectory(
                turns=[
                    ConversationTurn(role="user", content="hi"),
                    ConversationTurn(role="assistant", content="ok"),
                ],
                total_reward=0.0,
            )

    class _StubReward:
        async def compute_reward(self, turns: Any, ctx: Any) -> float:
            del turns, ctx
            return 0.75

    class _StubMon:
        def __init__(self) -> None:
            self.logged: list[tuple[str, Any]] = []

        async def log_metric(self, k: str, v: Any) -> None:
            self.logged.append((k, v))

    tcfg = TrainingConfig(
        num_epochs=1,
        save_steps=1,
        output_dir=str(tmp_path / "dist_out"),
    )
    dcfg = dt_mod.DistributedConfig(
        backend="gloo",
        world_size=2,
        activation_checkpointing=True,
        mixed_precision=False,
    )
    assert dcfg.to_dict()["backend"] == "gloo"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = dt_mod.DistributedGRPOTrainer(
            agent=_StubAgent(),  # type: ignore[arg-type]
            environment=_StubEnv(),  # type: ignore[arg-type]
            reward_function=_StubReward(),  # type: ignore[arg-type]
            training_config=tcfg,
            distributed_config=dcfg,
            monitoring_service=_StubMon(),  # type: ignore[arg-type]
        )
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    with pytest.raises(RuntimeError, match="not initialized"):
        trainer.setup_model()

    trainer.setup_distributed(rank=0, world_size=2)
    trainer.setup_model()
    assert model.grad_ckpt_enabled is True
    assert len(trainer._distribute_data([{"i": 0}, {"i": 1}, {"i": 2}])) == 2

    # Base _generate_training_data fails closed; stub it to test full train() epoch + checkpoint + cleanup
    with pytest.raises(NotImplementedError):
        asyncio.run(trainer._generate_training_data())

    async def _fake_gen_data() -> list[dict[str, Any]]:
        return [{"prompt": "hello"}, {"prompt": "world"}]

    monkeypatch.setattr(trainer, "_generate_training_data", _fake_gen_data)
    monkeypatch.setattr(
        dt_mod,
        "compute_grpo_loss",
        lambda **_kw: {"total_loss": (model.lm_head.weight.sum() * 0.0 + 0.5)},
    )
    asyncio.run(trainer.train())
    assert (Path(tcfg.output_dir) / "checkpoints" / "checkpoint_epoch_0.pt").is_file()
    trainer.cleanup()
    assert "gloo" in dist_calls and "barrier" in dist_calls and "destroy" in dist_calls

    with pytest.raises(RuntimeError, match="CUDA not available"):
        dt_mod.launch_distributed_training(
            _StubAgent(),  # type: ignore[arg-type]
            _StubEnv(),  # type: ignore[arg-type]
            _StubReward(),  # type: ignore[arg-type]
            tcfg,
            dcfg,
        )


# ---------------------------------------------------------------------------
# 3. stateset_agents.training.trl_grpo_entrypoints
# ---------------------------------------------------------------------------


def test_trl_grpo_entrypoints_and_wandb_finally_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stateset_agents.training import trl_grpo_trainer as trl_mod

    assert trl_ep._should_report_to_wandb("none") is False
    assert trl_ep._should_report_to_wandb(None) is False
    assert trl_ep._should_report_to_wandb("tensorboard,wandb") is True
    assert trl_ep.reward_history_from_log(
        SimpleNamespace(log_history=[{"reward": 0.5, "reward_std": 0.1}, {"loss": 0.2}])
    ) == {"average_reward": [0.5], "reward_std": [0.1]}

    # _build_sync_reward_function works both outside & inside a running event loop
    class _FakeRewardWrap:
        async def compute_rewards(
            self, completions: list[str], prompts: list[str], **_kw: Any
        ) -> list[float]:
            del prompts
            return [float(len(c)) for c in completions]

    sync_fn = trl_ep._build_sync_reward_function(_FakeRewardWrap())
    assert sync_fn(["ab", "cde"], ["p1", "p2"]) == [2.0, 3.0]

    async def _inside_loop() -> list[float]:
        return sync_fn(["xy"], ["p"])

    assert asyncio.run(_inside_loop()) == [2.0]

    # Full train_with_trl_grpo + W&B finally cleanup on exception
    wb_events: list[str] = []
    fake_wb = SimpleNamespace(
        init=lambda **_kw: wb_events.append("init"),
        finish=lambda: wb_events.append("finish"),
    )
    fake_model = _TinyCausalLM()
    fake_tok = _TinyTokenizer()
    should_crash = {"flag": False}

    class _FakeModelManager:
        def __init__(self, _cfg: Any) -> None:
            self.ref_model = None

        def load_model_and_tokenizer(self) -> tuple[Any, Any]:
            return fake_model, fake_tok

    class _FakeDSBuilder:
        def __init__(self, _tok: Any, _cfg: Any) -> None:
            pass

        def build_from_conversations(self, data: list[dict[str, Any]]) -> list[Any]:
            return list(data)

        def build_from_trajectories(self, trajs: list[Any]) -> list[Any]:
            return list(trajs)

    class _FakeWrapper:
        def __init__(self, **kw: Any) -> None:
            self.model = kw["model"]
            self.trainer = SimpleNamespace(
                model=self.model,
                state=SimpleNamespace(
                    log_history=[{"reward": 0.85, "reward_std": 0.05}]
                ),
            )

        def train(self) -> None:
            if should_crash["flag"]:
                raise RuntimeError("boom during train")

        def save_model(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(trl_mod, "ModelManager", _FakeModelManager)
    monkeypatch.setattr(trl_mod, "TRLGRPODatasetBuilder", _FakeDSBuilder)
    monkeypatch.setattr(trl_mod, "TRLGRPOTrainerWrapper", _FakeWrapper)
    monkeypatch.setattr(trl_mod, "_require_wandb", lambda: True)
    monkeypatch.setattr(trl_mod, "wandb", fake_wb)

    agent = SimpleNamespace(
        model=None,
        tokenizer=None,
        generation_config=None,
        _build_generation_config=lambda: {"max_new_tokens": 16},
    )
    cfg = TRLGRPOConfig(
        model_name="gpt2",
        output_dir=str(tmp_path / "trl_out"),
        report_to="wandb",
        wandb_project="test-proj",
        num_episodes=1,
    )
    out_agent = asyncio.run(
        trl_ep.train_with_trl_grpo(
            config=cfg,
            agent=agent,  # type: ignore[arg-type]
            environment=object(),  # type: ignore[arg-type]
            reward_model=object(),  # type: ignore[arg-type]
            train_data=[{"prompt": "hi"}],
            eval_data=[{"prompt": "eval"}],
        )
    )
    assert out_agent.model is fake_model
    assert out_agent._training_metrics["average_reward"] == [0.85]  # type: ignore[attr-defined]
    assert wb_events == ["init", "finish"]

    # Crash during train() STILL calls wb.finish() via try/finally!
    wb_events.clear()
    should_crash["flag"] = True
    with pytest.raises(RuntimeError, match="boom during train"):
        asyncio.run(
            trl_ep.train_with_trl_grpo(
                config=cfg,
                agent=agent,  # type: ignore[arg-type]
                environment=object(),  # type: ignore[arg-type]
                reward_model=object(),  # type: ignore[arg-type]
                train_data=[{"prompt": "hi"}],
            )
        )
    assert wb_events == ["init", "finish"]

    # Iterative GRPO entrypoint (with TrajectoryGenerator mocked)
    should_crash["flag"] = False
    wb_events.clear()

    class _FakeTrajGen:
        def __init__(self, _cfg: Any, _agent: Any, _env: Any) -> None:
            self.vllm_engine = object()

        async def generate_batch(self, n: int) -> list[dict[str, Any]]:
            return [{"prompt": f"p{i}"} for i in range(n)]

    monkeypatch.setattr(trl_mod, "TrajectoryGenerator", _FakeTrajGen)
    iter_cfg = TRLGRPOConfig(
        model_name="gpt2",
        output_dir=str(tmp_path / "trl_iter"),
        report_to="wandb",
        wandb_project="test-proj",
        num_outer_iterations=1,
        generations_per_iteration=2,
    )
    out_iter = asyncio.run(
        trl_ep.train_iterative_grpo(
            config=iter_cfg,
            agent=agent,  # type: ignore[arg-type]
            environment=object(),  # type: ignore[arg-type]
            reward_model=object(),  # type: ignore[arg-type]
        )
    )
    assert out_iter.model is fake_model
    assert (tmp_path / "trl_iter" / "iter_0").is_dir()
    assert wb_events == ["init", "finish"]
