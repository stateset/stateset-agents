"""Unified Frontier RL Configuration & Text-Attention LoRA Adapter Helpers.

Covers the frontier models available to the RL runner:
1. ``muse-spark-open`` — ``meta-models/Muse-Spark-Open-816B-A42B`` (BF16 FSDP+EP)
2. ``nemotron-3.5-super-vl`` — ``nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16``
   (BF16 FSDP, language attention-only LoRA avoiding fused Mamba kernels & C-RADIO vision)
3. ``beam-1.0`` — ``reflection/Beam-1.0-501B-A23B`` (BF16 Apache-2.0 FSDP, gated GQA)
4. ``glm5.3`` — ``zai-org/GLM-5.3`` (FP8->BF16 load-time FSDP, sparse attention LoRA)
5. ``inkling-2-small`` — ``thinkingmachines/Inkling-2-Small`` (Tinker remote-autograd RL
   via :class:`~stateset_agents.remote.tinker_rl.TinkerRLRunner`; public HF weights are
   ModelOpt NVFP4 packed and blocked from naive local HF backprop)
6. ``ergo-bf16`` — ``Amazon-FMR/Ergo-bf16`` (BF16 language attention)
7. ``qwen4-35b-a3b`` — ``Qwen/Qwen4-35B-A3B`` (BF16, hybrid language attention)

Zero eager ``torch`` or ``peft`` imports.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    ClientMatterTask,
    default_client_matter_tasks,
)
from stateset_agents.core.frontier_models import get_frontier_model
from stateset_agents.core.mcp_rl_env import parse_tool_calls
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.core.transformers_compat import load_text_tokenizer
from stateset_agents.remote.river_batches import MAX_LORA_RANK as RIVER_MAX_LORA_RANK
from stateset_agents.rewards.rubric_reward import (
    DeterministicRubricJudge,
    RubricJudge,
    RubricRewardConfig,
)
from stateset_agents.training.muse_spark import (
    MUSE_SPARK_LORA_TARGETS,
    MUSE_SPARK_MODEL,
    MUSE_SPARK_REVISION,
)
from stateset_agents.training.nemotron_vl import (
    NEMOTRON_VL_LORA_TARGETS,
    NEMOTRON_VL_MODELS,
    NEMOTRON_VL_REVISIONS,
)

VALID_FRONTIER_RL_OBJECTIVES: tuple[str, ...] = (
    "dr_cispo",
    "cispo",
    "dr_grpo",
    "gspo",
    "dapo",
    "grpo",
)
VALID_FRONTIER_RL_BACKENDS: tuple[str, ...] = (
    "distributed_fsdp_vllm",
    "tinker",
    "river",
    "runpod",
)
VALID_TURN_CREDIT_MODES: tuple[str, ...] = (
    "none",
    "prm_discounted",
    "gigpo",
    "hybrid",
)


@dataclass(frozen=True)
class FrontierRLModelSpec:
    """Verified checkpoint identity, LoRA target regex, and backend routing for RL."""

    key: str
    display_name: str
    model_id: str
    revision: str
    architecture: str
    lora_target_regex: str
    default_backend: str
    sft_entrypoint: str
    checkpoint_format: str = "bfloat16"
    dequantize_fp8_to_bf16: bool = False
    trust_remote_code: bool = False
    local_hf_training_blocker: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "local_hf_training_available": self.local_hf_training_blocker is None,
            "full_size_rl_verified": False,
        }


def _build_frontier_rl_registry() -> dict[str, FrontierRLModelSpec]:
    beam = get_frontier_model("beam-1.0")
    glm = get_frontier_model("glm5.3")
    ergo_bf16 = get_frontier_model("ergo-bf16")
    qwen4 = get_frontier_model("qwen4-35b-a3b")
    entries = (
        FrontierRLModelSpec(
            key="muse-spark-open",
            display_name="Muse Spark Open",
            model_id=MUSE_SPARK_MODEL,
            revision=MUSE_SPARK_REVISION,
            architecture="MuseSparkForConditionalGeneration",
            lora_target_regex=MUSE_SPARK_LORA_TARGETS,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint="stateset-agents muse-spark-open",
            checkpoint_format="bfloat16",
            trust_remote_code=False,
            notes=(
                "Gated 816B/42B-active MoE. Trains language attention LoRA only "
                "(vision, audio, and routed experts stay frozen); requires multi-node BF16 FSDP."
            ),
        ),
        FrontierRLModelSpec(
            key="nemotron-3.5-super-vl",
            display_name="Nemotron 3.5 Super VL",
            model_id=NEMOTRON_VL_MODELS["super-vl"],
            revision=NEMOTRON_VL_REVISIONS["super-vl"],
            architecture="NemotronH_Omni_Reasoning_V3",
            lora_target_regex=NEMOTRON_VL_LORA_TARGETS,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint="stateset-agents nemotron-vl --model super-vl",
            checkpoint_format="bfloat16",
            trust_remote_code=True,
            notes=(
                "120B/12B-active hybrid Mamba-2 + Attention + MoE + C-RADIO VL model. "
                "Attention-only LoRA skips fused Mamba kernels and freezes the vision tower."
            ),
        ),
        FrontierRLModelSpec(
            key="beam-1.0",
            display_name="Beam 1.0",
            model_id=beam.model_id,
            revision=beam.revision,
            architecture=beam.architecture,
            lora_target_regex=beam.lora_regex,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint="stateset-agents frontier-sft --model beam-1.0",
            checkpoint_format=beam.checkpoint_format,
            trust_remote_code=beam.trust_remote_code,
            notes=(
                "501B/23B-active Apache-2.0 MoE (52 layers, gated GQA + SWA). "
                "Targets self_attn.{q_proj,k_proj,v_proj,o_proj,gate_proj} while leaving MLP/experts frozen."
            ),
        ),
        FrontierRLModelSpec(
            key="glm5.3",
            display_name="GLM-5.3",
            model_id=glm.model_id,
            revision=glm.revision,
            architecture=glm.architecture,
            lora_target_regex=glm.lora_regex,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint="stateset-agents frontier-sft --model glm5.3",
            checkpoint_format=glm.checkpoint_format,
            dequantize_fp8_to_bf16=True,
            trust_remote_code=glm.trust_remote_code,
            notes=(
                "755GB FP8 GlmMoeDsaForCausalLM checkpoint. Requires load-time FP8->BF16 "
                "dequantization under FSDP and targets sparse attention LoRA projections."
            ),
        ),
        FrontierRLModelSpec(
            key="inkling-2-small",
            display_name="Inkling 2 Small",
            model_id="thinkingmachines/Inkling-2-Small",
            revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
            architecture="Inkling2ForConditionalGeneration",
            lora_target_regex=r"model\.llm\.layers\.\d+\.attn\.(?:wq_du|wk_dv|wv_dv|wo_ud|wr_du|gate_attn)",
            default_backend="tinker",
            sft_entrypoint="stateset-agents train-remote --provider tinker --base-model thinkingmachines/Inkling-2-Small",
            checkpoint_format="modelopt-nvfp4",
            trust_remote_code=False,
            local_hf_training_blocker=(
                "Public HF weights use ModelOpt NVFP4 packed experts (quant_algo=NVFP4) "
                "which are inference-only without a dedicated NVFP4 backward kernel. "
                "Fine-tune Inkling 2 Small via Tinker (backend='tinker' / TinkerRLRunner)."
            ),
            notes=(
                "594B/17B-active Apache-2.0 multimodal MoE. Fine-tuned natively on Tinker "
                "(supports rank-64 LoRA + CISPO + Dr. GRPO, including prior to weight release)."
            ),
        ),
        FrontierRLModelSpec(
            key="ergo-bf16",
            display_name="Amazon Ergo",
            model_id=ergo_bf16.model_id,
            revision=ergo_bf16.revision,
            architecture=ergo_bf16.architecture,
            lora_target_regex=ergo_bf16.lora_regex,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint="stateset-agents frontier-sft --model ergo-bf16",
            checkpoint_format=ergo_bf16.checkpoint_format,
            trust_remote_code=ergo_bf16.trust_remote_code,
            notes=(
                "1.1T/55B-active MoE (64 layers: 1 dense + 63 MoE with 256 routed + 1 shared expert, "
                "48 SWA-512 + 16 global GQA layers, 1M context, 128K output). Targets "
                "layers.*.attention.{wqkv,wo} while leaving dense/MoE feed_forward blocks frozen; "
                "pair BF16 FSDP learner with vLLM/SGLang MXFP4 rollout workers (Amazon-FMR/Ergo)."
            ),
        ),
        FrontierRLModelSpec(
            key=qwen4.key,
            display_name="Qwen4-35B-A3B",
            model_id=qwen4.model_id,
            revision=qwen4.revision,
            architecture=qwen4.architecture,
            lora_target_regex=qwen4.lora_regex,
            default_backend="distributed_fsdp_vllm",
            sft_entrypoint=f"stateset-agents frontier-sft --model {qwen4.key}",
            checkpoint_format=qwen4.checkpoint_format,
            notes="Text LoRA on Gated DeltaNet and sparse attention. Requires the [qwen4] extra.",
        ),
    )
    return {e.key: e for e in entries}


FRONTIER_RL_MODELS: dict[str, FrontierRLModelSpec] = _build_frontier_rl_registry()


def resolve_frontier_rl_model(name: str) -> FrontierRLModelSpec:
    """Resolve a frontier RL model by key, display name, or official HF model ID."""
    needle = name.strip().casefold()
    if needle in {"amazon-fmr/ergo", "amazon-fmr/ergo-mxfp8", "ergo-mxfp8"}:
        raise ValueError(
            f"{name!r} uses quantized MXFP4/MXFP8 packed experts that cannot be "
            "backpropagated directly in local HF FSDP; use 'ergo-bf16' "
            "('Amazon-FMR/Ergo-bf16') for RL training and pair with Amazon-FMR/Ergo "
            "on vLLM/SGLang rollout workers."
        )
    if needle == "ergo":
        return FRONTIER_RL_MODELS["ergo-bf16"]
    for spec in FRONTIER_RL_MODELS.values():
        if needle in {
            spec.key.casefold(),
            spec.display_name.casefold(),
            spec.model_id.casefold(),
        }:
            return spec
    raise ValueError(
        f"Unknown frontier RL model {name!r}; expected one of: "
        f"{', '.join(sorted(FRONTIER_RL_MODELS))}"
    )


@dataclass(frozen=True)
class FrontierRLConfig:
    """Validated rank-64 Dr. GRPO + CISPO RL configuration for a frontier model."""

    model: str
    backend: str | None = None
    objective: str = "dr_cispo"
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    learning_rate: float = 1e-4
    rollout_group_size: int = 8
    max_completion_length: int = 4096
    clip_low: float = 0.2
    clip_high: float = 0.2
    async_is_clip_max: float = 6.0
    kl_coef: float = 0.0
    sandbox_domain: str = "client_matter"
    max_steps: int = 12
    seed: int = 42

    def __post_init__(self) -> None:
        spec = resolve_frontier_rl_model(self.model)
        resolved_backend = (self.backend or spec.default_backend).strip().lower()
        if resolved_backend not in VALID_FRONTIER_RL_BACKENDS:
            raise ValueError(
                f"Unsupported backend {resolved_backend!r}; expected one of "
                f"{VALID_FRONTIER_RL_BACKENDS}"
            )
        if self.objective not in VALID_FRONTIER_RL_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective {self.objective!r}; expected one of "
                f"{VALID_FRONTIER_RL_OBJECTIVES}"
            )
        if self.lora_rank < 1 or self.lora_rank > 256:
            raise ValueError("lora_rank must be in 1..256")
        if resolved_backend == "river" and self.lora_rank > RIVER_MAX_LORA_RANK:
            raise ValueError(
                f"River caps LoRA rank at {RIVER_MAX_LORA_RANK} (got lora_rank={self.lora_rank}). "
                "Use backend='distributed_fsdp_vllm' or backend='tinker' for rank-64 LoRA, "
                f"or set lora_rank<={RIVER_MAX_LORA_RANK} for River."
            )
        if (
            resolved_backend in {"distributed_fsdp_vllm", "runpod"}
            and spec.local_hf_training_blocker is not None
        ):
            raise ValueError(
                f"{spec.display_name} ({spec.model_id}) cannot run on {resolved_backend!r}: "
                f"{spec.local_hf_training_blocker}"
            )
        if self.rollout_group_size < 2:
            raise ValueError("rollout_group_size must be >= 2")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0")
        if self.max_completion_length < 1:
            raise ValueError("max_completion_length must be >= 1")

    @property
    def spec(self) -> FrontierRLModelSpec:
        return resolve_frontier_rl_model(self.model)

    @property
    def resolved_backend(self) -> str:
        return (self.backend or self.spec.default_backend).strip().lower()


def describe_frontier_rl(config: FrontierRLConfig) -> dict[str, Any]:
    """Return a zero-Torch preview of the exact RL fine-tuning path for a model."""
    spec = config.spec
    return {
        "model": spec.to_dict(),
        "resolved_backend": config.resolved_backend,
        "objective": config.objective,
        "advantage_normalization": (
            "group_mean"
            if config.objective in {"dr_cispo", "dr_grpo"}
            else "group_norm"
        ),
        "loss_normalization": (
            "seq_sum_const"
            if config.objective in {"dr_cispo", "dr_grpo"}
            else "token_mean"
        ),
        "lora": {
            "rank": config.lora_rank,
            "alpha": config.lora_alpha,
            "dropout": config.lora_dropout,
            "target_regex": spec.lora_target_regex,
        },
        "hyperparameters": {
            "learning_rate": config.learning_rate,
            "rollout_group_size": config.rollout_group_size,
            "max_completion_length": config.max_completion_length,
            "clip_low": config.clip_low,
            "clip_high": config.clip_high,
            "async_is_clip_max": config.async_is_clip_max,
            "kl_coef": config.kl_coef,
        },
        "sandbox": {
            "domain": config.sandbox_domain,
            "max_steps": config.max_steps,
            "rollout_backend": "stateset_sandboxes",
        },
        "sft_entrypoint": spec.sft_entrypoint,
    }


def match_frontier_lora_module_names(
    module_names: list[str],
    spec: FrontierRLModelSpec,
    *,
    target_regex_override: str | None = None,
) -> list[str]:
    """Return sorted module paths matching ``spec.lora_target_regex`` (or override)."""
    pattern = re.compile(target_regex_override or spec.lora_target_regex)
    return sorted(name for name in module_names if pattern.fullmatch(name))


def apply_frontier_text_lora(
    model: Any,
    spec: FrontierRLModelSpec,
    *,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.0,
    target_regex_override: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Attach attention-only PEFT LoRA adapters matching ``spec.lora_target_regex``.

    Freezes vision/audio encoders, Mamba mixers, MTP heads, and MoE experts,
    verifying at least one language-attention module is adapted before returning.
    """
    if spec.local_hf_training_blocker is not None and target_regex_override is None:
        raise RuntimeError(
            f"{spec.display_name} local PEFT adaptation is blocked: "
            f"{spec.local_hf_training_blocker}"
        )
    target_regex = target_regex_override or spec.lora_target_regex
    all_names = [name for name, _ in model.named_modules() if name]
    matched = match_frontier_lora_module_names(
        all_names, spec, target_regex_override=target_regex
    )
    if not matched:
        raise ValueError(
            f"No modules in {type(model).__name__} matched {spec.key} LoRA regex "
            f"{target_regex!r}."
        )
    from peft import LoraConfig, TaskType, get_peft_model

    task_type = (
        TaskType.CAUSAL_LM if hasattr(model, "prepare_inputs_for_generation") else None
    )
    lora_cfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=target_regex,
        bias="none",
        task_type=task_type,
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable_params = sum(
        int(p.numel()) for p in peft_model.parameters() if p.requires_grad
    )
    total_params = sum(int(p.numel()) for p in peft_model.parameters())
    return peft_model, {
        "model_key": spec.key,
        "lora_rank": int(lora_rank),
        "lora_alpha": int(lora_alpha),
        "target_regex": target_regex,
        "matched_module_count": len(matched),
        "matched_modules_sample": matched[:8],
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


@dataclass(frozen=True)
class FrontierRolloutSample:
    """Single closed-universe sandbox episode sampled for policy optimization."""

    input_ids: list[int]
    response_mask: list[int]
    old_logprobs: list[float]
    deliverable_text: str = ""
    reward: float | None = None
    criteria_pass_rate: float = 0.0
    issue_group_pass_rate: float = 0.0
    all_criteria_passed: bool = False
    steps_taken: int = 0
    policy_version: int | None = None
    turn_token_spans: list[tuple[int, int]] = field(default_factory=list)
    turn_process_rewards: list[float] = field(default_factory=list)
    turn_state_hashes: list[int] = field(default_factory=list)
    teacher_logprobs: list[float] | None = None
    hindsight_input_ids: list[int] | None = None
    hindsight_response_mask: list[int] | None = None
    constraint_costs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.input_ids) < 2:
            raise ValueError("input_ids must contain at least 2 tokens")
        if len(self.response_mask) != len(self.input_ids):
            raise ValueError("response_mask must have the same length as input_ids")
        if len(self.old_logprobs) != len(self.input_ids) - 1:
            raise ValueError("old_logprobs must have length len(input_ids) - 1")
        if (
            self.teacher_logprobs is not None
            and len(self.teacher_logprobs) != len(self.input_ids) - 1
        ):
            raise ValueError("teacher_logprobs must have length len(input_ids) - 1")
        if (self.hindsight_input_ids is None) != (self.hindsight_response_mask is None):
            raise ValueError(
                "hindsight_input_ids and hindsight_response_mask must both be set or both be None"
            )
        if (
            self.hindsight_input_ids is not None
            and self.hindsight_response_mask is not None
        ):
            if len(self.hindsight_input_ids) < 2:
                raise ValueError("hindsight_input_ids must contain at least 2 tokens")
            if len(self.hindsight_response_mask) != len(self.hindsight_input_ids):
                raise ValueError(
                    "hindsight_response_mask must have the same length as hindsight_input_ids"
                )
            stu_active = sum(1 for m in self.response_mask[1:] if m > 0)
            hind_active = sum(1 for m in self.hindsight_response_mask[1:] if m > 0)
            if stu_active != hind_active:
                raise ValueError(
                    f"hindsight_response_mask active tokens ({hind_active}) must match "
                    f"response_mask active tokens ({stu_active})"
                )


@dataclass
class FrontierRLRoundSummary:
    """Per-round RL optimization and sandbox telemetry for :class:`FrontierRLRunner`."""

    round_index: int
    episodes: int
    retained_groups: int
    skipped_constant_groups: int
    mean_reward: float
    criteria_pass_rate: float
    issue_group_pass_rate: float
    all_pass_rate: float
    loss: float
    pg_loss: float
    clip_fraction: float
    mean_ratio: float
    trained_tokens: int
    optimizer_steps: int
    kernel_backend: str
    max_ratio: float = 1.0
    approx_kl: float = 0.0
    checkpoint_path: str | None = None
    vllm_synced_adapter: str | None = None
    dropped_stale_samples: int = 0
    ess_ratio: float = 1.0
    kl_k3: float = 0.0
    health_action: str = "CONTINUE"
    health_reasons: list[str] = field(default_factory=list)
    skipped_unhealthy_steps: int = 0
    turn_credit_mode: str = "none"
    anchor_group_count: int = 0
    shared_step_fraction: float = 0.0
    curriculum_frontier_fraction: float | None = None
    curriculum_synthesized_variants: int = 0
    opd_reverse_kl: float = 0.0
    opd_mean_logprob_gap: float = 0.0
    opd_active_tokens: int = 0
    sdpo_reverse_kl: float = 0.0
    sdpo_active_tokens: int = 0
    rescued_groups_dynamic: int = 0
    rescued_groups_replay: int = 0
    replay_buffer_size: int = 0
    mean_overlong_penalty: float = 0.0
    mean_policy_entropy: float = 0.0
    entropy_health: str = "HEALTHY"
    constraint_feasible_fraction: float = 1.0
    max_dual_lambda: float = 0.0
    dual_lambdas: dict[str, float] = field(default_factory=dict)
    cvar_tail_reward: float = 0.0
    adaptive_kl_coef: float = 0.0
    promotion_verdict: str = "HOLD"
    domain_mix_weights: dict[str, float] = field(default_factory=dict)
    preference_accuracy: float = 0.0
    preference_margin: float = 0.0
    prm_prune_savings: float = 0.0
    rollout_mismatch_verdict: str = "ALIGNED"
    rollout_mismatch_p95_gap: float = 0.0
    async_staleness_verdict: str = "FRESH"
    async_staleness_mean_weight: float = 1.0
    async_staleness_dropped: int = 0
    reasoning_budget_verdict: str = "BUDGET_OPTIMAL"
    reasoning_budget_utilization: float = 0.0
    reasoning_recommended_budget: float = 0.0
    kv_cache_verdict: str = "KV_HEALTHY"
    kv_cache_utilization: float = 0.0
    kv_prefix_sharing_ratio: float = 0.0
    context_compaction_verdict: str = "CONTEXT_FITS"
    context_compression_ratio: float = 0.0
    lora_plasticity_verdict: str = "PLASTICITY_HEALTHY"
    lora_forgetting_risk: float = 0.0
    reward_hacking_verdict: str = "REWARD_CLEAN"
    reward_hacking_length_corr: float = 0.0
    tool_sla_verdict: str = "SLA_HEALTHY"
    diversity_verdict: str = "DIVERSITY_HEALTHY"
    diversity_effective_ratio: float = 1.0
    curriculum_frontier_verdict: str = "FRONTIER_OPTIMAL"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrontierRLResult:
    """Final artifacts and telemetry produced by :class:`FrontierRLRunner`."""

    model_key: str
    model_id: str
    backend: str
    objective: str
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    rollout_group_size: int
    trainable_params: int
    total_params: int
    matched_module_count: int
    checkpoint_dir: str
    metrics_path: str
    rounds: list[FrontierRLRoundSummary] = field(default_factory=list)
    tinker_result: dict[str, Any] | None = None
    resumed_from: str | None = None
    vllm_sync_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "backend": self.backend,
            "objective": self.objective,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "learning_rate": self.learning_rate,
            "rollout_group_size": self.rollout_group_size,
            "trainable_params": self.trainable_params,
            "total_params": self.total_params,
            "matched_module_count": self.matched_module_count,
            "checkpoint_dir": self.checkpoint_dir,
            "metrics_path": self.metrics_path,
            "rounds": [r.to_dict() for r in self.rounds],
            "tinker_result": self.tinker_result,
            "resumed_from": self.resumed_from,
            "vllm_sync_history": list(self.vllm_sync_history),
        }


FrontierRolloutFn = Callable[
    [Any, Any, ClientMatterSandbox, int, int], FrontierRolloutSample
]


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine safely even inside Jupyter/Colab running loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _compute_frontier_advantages(
    rewards: Sequence[float], objective: str
) -> list[float]:
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean_r = sum(vals) / len(vals)
    centered = [r - mean_r for r in vals]
    if objective in {"dr_cispo", "dr_grpo"}:
        return centered
    var = sum(c * c for c in centered) / len(centered)
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0 for _ in centered]
    return [c / std for c in centered]


def _compute_group_turn_credit(
    samples: Sequence[FrontierRolloutSample],
    group_rewards: Sequence[float],
    *,
    objective: str,
    turn_credit_mode: str = "none",
    step_credit_weight: float = 0.5,
    credit_gamma: float = 0.98,
) -> tuple[list[float], list[list[float]] | None, int, float, bool]:
    """Compute scalar advantages plus optional 2D ``[B, T-1]`` token-level turn credit.

    Returns ``(scalar_advs, token_adv_2d, anchor_group_count, shared_step_fraction, has_signal)``.
    Prompt, tool-observation, and padding positions always remain exact ``0.0``.
    """
    mode = str(turn_credit_mode or "none").strip().lower()
    if mode not in VALID_TURN_CREDIT_MODES:
        raise ValueError(
            f"Unsupported turn_credit_mode {turn_credit_mode!r}; expected one of "
            f"{VALID_TURN_CREDIT_MODES}"
        )

    scalar_advs = _compute_frontier_advantages(group_rewards, objective)
    if mode == "none" or not samples:
        has_sig = max((abs(a) for a in scalar_advs), default=0.0) >= 1e-8
        return scalar_advs, None, 0, 0.0, has_sig

    from stateset_agents.core import rust_accelerator
    from stateset_agents.training.turn_credit import (
        compute_gigpo_turn_advantages,
        compute_turn_level_advantages,
        hash_anchor_state,
    )

    seq_len = max(len(s.input_ids) - 1 for s in samples)
    normalize_std = objective not in {"dr_cispo", "dr_grpo"}
    anchor_group_count = 0
    shared_step_fraction = 0.0
    turn_adv_rows: list[list[float]] = []

    if mode == "prm_discounted":
        episodes_payload = [
            {
                "turn_process_rewards": (
                    list(s.turn_process_rewards)
                    if s.turn_process_rewards
                    else [float(r)]
                ),
                "terminal_reward": float(r),
            }
            for s, r in zip(samples, group_rewards, strict=True)
        ]
        tc_results = compute_turn_level_advantages(
            episodes_payload,
            gamma=float(credit_gamma),
            prm_weight=max(0.0, min(1.0, float(step_credit_weight))),
        )
        turn_adv_rows = [list(res.turn_advantages) for res in tc_results]
    else:
        episodes_payload = []
        for s, r in zip(samples, group_rewards, strict=True):
            prms = (
                list(s.turn_process_rewards) if s.turn_process_rewards else [float(r)]
            )
            if mode == "hybrid" and s.turn_process_rewards:
                prms = list(prms)
                prms[-1] = float(prms[-1]) + float(r)
            anchors = (
                [hash_anchor_state(h) for h in s.turn_state_hashes[: len(prms)]]
                if s.turn_state_hashes and len(s.turn_state_hashes) >= len(prms)
                else [hash_anchor_state(f"turn:{t}") for t in range(len(prms))]
            )
            episodes_payload.append(
                {
                    "terminal_reward": float(r),
                    "turn_process_rewards": prms,
                    "turn_state_hashes": anchors,
                }
            )
        gigpo_res = compute_gigpo_turn_advantages(
            episodes_payload,
            episode_weight=1.0,
            step_weight=float(step_credit_weight),
            gamma=float(credit_gamma),
            normalize_std=normalize_std,
        )
        turn_adv_rows = [list(ep.turn_advantages) for ep in gigpo_res.episodes]
        anchor_group_count = int(gigpo_res.anchor_group_count)
        shared_step_fraction = float(gigpo_res.shared_step_fraction)

    # Align per-turn advantages onto token spans (using active response_mask runs if spans omitted)
    span_rows: list[list[tuple[int, int]]] = []
    aligned_adv_rows: list[list[float]] = []
    for idx, sample in enumerate(samples):
        row_advs = turn_adv_rows[idx] if idx < len(turn_adv_rows) else []
        if sample.turn_token_spans and row_advs:
            spans = list(sample.turn_token_spans)
            if len(spans) == len(row_advs):
                span_rows.append(spans)
                aligned_adv_rows.append(row_advs)
            elif len(spans) < len(row_advs):
                # Align latest spans (e.g. final-turn masked trajectory) with trailing turns
                span_rows.append(spans)
                aligned_adv_rows.append(row_advs[-len(spans) :])
            else:
                span_rows.append(spans[: len(row_advs)])
                aligned_adv_rows.append(row_advs)
        else:
            # Find active contiguous runs in response_mask[1:]
            shifted_mask = sample.response_mask[1:]
            runs: list[tuple[int, int]] = []
            start: int | None = None
            for pos, flag in enumerate(shifted_mask):
                if flag > 0 and start is None:
                    start = pos
                elif flag <= 0 and start is not None:
                    runs.append((start, pos))
                    start = None
            if start is not None:
                runs.append((start, len(shifted_mask)))
            if runs and row_advs:
                if len(runs) == len(row_advs):
                    span_rows.append(runs)
                    aligned_adv_rows.append(row_advs)
                else:
                    mean_a = sum(row_advs) / len(row_advs)
                    span_rows.append(runs)
                    aligned_adv_rows.append([mean_a] * len(runs))
            else:
                span_rows.append([])
                aligned_adv_rows.append([])

    expanded_np = rust_accelerator.batch_expand_turn_advantages(
        aligned_adv_rows, span_rows, seq_len
    )
    # Strictly zero any prompt / observation / pad positions
    for idx, sample in enumerate(samples):
        shifted_mask = sample.response_mask[1:]
        for pos in range(seq_len):
            if pos >= len(shifted_mask) or shifted_mask[pos] <= 0:
                expanded_np[idx, pos] = 0.0

    max_abs = float(
        expanded_np.size
        and max(abs(float(expanded_np.min())), abs(float(expanded_np.max())))
    )
    has_signal = (
        max_abs >= 1e-8 or max((abs(a) for a in scalar_advs), default=0.0) >= 1e-8
    )
    return (
        scalar_advs,
        expanded_np.tolist(),
        anchor_group_count,
        shared_step_fraction,
        has_signal,
    )


def _resolve_chunked_parts(model: Any) -> tuple[Any, Any, Any | None] | None:
    """Resolve ``(backbone, lm_head_weight, lm_head_bias)`` including VL wrappers."""
    from stateset_agents.training.chunked_rl_loss import extract_lm_head_and_backbone

    target = model
    if hasattr(target, "base_model") and hasattr(target.base_model, "model"):
        target = target.base_model.model
    # Muse Spark Open layout: target.model.language_model + target.lm_head
    inner_model = getattr(target, "model", None)
    nested_lang = (
        getattr(inner_model, "language_model", None)
        if inner_model is not None
        else None
    )
    if nested_lang is not None:
        lm_head = getattr(target, "lm_head", None) or getattr(
            nested_lang, "lm_head", None
        )
        if lm_head is not None and hasattr(lm_head, "weight"):
            return (nested_lang, lm_head.weight, getattr(lm_head, "bias", None))
    # Nemotron VL layout: target.language_model.{model, lm_head}
    lang = getattr(target, "language_model", None)
    if lang is not None:
        lang_parts = extract_lm_head_and_backbone(lang)
        if lang_parts is not None:
            return lang_parts
    return extract_lm_head_and_backbone(model)


def _encode_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if isinstance(ids, Mapping) and "input_ids" in ids:
            return [int(x) for x in ids["input_ids"]]
        return [int(x) for x in ids]
    joined = (
        "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
    )
    return [int(x) for x in tokenizer.encode(joined)]


def _sandbox_system_prompt(sandbox: ClientMatterSandbox) -> str:
    tools = ", ".join(t["name"] for t in sandbox.list_tools())
    return (
        "You are operating inside a closed-universe StateSet Client Matter Sandbox.\n"
        f"Available tools: {tools}.\n"
        'Invoke tools via <tool_call>{"name": "...", "arguments": {...}}</tool_call>.\n'
        "Search the matter, read key controlling documents, draft a complete work "
        "product via draft_work_product, and call signal_complete when finished."
    )


class FrontierRLRunner:
    """Unified rank-64 LoRA + ``dr_cispo`` RL trainer for frontier models.

    Executes multi-turn **StateSet Sandboxes** (:class:`ClientMatterSandbox`)
    rollouts graded with :class:`HierarchicalRubricReward` (explicitly zero
    length penalty), computes **Dr. GRPO** group-mean advantages + constant-length
    token-sum normalization with **CISPO** clipped importance weights, and updates
    only attention LoRA weights (leaving vision, Mamba, and MoE experts frozen).

    For ``inkling-2-small`` on ``backend="tinker"``, delegates seamlessly to
    :class:`~stateset_agents.remote.tinker_rl.TinkerRLRunner`.
    """

    def __init__(
        self,
        config: FrontierRLConfig,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        model_path_override: str | None = None,
        reward_config: RubricRewardConfig | None = None,
        judge: RubricJudge | None = None,
        rollout_fn: FrontierRolloutFn | None = None,
        lora_target_regex_override: str | None = None,
        apply_lora: bool = True,
        chunk_size: int = 256,
        use_loss_checkpointing: bool = False,
        grad_clip_norm: float = 1.0,
        max_new_tokens_per_turn: int = 256,
        temperature: float = 0.8,
        update_epochs: int = 1,
        tinker_service_client: Any | None = None,
        tinker_module: Any | None = None,
    ) -> None:
        if update_epochs < 1:
            raise ValueError("update_epochs must be >= 1")
        self.config = config
        self._model = model
        self._tokenizer = tokenizer
        self.model_path_override = model_path_override
        self.reward_config = reward_config or RubricRewardConfig()
        self.judge: RubricJudge = judge or DeterministicRubricJudge()
        self.rollout_fn = rollout_fn
        self.lora_target_regex_override = lora_target_regex_override
        self.apply_lora = apply_lora
        self.chunk_size = int(chunk_size)
        self.use_loss_checkpointing = bool(use_loss_checkpointing)
        self.grad_clip_norm = float(grad_clip_norm)
        self.max_new_tokens_per_turn = int(max_new_tokens_per_turn)
        self.temperature = float(temperature)
        self.update_epochs = int(update_epochs)
        self._tinker_service_client = tinker_service_client
        self._tinker_module = tinker_module
        self._lora_info: dict[str, Any] = {}

    def _ensure_model_and_tokenizer(self) -> tuple[Any, Any, dict[str, Any]]:
        if self._model is None:
            import torch
            import transformers

            spec = self.config.spec
            model_id = self.model_path_override or spec.model_id
            load_kwargs: dict[str, Any] = {
                "trust_remote_code": spec.trust_remote_code,
                "attn_implementation": "sdpa",
            }
            if self.model_path_override is None:
                load_kwargs["revision"] = spec.revision
                if spec.dequantize_fp8_to_bf16:
                    fp8_cfg_cls = getattr(transformers, "FineGrainedFP8Config", None)
                    if fp8_cfg_cls is None:
                        raise RuntimeError(
                            f"{spec.display_name} ({spec.model_id}) is an FP8 checkpoint "
                            "requiring transformers.FineGrainedFP8Config(dequantize=True); "
                            "upgrade transformers before running RL."
                        )
                    load_kwargs["quantization_config"] = fp8_cfg_cls(dequantize=True)
            if torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.bfloat16
                load_kwargs["device_map"] = "auto"
            self._tokenizer = load_text_tokenizer(
                transformers.AutoTokenizer,
                model_id,
                revision=spec.revision if self.model_path_override is None else None,
                trust_remote_code=spec.trust_remote_code,
            )
            if (
                self._tokenizer.pad_token_id is None
                and self._tokenizer.eos_token_id is not None
            ):
                self._tokenizer.pad_token = self._tokenizer.eos_token
            is_vl = self.model_path_override is None and spec.architecture in {
                "MuseSparkForConditionalGeneration",
                "NemotronH_Omni_Reasoning_V3",
            }
            explicit_cls = (
                getattr(transformers, spec.architecture, None)
                if self.model_path_override is None
                else None
            )
            auto_cls = (
                explicit_cls
                or (
                    getattr(transformers, "AutoModelForImageTextToText", None)
                    if is_vl
                    else None
                )
                or transformers.AutoModelForCausalLM
            )
            self._model = auto_cls.from_pretrained(model_id, **load_kwargs)

        model = self._model
        if self.apply_lora and not self._lora_info:
            model, info = apply_frontier_text_lora(
                model,
                self.config.spec,
                lora_rank=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_regex_override=self.lora_target_regex_override,
            )
            self._model = model
            self._lora_info = info
        elif not self._lora_info:
            trainable = sum(
                int(p.numel()) for p in model.parameters() if p.requires_grad
            )
            total = sum(int(p.numel()) for p in model.parameters())
            self._lora_info = {
                "model_key": self.config.spec.key,
                "lora_rank": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "matched_module_count": 0,
                "trainable_params": trainable,
                "total_params": total,
            }
        return self._model, self._tokenizer, self._lora_info

    def _model_device(self, model: Any) -> Any:
        import torch

        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _default_rollout_episode(
        self,
        model: Any,
        tokenizer: Any,
        sandbox: ClientMatterSandbox,
    ) -> FrontierRolloutSample:
        """Run a multi-turn ClientMatterSandbox rollout and capture per-token logprobs."""
        import torch
        import torch.nn.functional as F

        if tokenizer is None:
            raise ValueError(
                "FrontierRLRunner requires a tokenizer or custom rollout_fn"
            )
        device = self._model_device(model)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _sandbox_system_prompt(sandbox)},
            {"role": "user", "content": sandbox.task.instruction},
        ]
        last_input_ids: list[int] = []
        last_mask: list[int] = []
        last_old_lp: list[float] = []
        assistant_texts: list[str] = []
        turn_token_spans: list[tuple[int, int]] = []
        turn_process_rewards: list[float] = []
        turn_state_hashes: list[int] = []

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            for _ in range(self.config.max_steps):
                if sandbox.completed or sandbox.execution_limit_reached:
                    break
                anchor_hash = sandbox.state_fingerprint()
                prompt_ids = _encode_chat_prompt(tokenizer, messages)
                if not prompt_ids:
                    prompt_ids = [int(getattr(tokenizer, "bos_token_id", 1) or 1)]
                prompt_tensor = torch.tensor(
                    [prompt_ids], dtype=torch.long, device=device
                )
                with torch.no_grad():
                    if hasattr(model, "generate"):
                        pad_id = getattr(tokenizer, "pad_token_id", None)
                        eos_id = getattr(tokenizer, "eos_token_id", None)
                        gen_kwargs: dict[str, Any] = {
                            "max_new_tokens": min(
                                self.max_new_tokens_per_turn,
                                self.config.max_completion_length,
                            ),
                            "do_sample": self.temperature > 0.0,
                            "pad_token_id": pad_id if pad_id is not None else eos_id,
                        }
                        if self.temperature > 0.0:
                            gen_kwargs["temperature"] = self.temperature
                        seq = model.generate(prompt_tensor, **gen_kwargs)[0].tolist()
                        comp_ids = [int(t) for t in seq[len(prompt_ids) :]]
                    else:
                        out = model(prompt_tensor)
                        logits = out.logits if hasattr(out, "logits") else out
                        next_tok = int(torch.argmax(logits[0, -1]).item())
                        comp_ids = [next_tok]

                    if not comp_ids:
                        comp_ids = [int(getattr(tokenizer, "eos_token_id", 1) or 1)]
                    full_ids = prompt_ids + comp_ids
                    full_tensor = torch.tensor(
                        [full_ids], dtype=torch.long, device=device
                    )
                    out_full = model(full_tensor)
                    logits_full = (
                        out_full.logits if hasattr(out_full, "logits") else out_full
                    )
                    log_probs_full = F.log_softmax(
                        logits_full[:, :-1, :].to(torch.float32), dim=-1
                    )
                    targets = full_tensor[:, 1:].unsqueeze(-1)
                    token_lp = log_probs_full.gather(-1, targets).squeeze(-1)[0]
                    old_lp = [float(x) for x in token_lp.detach().cpu().tolist()]

                text = (
                    str(tokenizer.decode(comp_ids, skip_special_tokens=True))
                    if hasattr(tokenizer, "decode")
                    else ""
                )
                assistant_texts.append(text)
                messages.append({"role": "assistant", "content": text})
                last_input_ids = full_ids
                last_mask = [0] * len(prompt_ids) + [1] * len(comp_ids)
                last_old_lp = old_lp
                turn_token_spans = [(max(0, len(prompt_ids) - 1), len(full_ids) - 1)]
                turn_state_hashes.append(anchor_hash)

                calls = parse_tool_calls(
                    ConversationTurn(role="assistant", content=text)
                )
                if not calls:
                    turn_process_rewards.append(0.0)
                    break
                tool_outputs: list[str] = []
                step_reward = 0.0
                for call in calls:
                    c_name = str(call["name"])
                    c_args = dict(call.get("arguments") or {})
                    res = sandbox.call_tool(c_name, c_args)
                    step_reward += sandbox.score_tool_step(c_name, c_args, res)
                    tool_outputs.append(json.dumps(res, ensure_ascii=False))
                turn_process_rewards.append(round(step_reward, 6))
                messages.append({"role": "user", "content": "\n".join(tool_outputs)})
        finally:
            if was_training:
                model.train()

        if not last_input_ids:
            last_input_ids = [1, 1]
            last_mask = [0, 1]
            last_old_lp = [-1.0]
        deliverable = sandbox.deliverable.strip() or (
            assistant_texts[-1].strip() if assistant_texts else ""
        )
        return FrontierRolloutSample(
            input_ids=last_input_ids,
            response_mask=last_mask,
            old_logprobs=last_old_lp,
            deliverable_text=deliverable,
            steps_taken=sandbox.steps_taken,
            turn_token_spans=turn_token_spans,
            turn_process_rewards=turn_process_rewards,
            turn_state_hashes=turn_state_hashes,
        )

    def _grade_sample(
        self, sandbox: ClientMatterSandbox, sample: FrontierRolloutSample
    ) -> tuple[float, float, float, bool]:
        if sample.reward is not None:
            return (
                float(sample.reward),
                float(sample.criteria_pass_rate),
                float(sample.issue_group_pass_rate),
                bool(sample.all_criteria_passed),
            )
        graded = _run_coro_sync(
            sandbox.grade_deliverable(
                judge=self.judge, fallback_text=sample.deliverable_text
            )
        )
        return (
            float(graded["reward"]),
            float(graded["criteria_fraction"]),
            float(graded["issue_group_fraction"]),
            bool(graded["all_criteria_passed"]),
        )

    def _rl_step(
        self,
        model: Any,
        optimizer: Any,
        samples: list[FrontierRolloutSample],
        advantages: list[float],
        *,
        policy_lag: int = 0,
        rollout_health_guard: bool = False,
        health_max_kl: float = 0.15,
        health_min_ess_ratio: float = 0.25,
        health_max_policy_lag: int = 2,
        token_advantages: list[list[float]] | None = None,
        opd_coef: float = 0.0,
        opd_rl_coef: float = 1.0,
        opd_adv_clip: float = 5.0,
        teacher_model: Any | None = None,
        sdpo_coef: float = 0.0,
        sdpo_rl_coef: float = 1.0,
        sdpo_adv_clip: float = 5.0,
        entropy_floor: float = 0.08,
        entropy_ceiling: float = 2.5,
        rollout_mismatch_warn_gap: float | None = None,
        rollout_mismatch_tis_cap: float = 2.0,
    ) -> dict[str, Any]:
        """Run one ``dr_cispo`` / chunked policy-gradient backward & optimizer step."""
        import numpy as np
        import torch

        from stateset_agents.core import rust_accelerator
        from stateset_agents.training.chunked_rl_loss import chunked_rl_policy_loss
        from stateset_agents.training.objectives import OBJECTIVES, policy_loss
        from stateset_agents.training.on_policy_distill import (
            compute_sdpo_hindsight_logprobs,
            compute_teacher_logprobs_local,
        )
        from stateset_agents.training.rl_losses import gather_token_logprobs

        device = self._model_device(model)
        bsz = len(samples)
        max_len = max(len(s.input_ids) for s in samples)
        pad_id = (
            int(getattr(self._tokenizer, "pad_token_id", 0) or 0)
            if self._tokenizer is not None
            else 0
        )

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        response_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
        old_logprobs = torch.zeros(
            (bsz, max_len - 1), dtype=torch.float32, device=device
        )
        trained_tokens = 0

        for idx, sample in enumerate(samples):
            seq_len = len(sample.input_ids)
            input_ids[idx, :seq_len] = torch.tensor(
                sample.input_ids, dtype=torch.long, device=device
            )
            response_mask[idx, :seq_len] = torch.tensor(
                sample.response_mask, dtype=torch.float32, device=device
            )
            old_logprobs[idx, : seq_len - 1] = torch.tensor(
                sample.old_logprobs, dtype=torch.float32, device=device
            )
            trained_tokens += int(sum(sample.response_mask[1:]))

        if token_advantages is not None:
            adv_tensor = torch.zeros(
                (bsz, max_len - 1), dtype=torch.float32, device=device
            )
            for idx, row in enumerate(token_advantages[:bsz]):
                cols = min(len(row), max_len - 1)
                if cols > 0:
                    adv_tensor[idx, :cols] = torch.tensor(
                        row[:cols], dtype=torch.float32, device=device
                    )
            # Enforce exact zero credit on prompt, tool-observation, and padding tokens
            adv_tensor = adv_tensor * response_mask[:, 1:]
        else:
            adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)

        opd_reverse_kl = 0.0
        opd_mean_gap = 0.0
        opd_active_tokens = 0
        has_sample_teacher = all(s.teacher_logprobs is not None for s in samples)
        if float(opd_coef) > 0.0 and (has_sample_teacher or teacher_model is not None):
            if has_sample_teacher:
                teacher_np: np.ndarray[Any, np.dtype[np.float64]] = np.zeros(
                    (bsz, max_len - 1), dtype=np.float64
                )
                for idx, sample in enumerate(samples):
                    t_lps = sample.teacher_logprobs or []
                    cols = min(len(t_lps), max_len - 1)
                    if cols > 0:
                        teacher_np[idx, :cols] = np.asarray(
                            t_lps[:cols], dtype=np.float64
                        )
            else:
                t_lp_tensor = compute_teacher_logprobs_local(
                    teacher_model,
                    input_ids,
                    response_mask,
                    chunk_size=self.chunk_size,
                )
                teacher_np = np.asarray(
                    t_lp_tensor.detach().cpu().to(torch.float64).numpy()
                )
            student_old_np = np.asarray(
                old_logprobs.detach().cpu().to(torch.float64).numpy()
            )
            shift_mask_np = np.asarray(
                response_mask[:, 1:].detach().cpu().to(torch.float64).numpy()
            )
            if adv_tensor.ndim == 2:
                rl_adv_np = np.asarray(
                    adv_tensor.detach().cpu().to(torch.float64).numpy()
                )
            else:
                rl_adv_np = np.broadcast_to(
                    np.asarray(advantages, dtype=np.float64)[:, None],
                    (bsz, max_len - 1),
                ).copy()
            opd_res = rust_accelerator.compute_opd_reverse_kl_advantages(
                student_old_np,
                teacher_np,
                shift_mask_np,
                rl_advantages=rl_adv_np,
                opd_coef=float(opd_coef),
                rl_coef=float(opd_rl_coef),
                adv_clip=float(opd_adv_clip),
                center_per_token=False,
            )
            opd_reverse_kl = float(opd_res["reverse_kl_mean"])
            opd_mean_gap = float(opd_res["mean_logprob_gap"])
            opd_active_tokens = int(opd_res["active_tokens"])
            adv_tensor = (
                torch.tensor(opd_res["advantages"], dtype=torch.float32, device=device)
                * response_mask[:, 1:]
            )

        sdpo_reverse_kl = 0.0
        sdpo_active_tokens = 0
        has_sample_hindsight = all(
            s.hindsight_input_ids is not None and s.hindsight_response_mask is not None
            for s in samples
        )
        if float(sdpo_coef) > 0.0 and has_sample_hindsight:
            max_hind_len = max(len(s.hindsight_input_ids or []) for s in samples)
            hind_ids = torch.full(
                (bsz, max_hind_len), pad_id, dtype=torch.long, device=device
            )
            hind_mask = torch.zeros(
                (bsz, max_hind_len), dtype=torch.float32, device=device
            )
            for idx, sample in enumerate(samples):
                h_ids = sample.hindsight_input_ids or []
                h_m = sample.hindsight_response_mask or []
                hlen = len(h_ids)
                hind_ids[idx, :hlen] = torch.tensor(
                    h_ids, dtype=torch.long, device=device
                )
                hind_mask[idx, :hlen] = torch.tensor(
                    h_m, dtype=torch.float32, device=device
                )
            sdpo_lp_tensor = compute_sdpo_hindsight_logprobs(
                model,
                response_mask,
                hind_ids,
                hind_mask,
                chunk_size=self.chunk_size,
            )
            sdpo_teacher_np = np.asarray(
                sdpo_lp_tensor.detach().cpu().to(torch.float64).numpy()
            )
            student_old_np = np.asarray(
                old_logprobs.detach().cpu().to(torch.float64).numpy()
            )
            shift_mask_np = np.asarray(
                response_mask[:, 1:].detach().cpu().to(torch.float64).numpy()
            )
            if adv_tensor.ndim == 2:
                base_adv_np = np.asarray(
                    adv_tensor.detach().cpu().to(torch.float64).numpy()
                )
            else:
                base_adv_np = np.broadcast_to(
                    np.asarray(advantages, dtype=np.float64)[:, None],
                    (bsz, max_len - 1),
                ).copy()
            sdpo_res = rust_accelerator.compute_opd_reverse_kl_advantages(
                student_old_np,
                sdpo_teacher_np,
                shift_mask_np,
                rl_advantages=base_adv_np,
                opd_coef=float(sdpo_coef),
                rl_coef=float(sdpo_rl_coef),
                adv_clip=float(sdpo_adv_clip),
                center_per_token=False,
            )
            sdpo_reverse_kl = float(sdpo_res["reverse_kl_mean"])
            sdpo_active_tokens = int(sdpo_res["active_tokens"])
            adv_tensor = (
                torch.tensor(sdpo_res["advantages"], dtype=torch.float32, device=device)
                * response_mask[:, 1:]
            )

        model.train()
        optimizer.zero_grad()

        parts = _resolve_chunked_parts(model)
        if parts is not None:
            backbone, lm_weight, lm_bias = parts
            out = backbone(input_ids)
            hidden = (
                out.last_hidden_state
                if hasattr(out, "last_hidden_state")
                else (out[0] if isinstance(out, tuple) else out)
            )
            res = chunked_rl_policy_loss(
                hidden,
                lm_weight,
                input_ids,
                response_mask,
                old_logprobs,
                adv_tensor,
                algorithm=self.config.objective,
                lm_head_bias=lm_bias,
                clip_low=self.config.clip_low,
                clip_high=self.config.clip_high,
                kl_coef=self.config.kl_coef,
                chunk_size=self.chunk_size,
                use_checkpointing=self.use_loss_checkpointing,
                max_completion_length=self.config.max_completion_length,
                cispo_is_cap=self.config.async_is_clip_max,
            )
            loss = res["loss"]
            pg_loss_val = float(res["pg_loss"].item())
            clip_frac = float(res["clip_fraction"])
            mean_ratio = float(res["mean_ratio"])
            kernel_backend = str(res["kernel_backend"])
            with torch.no_grad():
                cur_lp_det = res["token_logprobs"].detach()
                m_det = res["mask"].detach()
                log_ratio = (cur_lp_det - old_logprobs).clamp(-20.0, 20.0)
                active = m_det > 0.5
                max_ratio = (
                    float(torch.exp(log_ratio[active]).max().item())
                    if bool(active.any().item())
                    else 1.0
                )
                approx_kl = float(
                    ((old_logprobs - cur_lp_det) * m_det).sum().item()
                    / max(float(m_det.sum().item()), 1.0)
                )
                health_cur_lp = cur_lp_det
                health_mask = m_det
                health_entropy = (-cur_lp_det).clamp(min=0.0)
        else:
            out_fb = model(input_ids)
            logits = out_fb.logits if hasattr(out_fb, "logits") else out_fb
            cur_lp, eff_mask = gather_token_logprobs(logits, input_ids, response_mask)
            obj = OBJECTIVES[self.config.objective].with_(
                clip_low=self.config.clip_low,
                clip_high=self.config.clip_high,
                is_cap=self.config.async_is_clip_max,
                max_completion_length=self.config.max_completion_length,
            )
            pl_res = policy_loss(
                logp_cur=cur_lp,
                logp_old=old_logprobs,
                advantages=adv_tensor,
                mask=eff_mask,
                objective=obj,
            )
            loss = pl_res.loss
            clip_frac = float(
                pl_res.metrics.get(
                    "clip_fraction", pl_res.metrics.get("clip_frac", 0.0)
                )
            )
            mean_ratio = float(pl_res.metrics.get("ratio_mean", 1.0))
            pg_loss_val = float(
                pl_res.metrics.get(
                    "policy_loss",
                    pl_res.metrics.get("pg_loss", float(pl_res.loss.detach().item())),
                )
            )
            kernel_backend = "torch_full_logits"
            with torch.no_grad():
                cur_lp_det = cur_lp.detach()
                log_ratio = (cur_lp_det - old_logprobs).clamp(-20.0, 20.0)
                active = eff_mask > 0.5
                max_ratio = (
                    float(torch.exp(log_ratio[active]).max().item())
                    if bool(active.any().item())
                    else 1.0
                )
                approx_kl = float(
                    ((old_logprobs - cur_lp_det) * eff_mask).sum().item()
                    / max(float(eff_mask.sum().item()), 1.0)
                )
                health_cur_lp = cur_lp_det
                health_mask = eff_mask.detach()
                shift_lp = torch.log_softmax(logits[:, :-1, :].detach().float(), dim=-1)
                health_entropy = (-(shift_lp.exp() * shift_lp).sum(dim=-1)).clamp(
                    min=0.0
                )

        # Sub-millisecond Rust v0.3.0 Kish ESS / Schulman k3 KL / CISPO health guard
        cur_np = np.asarray(health_cur_lp.cpu().to(torch.float64).numpy())
        old_np = np.asarray(old_logprobs.detach().cpu().to(torch.float64).numpy())
        mask_np = np.asarray(health_mask.cpu().to(torch.float64).numpy())
        ent_np = np.asarray(health_entropy.cpu().to(torch.float64).numpy())
        adv_ent_np = (
            np.asarray(adv_tensor.detach().cpu().to(torch.float64).numpy())
            if adv_tensor.ndim == 2
            else np.asarray(advantages, dtype=np.float64)
        )
        health = rust_accelerator.assess_rollout_health(
            cur_np,
            old_np,
            mask_np,
            logp_ref=old_np,
            policy_lag=int(policy_lag),
            kl_estimator="k3",
            clip_low=float(self.config.clip_low),
            clip_high=float(self.config.clip_high),
            is_cap=float(self.config.async_is_clip_max),
            max_kl=float(health_max_kl),
            min_ess_ratio=float(health_min_ess_ratio),
            max_policy_lag=int(health_max_policy_lag),
        )
        ent_stats = rust_accelerator.compute_entropy_health_stats(
            ent_np,
            cur_np,
            old_np,
            adv_ent_np,
            mask_np,
            clip_low=float(self.config.clip_low),
            clip_high=float(self.config.clip_high),
            entropy_floor=float(entropy_floor),
            entropy_ceiling=float(entropy_ceiling),
        )
        mismatch_verdict = "ALIGNED"
        mismatch_p95_gap = 0.0
        if rollout_mismatch_warn_gap is not None:
            mm_warn = max(0.0, float(rollout_mismatch_warn_gap))
            mm_stats = rust_accelerator.compute_rollout_mismatch_calibration(
                cur_np,
                old_np,
                mask=mask_np,
                tis_cap=float(rollout_mismatch_tis_cap),
                warn_p95_gap=mm_warn,
                critical_p95_gap=max(mm_warn * 2.5, mm_warn + 0.10),
            )
            mismatch_verdict = str(mm_stats["verdict"])
            mismatch_p95_gap = float(mm_stats["p95_abs_logp_gap"])
        health_action = str(health["action"])
        health_reasons = list(health.get("reasons") or [])
        step_skipped = bool(rollout_health_guard and health_action == "ROLLBACK")

        if step_skipped:
            optimizer.zero_grad()
        else:
            loss.backward()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if trainable_params and self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad()

        return {
            "loss": float(loss.detach().item()),
            "pg_loss": pg_loss_val,
            "clip_fraction": clip_frac,
            "mean_ratio": mean_ratio,
            "max_ratio": max_ratio,
            "approx_kl": approx_kl,
            "kl_k3": float(health["kl_mean"]),
            "ess_ratio": float(health["ess_ratio"]),
            "health_action": health_action,
            "health_reasons": health_reasons,
            "step_skipped_by_health_guard": step_skipped,
            "trained_tokens": 0 if step_skipped else trained_tokens,
            "kernel_backend": kernel_backend,
            "opd_reverse_kl": opd_reverse_kl,
            "opd_mean_logprob_gap": opd_mean_gap,
            "opd_active_tokens": opd_active_tokens,
            "sdpo_reverse_kl": sdpo_reverse_kl,
            "sdpo_active_tokens": sdpo_active_tokens,
            "mean_policy_entropy": float(ent_stats["mean_entropy"]),
            "entropy_health": str(ent_stats["verdict"]),
            "rollout_mismatch_verdict": mismatch_verdict,
            "rollout_mismatch_p95_gap": mismatch_p95_gap,
        }

    def _save_checkpoint(self, model: Any, checkpoint_dir: Path) -> Path:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained"):
            try:
                model.save_pretrained(str(checkpoint_dir))
                return checkpoint_dir
            except Exception:
                # Plain nn.Module wrapped in PEFT without HF config falls back to safetensors
                pass
        adapter_state = {
            name: param.detach().cpu().contiguous()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        try:
            from safetensors.torch import save_file as save_safetensors

            save_safetensors(
                adapter_state, str(checkpoint_dir / "adapter_model.safetensors")
            )
        except ImportError:
            _atomic_write_json(
                checkpoint_dir / "adapter_manifest.json",
                {
                    name: {
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                    }
                    for name, tensor in adapter_state.items()
                },
            )
        return checkpoint_dir

    def _config_fingerprint(self) -> str:
        payload = {
            "model": self.config.spec.key,
            "backend": self.config.resolved_backend,
            "objective": self.config.objective,
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "learning_rate": self.config.learning_rate,
            "rollout_group_size": self.config.rollout_group_size,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _save_resume_checkpoint(
        self,
        model: Any,
        optimizer: Any,
        round_dir: Path,
        *,
        completed_round: int,
        global_step: int,
        round_summaries: list[FrontierRLRoundSummary],
        vllm_sync_history: list[dict[str, Any]],
    ) -> Path:
        """Persist a pickle-free resumable checkpoint (LoRA + AdamW moments + metadata)."""
        round_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir = self._save_checkpoint(model, round_dir / "lora_adapter")

        # Save AdamW first/second moments in safetensors (zero torch.save pickle risk)
        opt_tensors: dict[str, Any] = {}
        opt_steps: dict[str, int] = {}
        param_to_name = {
            id(p): name for name, p in model.named_parameters() if p.requires_grad
        }
        for group in optimizer.param_groups:
            for p in group["params"]:
                pname = param_to_name.get(id(p))
                if pname is None:
                    continue
                st = optimizer.state.get(p)
                if not st:
                    continue
                step_val = st.get("step")
                if step_val is not None:
                    opt_steps[pname] = int(
                        step_val.item() if hasattr(step_val, "item") else step_val
                    )
                for key in ("exp_avg", "exp_avg_sq"):
                    val = st.get(key)
                    if val is not None and hasattr(val, "detach"):
                        opt_tensors[f"{pname}::{key}"] = val.detach().cpu().contiguous()

        has_opt_safetensors = False
        if opt_tensors:
            try:
                from safetensors.torch import save_file as save_safetensors

                save_safetensors(
                    opt_tensors, str(round_dir / "optimizer_state.safetensors")
                )
                has_opt_safetensors = True
            except ImportError:
                pass
        _atomic_write_json(
            round_dir / "optimizer_meta.json",
            {
                "has_safetensors": has_opt_safetensors,
                "steps": opt_steps,
                "tensor_keys": sorted(opt_tensors),
            },
        )
        _atomic_write_json(
            round_dir / "training_state.json",
            {
                "schema_version": 1,
                "config_sha256": self._config_fingerprint(),
                "model_key": self.config.spec.key,
                "completed_round": int(completed_round),
                "next_round": int(completed_round) + 1,
                "global_step": int(global_step),
                "seed": int(self.config.seed),
                "adapter_dir": str(adapter_dir),
                "rounds": [r.to_dict() for r in round_summaries],
                "vllm_sync_history": list(vllm_sync_history),
            },
        )
        return round_dir

    def _restore_resume_checkpoint(
        self,
        model: Any,
        optimizer: Any,
        resume_path: str | Path,
    ) -> tuple[int, int, list[FrontierRLRoundSummary], list[dict[str, Any]], Path]:
        """Restore a pickle-free resumable checkpoint with fail-closed config verification."""
        import torch

        target = Path(resume_path)
        latest_ptr = target / "latest_checkpoint.json"
        if latest_ptr.exists() and not (target / "training_state.json").exists():
            ptr = json.loads(latest_ptr.read_text(encoding="utf-8"))
            ckpt_raw = str(ptr.get("checkpoint_dir") or "").strip()
            if not ckpt_raw:
                raise ValueError(f"Invalid latest_checkpoint.json in {target}")
            target = Path(ckpt_raw)

        state_file = target / "training_state.json"
        if not state_file.exists():
            raise FileNotFoundError(
                f"No training_state.json found in resume checkpoint directory {target}"
            )
        state = json.loads(state_file.read_text(encoding="utf-8"))
        expected_sha = self._config_fingerprint()
        saved_sha = str(state.get("config_sha256") or "")
        if saved_sha != expected_sha:
            raise ValueError(
                f"Resume checkpoint config_sha256 mismatch ({saved_sha[:12]} != "
                f"{expected_sha[:12]}); refusing to resume across incompatible RL configs."
            )

        # Restore LoRA adapter weights from pickle-free safetensors
        adapter_file = target / "lora_adapter" / "adapter_model.safetensors"
        if adapter_file.exists():
            from safetensors.torch import load_file as load_safetensors

            loaded_adapter = load_safetensors(str(adapter_file))
            named_params = dict(model.named_parameters())
            with torch.no_grad():
                for pname, tensor in loaded_adapter.items():
                    param = named_params.get(pname)
                    if param is not None and tuple(param.shape) == tuple(tensor.shape):
                        param.copy_(tensor.to(device=param.device, dtype=param.dtype))

        # Restore AdamW moments from pickle-free safetensors
        opt_file = target / "optimizer_state.safetensors"
        opt_meta_file = target / "optimizer_meta.json"
        if opt_file.exists() and opt_meta_file.exists():
            from safetensors.torch import load_file as load_safetensors

            opt_meta = json.loads(opt_meta_file.read_text(encoding="utf-8"))
            opt_steps = opt_meta.get("steps") or {}
            opt_tensors = load_safetensors(str(opt_file))
            named_params = {
                name: p for name, p in model.named_parameters() if p.requires_grad
            }
            for pname, param in named_params.items():
                avg_k = f"{pname}::exp_avg"
                sq_k = f"{pname}::exp_avg_sq"
                if avg_k in opt_tensors and sq_k in opt_tensors:
                    step_num = int(opt_steps.get(pname, 0))
                    optimizer.state[param] = {
                        "step": torch.tensor(float(step_num)),
                        "exp_avg": opt_tensors[avg_k].to(
                            device=param.device, dtype=param.dtype
                        ),
                        "exp_avg_sq": opt_tensors[sq_k].to(
                            device=param.device, dtype=param.dtype
                        ),
                    }

        restored_rounds = [
            FrontierRLRoundSummary(**r) for r in (state.get("rounds") or [])
        ]
        restored_sync = list(state.get("vllm_sync_history") or [])
        next_round = int(state.get("next_round", len(restored_rounds)))
        global_step = int(state.get("global_step", 0))
        return next_round, global_step, restored_rounds, restored_sync, target

    def train_client_matters(
        self,
        tasks: Sequence[ClientMatterTask] | None = None,
        *,
        rounds: int = 2,
        output_dir: str | Path = "outputs/frontier_rl",
        resume_from: str | Path | None = None,
        checkpoint_every_round: bool = False,
        vllm_sync_client: VLLMLoRASyncClient | None = None,
        max_policy_lag_rounds: int | None = None,
        rollout_health_guard: bool = False,
        health_max_kl: float = 0.15,
        health_min_ess_ratio: float = 0.25,
        turn_credit_mode: str = "none",
        step_credit_weight: float = 0.5,
        credit_gamma: float = 0.98,
        use_adaptive_curriculum: bool = False,
        curriculum_batch_size: int | None = None,
        curriculum_synthesize_self_play: bool = True,
        opd_coef: float = 0.0,
        opd_rl_coef: float = 1.0,
        opd_adv_clip: float = 5.0,
        teacher_model: Any | None = None,
        sdpo_coef: float = 0.0,
        sdpo_rl_coef: float = 1.0,
        sdpo_adv_clip: float = 5.0,
        enable_dynamic_sampling: bool = False,
        dynamic_sampling_max_resamples: int = 4,
        enable_verified_replay: bool = False,
        replay_min_reward: float = 0.75,
        replay_max_staleness: int = 4,
        replay_capacity_per_task: int = 16,
        overlong_max_length: int = 0,
        overlong_cache_length: int = 0,
        overlong_penalty: float = 0.0,
        entropy_floor: float = 0.08,
        entropy_ceiling: float = 2.5,
        constraint_specs: Sequence[Any] | None = None,
        cvar_alpha: float = 0.25,
        cvar_risk_weight: float = 0.0,
        adaptive_kl_target: float | None = None,
        adaptive_kl_min: float = 1e-4,
        adaptive_kl_max: float = 1.0,
        enable_domain_mix: bool = False,
        domain_mix_eta: float = 0.5,
        domain_mix_min_weight: float = 0.10,
        promotion_baseline_scores: Sequence[float] | None = None,
        preference_mode: str = "none",
        preference_beta: float = 0.1,
        preference_gamma: float = 0.5,
        preference_coef: float = 0.0,
        rollout_mismatch_warn_gap: float | None = None,
        rollout_mismatch_tis_cap: float = 2.0,
        async_staleness_half_life: float | None = None,
        async_staleness_max_lag: int = 4,
        reasoning_target_budget: float | None = None,
        reasoning_efficiency_weight: float = 0.15,
        kv_cache_budget_gb: float | None = None,
        kv_bytes_per_token: float = 131072.0,
        context_budget_tokens: float | None = None,
        lora_max_forgetting_drift: float | None = None,
        reward_hacking_max_length_corr: float | None = None,
        tool_sla_p95_ms: float | None = None,
        diversity_dup_sim_threshold: float | None = None,
        curriculum_mastery_threshold: float | None = None,
    ) -> FrontierRLResult:
        """Execute multi-round rank-64 RL over StateSet Client Matter Sandboxes."""
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        resolved_credit_mode = str(turn_credit_mode or "none").strip().lower()
        if resolved_credit_mode not in VALID_TURN_CREDIT_MODES:
            raise ValueError(
                f"Unsupported turn_credit_mode {turn_credit_mode!r}; expected one of "
                f"{VALID_TURN_CREDIT_MODES}"
            )
        active_tasks = (
            list(tasks) if tasks is not None else default_client_matter_tasks()
        )
        if not active_tasks:
            raise ValueError("train_client_matters requires at least one task")

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        if self.config.resolved_backend == "tinker":
            from stateset_agents.remote.tinker_rl import TinkerRLConfig, TinkerRLRunner

            tinker_loss = (
                "cispo"
                if self.config.objective in {"dr_cispo", "cispo"}
                else "importance_sampling"
            )
            tinker_cfg = TinkerRLConfig(
                base_model=self.config.spec.model_id,
                lora_rank=self.config.lora_rank,
                learning_rate=self.config.learning_rate,
                rollout_group_size=self.config.rollout_group_size,
                rounds=rounds,
                max_tokens=min(self.config.max_completion_length, 4096),
                max_steps=self.config.max_steps,
                loss_fn=tinker_loss,
                advantage_normalization=(
                    "dr_grpo"
                    if self.config.objective in {"dr_cispo", "dr_grpo"}
                    else "group_norm"
                ),
                loss_normalization=(
                    "dr_grpo"
                    if self.config.objective in {"dr_cispo", "dr_grpo"}
                    else "token"
                ),
                clip_low=self.config.clip_low,
                clip_high=self.config.clip_high,
                async_is_clip_max=self.config.async_is_clip_max,
                seed=self.config.seed,
            )
            tinker_runner = TinkerRLRunner(
                tinker_cfg,
                reward_config=self.reward_config,
                judge=self.judge,
                service_client=self._tinker_service_client,
                tinker_module=self._tinker_module,
                tokenizer=self._tokenizer,
            )
            t_res = tinker_runner.train_client_matters(
                output_dir=out_root, tasks=active_tasks
            )
            mapped_rounds = [
                FrontierRLRoundSummary(
                    round_index=r.round_index,
                    episodes=r.episodes,
                    retained_groups=r.retained_groups,
                    skipped_constant_groups=r.skipped_constant_groups,
                    mean_reward=r.mean_reward,
                    criteria_pass_rate=0.0,
                    issue_group_pass_rate=0.0,
                    all_pass_rate=r.all_pass_rate,
                    loss=0.0,
                    pg_loss=0.0,
                    clip_fraction=0.0,
                    mean_ratio=1.0,
                    trained_tokens=r.trained_tokens,
                    optimizer_steps=1 if r.trained_datums > 0 else 0,
                    kernel_backend="tinker_remote",
                )
                for r in t_res.rounds
            ]
            metrics_path = _atomic_write_json(
                out_root / "frontier_rl_metrics.json",
                [r.to_dict() for r in mapped_rounds],
            )
            result = FrontierRLResult(
                model_key=self.config.spec.key,
                model_id=self.config.spec.model_id,
                backend="tinker",
                objective=self.config.objective,
                lora_rank=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                learning_rate=self.config.learning_rate,
                rollout_group_size=self.config.rollout_group_size,
                trainable_params=0,
                total_params=0,
                matched_module_count=0,
                checkpoint_dir=t_res.pointer_path,
                metrics_path=str(metrics_path),
                rounds=mapped_rounds,
                tinker_result=t_res.to_dict(),
            )
            _atomic_write_json(out_root / "frontier_rl_summary.json", result.to_dict())
            return result

        import torch

        model, tokenizer, lora_info = self._ensure_model_and_tokenizer()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("FrontierRLRunner has zero trainable parameters.")
        optimizer = torch.optim.AdamW(
            trainable_params, lr=float(self.config.learning_rate)
        )
        initial_2d_snapshots: list[tuple[Any, Any]] = []
        if (
            lora_max_forgetting_drift is not None
            and float(lora_max_forgetting_drift) > 0.0
        ):
            for p in trainable_params:
                if p.ndim == 2 and len(initial_2d_snapshots) < 16:
                    initial_2d_snapshots.append((p, p.detach().float().clone()))

        round_summaries: list[FrontierRLRoundSummary] = []
        vllm_sync_history: list[dict[str, Any]] = []
        start_round = 0
        global_step = 0
        resumed_path_str: str | None = None
        if resume_from is not None:
            (
                start_round,
                global_step,
                round_summaries,
                vllm_sync_history,
                resolved_resume,
            ) = self._restore_resume_checkpoint(model, optimizer, resume_from)
            resumed_path_str = str(resolved_resume)

        torch.manual_seed(int(self.config.seed) + start_round)

        from stateset_agents.training.dynamic_sampling import (
            DynamicSamplingConfig,
            OverlongShapingConfig,
            VerifiedReplayBuffer,
            apply_dapo_overlong_shaping,
            has_reward_variance,
            rescue_zero_variance_group,
        )

        dyn_cfg = DynamicSamplingConfig(
            enable_dynamic_sampling=bool(enable_dynamic_sampling),
            max_extra_resamples=int(dynamic_sampling_max_resamples),
            enable_verified_replay=bool(enable_verified_replay),
            replay_min_reward=float(replay_min_reward),
            replay_max_staleness=int(replay_max_staleness),
            replay_capacity_per_task=int(replay_capacity_per_task),
        )
        overlong_cfg = OverlongShapingConfig(
            max_length=int(overlong_max_length),
            cache_length=int(overlong_cache_length),
            max_penalty=float(overlong_penalty),
        )
        replay_buffer = (
            VerifiedReplayBuffer(
                min_reward=dyn_cfg.replay_min_reward,
                max_staleness=dyn_cfg.replay_max_staleness,
                capacity_per_task=dyn_cfg.replay_capacity_per_task,
            )
            if dyn_cfg.enable_verified_replay
            else None
        )
        constraint_controller = None
        if constraint_specs:
            from stateset_agents.training.constrained_rl import (
                ConstrainedObjectiveController,
                ConstraintSpec,
            )

            resolved_specs = [
                s if isinstance(s, ConstraintSpec) else ConstraintSpec(**dict(s))
                for s in constraint_specs
            ]
            constraint_controller = ConstrainedObjectiveController(resolved_specs)
        kl_controller = None
        if adaptive_kl_target is not None:
            from stateset_agents.training.risk_and_tts import AdaptiveKLController

            kl_controller = AdaptiveKLController(
                init_kl_coef=(
                    float(self.config.kl_coef)
                    if float(self.config.kl_coef) > 0.0
                    else 0.05
                ),
                target_kl=float(adaptive_kl_target),
                min_kl_coef=float(adaptive_kl_min),
                max_kl_coef=float(adaptive_kl_max),
            )
        cvar_enabled = float(cvar_risk_weight) > 0.0
        if cvar_enabled:
            from stateset_agents.training.risk_and_tts import CVaRConfig

            CVaRConfig(alpha=float(cvar_alpha), risk_weight=float(cvar_risk_weight))
        domain_mix_controller = None
        if enable_domain_mix:
            from stateset_agents.training.arena_promotion import (
                OnlineDataMixController,
            )

            unique_domains = sorted({t.domain for t in active_tasks})
            safe_floor = min(
                float(domain_mix_min_weight), 1.0 / float(max(len(unique_domains), 1))
            )
            domain_mix_controller = OnlineDataMixController(
                unique_domains,
                eta=float(domain_mix_eta),
                min_weight=safe_floor,
            )
        resolved_pref_mode = str(preference_mode or "none").strip().lower()
        if resolved_pref_mode != "none":
            from stateset_agents.training.preference_alignment import PreferenceConfig

            PreferenceConfig(
                method=resolved_pref_mode,
                beta=float(preference_beta),
                gamma=float(preference_gamma),
            )
        curriculum = None
        task_registry: dict[str, ClientMatterTask] = {
            t.matter_id: t for t in active_tasks
        }
        if use_adaptive_curriculum:
            from stateset_agents.training.adaptive_curriculum import (
                AdaptiveDifficultyCurriculum,
                CurriculumTask,
            )

            curriculum = AdaptiveDifficultyCurriculum(
                [
                    CurriculumTask(
                        task_id=t.matter_id,
                        domain=t.domain,
                        prompt=t.instruction,
                        difficulty=1,
                        source="seed",
                    )
                    for t in active_tasks
                ],
                seed=int(self.config.seed),
            )

        for round_idx in range(start_round, rounds):
            round_rewards: list[float] = []
            round_crit: list[float] = []
            round_grp: list[float] = []
            round_all_pass: list[float] = []
            retained_groups = 0
            skipped_groups = 0
            losses: list[float] = []
            pg_losses: list[float] = []
            clip_fracs: list[float] = []
            ratios: list[float] = []
            max_ratios: list[float] = []
            approx_kls: list[float] = []
            kl_k3s: list[float] = []
            ess_ratios: list[float] = []
            round_anchor_groups = 0
            round_shared_fracs: list[float] = []
            round_opd_kls: list[float] = []
            round_opd_gaps: list[float] = []
            round_opd_tokens = 0
            round_sdpo_kls: list[float] = []
            round_sdpo_tokens = 0
            round_rescued_dynamic = 0
            round_rescued_replay = 0
            round_overlong_penalties: list[float] = []
            round_entropies: list[float] = []
            round_feasible_fracs: list[float] = []
            round_cvar_tails: list[float] = []
            round_domain_rewards: dict[str, list[float]] = {}
            round_pref_accs: list[float] = []
            round_pref_margins: list[float] = []
            round_prm_savings: list[float] = []
            round_mismatch_gaps: list[float] = []
            mismatch_severity = {
                "ALIGNED": 0,
                "MISMATCH_WARN": 1,
                "FALLBACK_BF16_ROLLOUT": 2,
            }
            worst_mismatch_verdict = "ALIGNED"
            round_staleness_weights: list[float] = []
            round_staleness_dropped = 0
            staleness_severity = {
                "FRESH": 0,
                "STALE_WARN": 1,
                "SYNC_REQUIRED": 2,
            }
            worst_staleness_verdict = "FRESH"
            round_budget_utils: list[float] = []
            round_rec_budgets: list[float] = []
            budget_severity = {
                "BUDGET_OPTIMAL": 0,
                "BUDGET_WARN": 1,
                "UNDER_BUDGETED": 2,
                "OVERTHINKING_COLLAPSE": 3,
            }
            worst_budget_verdict = "BUDGET_OPTIMAL"
            round_kv_utils: list[float] = []
            round_kv_sharing: list[float] = []
            kv_severity = {
                "KV_HEALTHY": 0,
                "THROTTLE_CONCURRENCY": 1,
                "EVICT_OR_PREEMPT": 2,
            }
            worst_kv_verdict = "KV_HEALTHY"
            round_ctx_compressions: list[float] = []
            ctx_severity = {
                "CONTEXT_FITS": 0,
                "COMPACT_TURNS": 1,
                "OVERFLOW_DROP": 2,
            }
            worst_ctx_verdict = "CONTEXT_FITS"
            round_hacking_corrs: list[float] = []
            hacking_severity = {
                "REWARD_CLEAN": 0,
                "HACKING_WARN": 1,
                "REWARD_HIJACKED": 2,
            }
            worst_hacking_verdict = "REWARD_CLEAN"
            round_tool_latencies: list[float] = []
            round_tool_successes: list[float] = []
            round_div_ratios: list[float] = []
            div_severity = {
                "DIVERSITY_HEALTHY": 0,
                "REDUNDANCY_WARN": 1,
                "MODE_COLLAPSE": 2,
            }
            worst_div_verdict = "DIVERSITY_HEALTHY"
            round_task_pass_rates: list[float] = []
            entropy_severity = {
                "HEALTHY": 0,
                "CLIP_SATURATED": 1,
                "ENTROPY_EXPLODING": 2,
                "ENTROPY_COLLAPSING": 3,
            }
            worst_entropy_health = "HEALTHY"
            if replay_buffer is not None:
                replay_buffer.prune_stale(round_idx)
            round_health_reasons: list[str] = []
            health_severity = {
                "CONTINUE": 0,
                "THROTTLE_ROLLOUTS": 1,
                "SYNC_WEIGHTS_NOW": 2,
                "ROLLBACK": 3,
            }
            worst_health_action = "CONTINUE"
            skipped_unhealthy = 0
            trained_tokens = 0
            optimizer_steps = 0
            dropped_stale = 0
            kernel_backend = "torch_chunked"

            if curriculum is not None:
                eff_bs = (
                    int(curriculum_batch_size)
                    if curriculum_batch_size is not None and curriculum_batch_size > 0
                    else len(active_tasks)
                )
                sampled_ctasks = curriculum.sample_batch(eff_bs)
                round_tasks = [
                    task_registry[ct.task_id]
                    for ct in sampled_ctasks
                    if ct.task_id in task_registry
                ] or active_tasks
            else:
                round_tasks = active_tasks

            for task in round_tasks:
                group_samples: list[FrontierRolloutSample] = []
                group_rewards: list[float] = []
                for rollout_idx in range(self.config.rollout_group_size):
                    sandbox = ClientMatterSandbox(
                        task,
                        judge=self.judge,
                        reward_config=self.reward_config,
                    )
                    if self.rollout_fn is not None:
                        sample = self.rollout_fn(
                            model, tokenizer, sandbox, round_idx, rollout_idx
                        )
                    else:
                        sample = self._default_rollout_episode(
                            model, tokenizer, sandbox
                        )
                    if (
                        max_policy_lag_rounds is not None
                        and sample.policy_version is not None
                        and (round_idx - int(sample.policy_version))
                        > int(max_policy_lag_rounds)
                    ):
                        dropped_stale += 1
                        continue
                    reward, crit_rate, grp_rate, all_ok = self._grade_sample(
                        sandbox, sample
                    )
                    group_samples.append(sample)
                    group_rewards.append(reward)
                    round_rewards.append(reward)
                    round_domain_rewards.setdefault(task.domain, []).append(reward)
                    round_crit.append(crit_rate)
                    round_grp.append(grp_rate)
                    round_all_pass.append(1.0 if all_ok else 0.0)
                    if curriculum is not None and task.matter_id in task_registry:
                        curriculum.record_outcome(
                            task.matter_id,
                            passed=bool(all_ok or reward >= 0.75),
                            reward=reward,
                        )

                if len(group_samples) < 2:
                    skipped_groups += 1
                    continue

                if overlong_cfg.enabled:
                    resp_lens = [
                        sum(1 for m in s.response_mask[1:] if m > 0)
                        for s in group_samples
                    ]
                    ov = apply_dapo_overlong_shaping(
                        group_rewards,
                        resp_lens,
                        max_length=overlong_cfg.max_length,
                        cache_length=overlong_cfg.cache_length,
                        max_penalty=overlong_cfg.max_penalty,
                    )
                    group_rewards = [float(r) for r in ov["shaped_rewards"]]
                    round_overlong_penalties.append(float(ov["mean_penalty"]))

                if constraint_controller is not None:
                    c_res = constraint_controller.step(
                        group_rewards,
                        [s.constraint_costs for s in group_samples],
                        update_duals=True,
                    )
                    group_rewards = list(c_res.penalized_rewards)
                    round_feasible_fracs.append(float(c_res.feasible_fraction))

                if replay_buffer is not None:
                    for s_item, r_item in zip(
                        group_samples, group_rewards, strict=True
                    ):
                        pv = (
                            int(s_item.policy_version)
                            if s_item.policy_version is not None
                            else round_idx
                        )
                        replay_buffer.add(
                            task.matter_id,
                            s_item,
                            r_item,
                            policy_version=pv,
                        )

                if not has_reward_variance(
                    group_rewards, min_spread=dyn_cfg.min_reward_spread
                ) and (
                    dyn_cfg.enable_dynamic_sampling or dyn_cfg.enable_verified_replay
                ):

                    def _resample_one(
                        attempt_idx: int,
                        _task: ClientMatterTask = task,
                        _round_idx: int = round_idx,
                        _round_rewards: list[float] = round_rewards,
                        _round_crit: list[float] = round_crit,
                        _round_grp: list[float] = round_grp,
                        _round_all_pass: list[float] = round_all_pass,
                    ) -> tuple[FrontierRolloutSample, float]:
                        sb_extra = ClientMatterSandbox(
                            _task,
                            judge=self.judge,
                            reward_config=self.reward_config,
                        )
                        ro_id = self.config.rollout_group_size + attempt_idx
                        if self.rollout_fn is not None:
                            s_ex = self.rollout_fn(
                                model, tokenizer, sb_extra, _round_idx, ro_id
                            )
                        else:
                            s_ex = self._default_rollout_episode(
                                model, tokenizer, sb_extra
                            )
                        r_ex, c_ex, g_ex, ok_ex = self._grade_sample(sb_extra, s_ex)
                        if overlong_cfg.enabled:
                            l_ex = sum(1 for m in s_ex.response_mask[1:] if m > 0)
                            ov_ex = apply_dapo_overlong_shaping(
                                [r_ex],
                                [l_ex],
                                max_length=overlong_cfg.max_length,
                                cache_length=overlong_cfg.cache_length,
                                max_penalty=overlong_cfg.max_penalty,
                            )
                            r_ex = float(ov_ex["shaped_rewards"][0])
                        _round_rewards.append(r_ex)
                        _round_crit.append(c_ex)
                        _round_grp.append(g_ex)
                        _round_all_pass.append(1.0 if ok_ex else 0.0)
                        if replay_buffer is not None:
                            pv_ex = (
                                int(s_ex.policy_version)
                                if s_ex.policy_version is not None
                                else _round_idx
                            )
                            replay_buffer.add(
                                _task.matter_id,
                                s_ex,
                                r_ex,
                                policy_version=pv_ex,
                                criteria_pass_rate=c_ex,
                                issue_group_pass_rate=g_ex,
                                all_passed=ok_ex,
                            )
                        return s_ex, r_ex

                    rescue = rescue_zero_variance_group(
                        task.matter_id,
                        group_samples,
                        group_rewards,
                        config=dyn_cfg,
                        current_round=round_idx,
                        resample_fn=_resample_one,
                        replay_buffer=replay_buffer,
                    )
                    if rescue.has_variance:
                        group_samples = rescue.samples
                        group_rewards = rescue.rewards
                        if rescue.rescue_mode == "dynamic_resample":
                            round_rescued_dynamic += 1
                        elif rescue.rescue_mode == "verified_replay":
                            round_rescued_replay += 1

                if (
                    reasoning_target_budget is not None
                    and float(reasoning_target_budget) > 0.0
                ):
                    from stateset_agents.training.reasoning_and_speculative import (
                        evaluate_reasoning_budget,
                    )

                    sample_think_lens = [
                        float(sum(1 for m in s.response_mask if float(m) > 0.0))
                        for s in group_samples
                    ]
                    rb_rep = evaluate_reasoning_budget(
                        sample_think_lens,
                        rewards=group_rewards,
                        default_budget=float(reasoning_target_budget),
                        efficiency_bonus_weight=float(reasoning_efficiency_weight),
                    )
                    round_budget_utils.append(float(rb_rep.mean_utilization))
                    round_rec_budgets.append(float(rb_rep.recommended_budget))
                    if budget_severity.get(rb_rep.verdict, 0) > budget_severity.get(
                        worst_budget_verdict, 0
                    ):
                        worst_budget_verdict = rb_rep.verdict
                    group_rewards = list(rb_rep.shaped_rewards)

                if kv_cache_budget_gb is not None and float(kv_cache_budget_gb) > 0.0:
                    from stateset_agents.training.kv_and_multi_agent import (
                        schedule_kv_cache_rollouts,
                    )

                    prompt_lens = [
                        float(sum(1 for m in s.response_mask if float(m) <= 0.0))
                        for s in group_samples
                    ]
                    comp_lens = [
                        float(sum(1 for m in s.response_mask if float(m) > 0.0))
                        for s in group_samples
                    ]
                    kv_rep = schedule_kv_cache_rollouts(
                        prompt_lens,
                        comp_lens,
                        prefix_group_ids=[0] * len(group_samples),
                        kv_bytes_per_token=float(kv_bytes_per_token),
                        kv_budget_gb=float(kv_cache_budget_gb),
                    )
                    round_kv_utils.append(float(kv_rep.effective_utilization))
                    round_kv_sharing.append(float(kv_rep.prefix_sharing_ratio))
                    if kv_severity.get(kv_rep.verdict, 0) > kv_severity.get(
                        worst_kv_verdict, 0
                    ):
                        worst_kv_verdict = kv_rep.verdict

                if (
                    context_budget_tokens is not None
                    and float(context_budget_tokens) > 0.0
                ):
                    from stateset_agents.training.context_and_lora_plasticity import (
                        plan_context_compaction,
                    )

                    turn_tok_counts = [float(len(s.input_ids)) for s in group_samples]
                    ctx_rep = plan_context_compaction(
                        turn_tok_counts,
                        turn_reward_signals=group_rewards,
                        context_budget_tokens=float(context_budget_tokens),
                    )
                    round_ctx_compressions.append(float(ctx_rep.compression_ratio))
                    if ctx_severity.get(ctx_rep.verdict, 0) > ctx_severity.get(
                        worst_ctx_verdict, 0
                    ):
                        worst_ctx_verdict = ctx_rep.verdict

                if (
                    reward_hacking_max_length_corr is not None
                    and float(reward_hacking_max_length_corr) > 0.0
                ):
                    from stateset_agents.training.reward_hacking_and_tool_sla import (
                        audit_reward_hacking,
                    )

                    rh_resp_lens = [
                        float(sum(1 for m in s.response_mask if float(m) > 0.0))
                        for s in group_samples
                    ]
                    rh_rep = audit_reward_hacking(
                        group_rewards,
                        rh_resp_lens,
                        max_length_corr=float(reward_hacking_max_length_corr),
                    )
                    round_hacking_corrs.append(
                        max(
                            float(rh_rep.pearson_length_corr),
                            float(rh_rep.spearman_length_corr),
                        )
                    )
                    if hacking_severity.get(rh_rep.verdict, 0) > hacking_severity.get(
                        worst_hacking_verdict, 0
                    ):
                        worst_hacking_verdict = rh_rep.verdict

                if tool_sla_p95_ms is not None and float(tool_sla_p95_ms) > 0.0:
                    for s in group_samples:
                        round_tool_latencies.append(float(len(s.input_ids)) * 5.0)
                        round_tool_successes.append(
                            1.0 if float(s.reward or 0.0) > 0.0 else 0.0
                        )

                if (
                    diversity_dup_sim_threshold is not None
                    and float(diversity_dup_sim_threshold) > 0.0
                    and len(group_samples) >= 2
                ):
                    from stateset_agents.training.diversity_and_curriculum import (
                        audit_trajectory_diversity,
                    )

                    bow_dim = 16
                    embs: list[list[float]] = []
                    for s in group_samples:
                        vec = [0.0] * bow_dim
                        for tid in s.input_ids:
                            vec[int(tid) % bow_dim] += 1.0
                        embs.append(vec)
                    div_rep = audit_trajectory_diversity(
                        embs,
                        trajectory_rewards=group_rewards,
                        dup_sim_threshold=float(diversity_dup_sim_threshold),
                    )
                    round_div_ratios.append(float(div_rep.effective_unique_ratio))
                    if div_severity.get(div_rep.verdict, 0) > div_severity.get(
                        worst_div_verdict, 0
                    ):
                        worst_div_verdict = div_rep.verdict

                if (
                    curriculum_mastery_threshold is not None
                    and float(curriculum_mastery_threshold) > 0.0
                    and group_rewards
                ):
                    round_task_pass_rates.append(
                        sum(1.0 for r in group_rewards if float(r) >= 0.5)
                        / float(len(group_rewards))
                    )

                (
                    advantages,
                    token_adv_2d,
                    grp_anchors,
                    grp_shared_frac,
                    has_signal,
                ) = _compute_group_turn_credit(
                    group_samples,
                    group_rewards,
                    objective=self.config.objective,
                    turn_credit_mode=resolved_credit_mode,
                    step_credit_weight=float(step_credit_weight),
                    credit_gamma=float(credit_gamma),
                )
                round_anchor_groups += grp_anchors
                if cvar_enabled:
                    from stateset_agents.training.risk_and_tts import (
                        compute_cvar_advantages,
                    )

                    cvar_res = compute_cvar_advantages(
                        group_rewards,
                        [len(group_rewards)],
                        alpha=float(cvar_alpha),
                        risk_weight=float(cvar_risk_weight),
                        normalize_std=(
                            self.config.objective not in {"dr_cispo", "dr_grpo"}
                        ),
                    )
                    round_cvar_tails.append(float(cvar_res.mean_cvar))
                    if token_adv_2d is None:
                        advantages = list(cvar_res.advantages)
                        if any(abs(a) >= 1e-8 for a in advantages):
                            has_signal = True
                if resolved_credit_mode != "none":
                    round_shared_fracs.append(grp_shared_frac)
                prm_step_rows = [
                    [min(max(float(v), 0.0), 1.0) for v in s.turn_process_rewards]
                    for s in group_samples
                    if len(s.turn_process_rewards) >= 2
                ]
                if prm_step_rows:
                    from stateset_agents.training.prm_and_mismatch import score_prm_beam

                    prm_res = score_prm_beam(
                        prm_step_rows,
                        aggregation="product",
                        prune_threshold=0.25,
                    )
                    round_prm_savings.append(float(prm_res.compute_savings_fraction))
                if resolved_pref_mode != "none" and len(group_samples) >= 2:
                    from stateset_agents.training.preference_alignment import (
                        build_preference_pairs_from_rollouts,
                        compute_preference_batch,
                    )

                    mined_pairs = build_preference_pairs_from_rollouts(
                        group_rewards, min_margin=0.05, max_pairs=4
                    )
                    if mined_pairs:
                        seq_lps: list[float] = []
                        seq_lens: list[float] = []
                        for s_item in group_samples:
                            m_shift = s_item.response_mask[1:]
                            lp_s = sum(
                                float(lp_v)
                                for lp_v, mv in zip(
                                    s_item.old_logprobs, m_shift, strict=False
                                )
                                if mv > 0
                            )
                            ln_s = max(1, sum(1 for mv in m_shift if mv > 0))
                            seq_lps.append(lp_s)
                            seq_lens.append(float(ln_s))
                        pref_res = compute_preference_batch(
                            [seq_lps[p.chosen_index] for p in mined_pairs],
                            [seq_lps[p.rejected_index] for p in mined_pairs],
                            chosen_lengths=[
                                seq_lens[p.chosen_index] for p in mined_pairs
                            ],
                            rejected_lengths=[
                                seq_lens[p.rejected_index] for p in mined_pairs
                            ],
                            method=resolved_pref_mode,
                            beta=float(preference_beta),
                            gamma=float(preference_gamma),
                        )
                        round_pref_accs.append(pref_res.accuracy)
                        round_pref_margins.append(pref_res.mean_margin)
                        if float(preference_coef) > 0.0 and token_adv_2d is None:
                            n_p = float(len(mined_pairs))
                            p_scale = float(preference_coef) / n_p
                            for p_idx, pair in enumerate(mined_pairs):
                                # Negative grad_chosen means increase chosen logp -> positive advantage
                                advantages[pair.chosen_index] -= (
                                    p_scale * pref_res.grad_chosen[p_idx]
                                )
                                advantages[pair.rejected_index] -= (
                                    p_scale * pref_res.grad_rejected[p_idx]
                                )
                            if any(abs(a) >= 1e-8 for a in advantages):
                                has_signal = True
                group_opd_active = float(opd_coef) > 0.0 and (
                    teacher_model is not None
                    or all(s.teacher_logprobs is not None for s in group_samples)
                )
                group_sdpo_active = float(sdpo_coef) > 0.0 and all(
                    s.hindsight_input_ids is not None
                    and s.hindsight_response_mask is not None
                    for s in group_samples
                )
                if not has_signal and not group_opd_active and not group_sdpo_active:
                    skipped_groups += 1
                    continue

                if (
                    async_staleness_half_life is not None
                    and float(async_staleness_half_life) > 0.0
                ):
                    from stateset_agents.training.async_and_moe import (
                        apply_async_staleness_decay,
                    )

                    sample_lags = [
                        float(
                            max(0, round_idx - int(s.policy_version))
                            if s.policy_version is not None
                            else 0
                        )
                        for s in group_samples
                    ]
                    st_rep = apply_async_staleness_decay(
                        sample_lags,
                        advantages,
                        half_life=float(async_staleness_half_life),
                        max_lag=float(max(0, int(async_staleness_max_lag))),
                    )
                    round_staleness_weights.append(float(st_rep.mean_weight))
                    round_staleness_dropped += int(st_rep.dropped_count)
                    if staleness_severity.get(
                        st_rep.verdict, 0
                    ) > staleness_severity.get(worst_staleness_verdict, 0):
                        worst_staleness_verdict = st_rep.verdict
                    if token_adv_2d is None:
                        advantages = list(st_rep.weighted_advantages)
                    else:
                        token_adv_2d = [
                            [float(v) * float(w) for v in row]
                            for row, w in zip(
                                token_adv_2d, st_rep.staleness_weights, strict=False
                            )
                        ]
                    if st_rep.retained_count == 0:
                        skipped_groups += 1
                        continue

                retained_groups += 1
                group_lag = max(
                    (
                        max(0, round_idx - int(s.policy_version))
                        for s in group_samples
                        if s.policy_version is not None
                    ),
                    default=0,
                )
                eff_max_lag = (
                    int(max_policy_lag_rounds)
                    if max_policy_lag_rounds is not None
                    else 2
                )
                for _epoch in range(self.update_epochs):
                    step_stats = self._rl_step(
                        model,
                        optimizer,
                        group_samples,
                        advantages,
                        policy_lag=group_lag,
                        rollout_health_guard=rollout_health_guard,
                        health_max_kl=health_max_kl,
                        health_min_ess_ratio=health_min_ess_ratio,
                        health_max_policy_lag=eff_max_lag,
                        token_advantages=token_adv_2d,
                        opd_coef=float(opd_coef),
                        opd_rl_coef=float(opd_rl_coef),
                        opd_adv_clip=float(opd_adv_clip),
                        teacher_model=teacher_model,
                        sdpo_coef=float(sdpo_coef),
                        sdpo_rl_coef=float(sdpo_rl_coef),
                        sdpo_adv_clip=float(sdpo_adv_clip),
                        entropy_floor=float(entropy_floor),
                        entropy_ceiling=float(entropy_ceiling),
                        rollout_mismatch_warn_gap=rollout_mismatch_warn_gap,
                        rollout_mismatch_tis_cap=float(rollout_mismatch_tis_cap),
                    )
                    losses.append(float(step_stats["loss"]))
                    pg_losses.append(float(step_stats["pg_loss"]))
                    clip_fracs.append(float(step_stats["clip_fraction"]))
                    ratios.append(float(step_stats["mean_ratio"]))
                    max_ratios.append(float(step_stats["max_ratio"]))
                    approx_kls.append(float(step_stats["approx_kl"]))
                    kl_k3s.append(float(step_stats["kl_k3"]))
                    ess_ratios.append(float(step_stats["ess_ratio"]))
                    round_entropies.append(
                        float(step_stats.get("mean_policy_entropy", 0.0))
                    )
                    mm_v = str(step_stats.get("rollout_mismatch_verdict", "ALIGNED"))
                    if mismatch_severity.get(mm_v, 0) > mismatch_severity.get(
                        worst_mismatch_verdict, 0
                    ):
                        worst_mismatch_verdict = mm_v
                    if rollout_mismatch_warn_gap is not None:
                        round_mismatch_gaps.append(
                            float(step_stats.get("rollout_mismatch_p95_gap", 0.0))
                        )
                    eh = str(step_stats.get("entropy_health", "HEALTHY"))
                    if entropy_severity.get(eh, 0) > entropy_severity.get(
                        worst_entropy_health, 0
                    ):
                        worst_entropy_health = eh
                    if int(step_stats.get("opd_active_tokens", 0)) > 0:
                        round_opd_kls.append(
                            float(step_stats.get("opd_reverse_kl", 0.0))
                        )
                        round_opd_gaps.append(
                            float(step_stats.get("opd_mean_logprob_gap", 0.0))
                        )
                        round_opd_tokens += int(step_stats.get("opd_active_tokens", 0))
                    if int(step_stats.get("sdpo_active_tokens", 0)) > 0:
                        round_sdpo_kls.append(
                            float(step_stats.get("sdpo_reverse_kl", 0.0))
                        )
                        round_sdpo_tokens += int(
                            step_stats.get("sdpo_active_tokens", 0)
                        )
                    act = str(step_stats.get("health_action", "CONTINUE"))
                    if health_severity.get(act, 0) > health_severity.get(
                        worst_health_action, 0
                    ):
                        worst_health_action = act
                    for rsn in step_stats.get("health_reasons") or []:
                        if rsn not in round_health_reasons:
                            round_health_reasons.append(str(rsn))
                    if step_stats.get("step_skipped_by_health_guard"):
                        skipped_unhealthy += 1
                    else:
                        trained_tokens += int(step_stats["trained_tokens"])
                        optimizer_steps += 1
                        global_step += 1
                    kernel_backend = str(step_stats["kernel_backend"])

            synth_count = 0
            frontier_frac: float | None = None
            if curriculum is not None:
                if curriculum_synthesize_self_play:
                    created = curriculum.synthesize_harder_variants(max_new=2)
                    for variant in created:
                        parent = task_registry.get(variant.parent_task_id)
                        if parent is not None and variant.task_id not in task_registry:
                            task_registry[variant.task_id] = ClientMatterTask(
                                matter_id=variant.task_id,
                                title=f"{parent.title} [Self-Play L{variant.difficulty}]",
                                instruction=variant.prompt,
                                documents=parent.documents,
                                criteria=parent.criteria,
                                max_steps=max(4, parent.max_steps - 1),
                                domain=parent.domain,
                            )
                            synth_count += 1
                c_stats = curriculum.stats()
                frontier_frac = float(c_stats["frontier_fraction"])

            n_ep = max(len(round_rewards), 1)
            n_opt = max(len(losses), 1)
            round_kl_k3 = sum(kl_k3s) / len(kl_k3s) if kl_k3s else 0.0
            if kl_controller is not None:
                kl_controller.update(round_kl_k3)
            round_mix_weights: dict[str, float] = {}
            if domain_mix_controller is not None:
                dom_means = {
                    dom: sum(vals) / float(len(vals))
                    for dom, vals in round_domain_rewards.items()
                    if vals
                }
                updated_mix = domain_mix_controller.update(dom_means)
                round_mix_weights = {
                    dom: round(val, 6) for dom, val in updated_mix.items()
                }
            round_promo_verdict = "HOLD"
            if promotion_baseline_scores is not None and round_rewards:
                from stateset_agents.training.arena_promotion import (
                    evaluate_promotion_gate,
                )

                promo_res = evaluate_promotion_gate(
                    round_rewards, promotion_baseline_scores
                )
                round_promo_verdict = str(promo_res["verdict"])

            round_lora_verdict = "PLASTICITY_HEALTHY"
            round_lora_forgetting_risk = 0.0
            if (
                lora_max_forgetting_drift is not None
                and float(lora_max_forgetting_drift) > 0.0
                and initial_2d_snapshots
            ):
                from stateset_agents.training.context_and_lora_plasticity import (
                    audit_lora_plasticity,
                )

                sv_rows: list[list[float]] = []
                dn_vals: list[float] = []
                bn_vals: list[float] = []
                max_sv_cols = 8
                for param_ref, init_w in initial_2d_snapshots:
                    delta_w = param_ref.detach().float() - init_w
                    sv = torch.linalg.svdvals(delta_w).detach().cpu().tolist()
                    sv_padded = [float(x) for x in sv[:max_sv_cols]]
                    if len(sv_padded) < max_sv_cols:
                        sv_padded.extend([0.0] * (max_sv_cols - len(sv_padded)))
                    sv_rows.append(sv_padded)
                    dn_vals.append(float(torch.linalg.norm(delta_w).item()))
                    bn_vals.append(max(float(torch.linalg.norm(init_w).item()), 1e-6))
                lora_rep = audit_lora_plasticity(
                    sv_rows,
                    delta_norms=dn_vals,
                    base_norms=bn_vals,
                    nominal_ranks=[float(max_sv_cols)] * len(sv_rows),
                    max_forgetting_drift=float(lora_max_forgetting_drift),
                )
                round_lora_verdict = lora_rep.verdict
                round_lora_forgetting_risk = float(lora_rep.forgetting_risk_score)

            round_tool_sla_verdict = "SLA_HEALTHY"
            if (
                tool_sla_p95_ms is not None
                and float(tool_sla_p95_ms) > 0.0
                and round_tool_latencies
            ):
                from stateset_agents.training.reward_hacking_and_tool_sla import (
                    route_tool_sla_budget,
                )

                sla_rep = route_tool_sla_budget(
                    [round_tool_latencies],
                    tool_success_flags=[round_tool_successes],
                    sla_p95_ms=float(tool_sla_p95_ms),
                )
                round_tool_sla_verdict = sla_rep.verdict

            round_cur_frontier_verdict = "FRONTIER_OPTIMAL"
            if (
                curriculum_mastery_threshold is not None
                and float(curriculum_mastery_threshold) > 0.0
                and round_task_pass_rates
            ):
                from stateset_agents.training.diversity_and_curriculum import (
                    schedule_curriculum_frontier,
                )

                cf_rep = schedule_curriculum_frontier(
                    round_task_pass_rates,
                    mastery_threshold=float(curriculum_mastery_threshold),
                )
                round_cur_frontier_verdict = cf_rep.verdict
            round_ckpt_path: str | None = None
            synced_adapter_name: str | None = None
            summary = FrontierRLRoundSummary(
                round_index=round_idx,
                episodes=len(round_rewards),
                retained_groups=retained_groups,
                skipped_constant_groups=skipped_groups,
                mean_reward=sum(round_rewards) / n_ep,
                criteria_pass_rate=sum(round_crit) / n_ep,
                issue_group_pass_rate=sum(round_grp) / n_ep,
                all_pass_rate=sum(round_all_pass) / n_ep,
                loss=sum(losses) / n_opt if losses else 0.0,
                pg_loss=sum(pg_losses) / n_opt if pg_losses else 0.0,
                clip_fraction=sum(clip_fracs) / n_opt if clip_fracs else 0.0,
                mean_ratio=sum(ratios) / n_opt if ratios else 1.0,
                max_ratio=max(max_ratios) if max_ratios else 1.0,
                approx_kl=sum(approx_kls) / n_opt if approx_kls else 0.0,
                trained_tokens=trained_tokens,
                optimizer_steps=optimizer_steps,
                kernel_backend=kernel_backend,
                dropped_stale_samples=dropped_stale,
                ess_ratio=sum(ess_ratios) / len(ess_ratios) if ess_ratios else 1.0,
                kl_k3=round_kl_k3,
                health_action=worst_health_action,
                health_reasons=round_health_reasons,
                skipped_unhealthy_steps=skipped_unhealthy,
                turn_credit_mode=resolved_credit_mode,
                anchor_group_count=round_anchor_groups,
                shared_step_fraction=(
                    round(sum(round_shared_fracs) / len(round_shared_fracs), 6)
                    if round_shared_fracs
                    else 0.0
                ),
                curriculum_frontier_fraction=frontier_frac,
                curriculum_synthesized_variants=synth_count,
                opd_reverse_kl=(
                    round(sum(round_opd_kls) / len(round_opd_kls), 6)
                    if round_opd_kls
                    else 0.0
                ),
                opd_mean_logprob_gap=(
                    round(sum(round_opd_gaps) / len(round_opd_gaps), 6)
                    if round_opd_gaps
                    else 0.0
                ),
                opd_active_tokens=round_opd_tokens,
                sdpo_reverse_kl=(
                    round(sum(round_sdpo_kls) / len(round_sdpo_kls), 6)
                    if round_sdpo_kls
                    else 0.0
                ),
                sdpo_active_tokens=round_sdpo_tokens,
                rescued_groups_dynamic=round_rescued_dynamic,
                rescued_groups_replay=round_rescued_replay,
                replay_buffer_size=(
                    replay_buffer.size() if replay_buffer is not None else 0
                ),
                mean_overlong_penalty=(
                    round(
                        sum(round_overlong_penalties) / len(round_overlong_penalties), 6
                    )
                    if round_overlong_penalties
                    else 0.0
                ),
                mean_policy_entropy=(
                    round(sum(round_entropies) / len(round_entropies), 6)
                    if round_entropies
                    else 0.0
                ),
                entropy_health=worst_entropy_health,
                constraint_feasible_fraction=(
                    round(sum(round_feasible_fracs) / len(round_feasible_fracs), 6)
                    if round_feasible_fracs
                    else 1.0
                ),
                max_dual_lambda=(
                    round(constraint_controller.max_lambda(), 6)
                    if constraint_controller is not None
                    else 0.0
                ),
                dual_lambdas=(
                    {k: round(v, 6) for k, v in constraint_controller.lambdas.items()}
                    if constraint_controller is not None
                    else {}
                ),
                cvar_tail_reward=(
                    round(sum(round_cvar_tails) / len(round_cvar_tails), 6)
                    if round_cvar_tails
                    else 0.0
                ),
                adaptive_kl_coef=(
                    round(kl_controller.kl_coef, 6)
                    if kl_controller is not None
                    else round(float(self.config.kl_coef), 6)
                ),
                promotion_verdict=round_promo_verdict,
                domain_mix_weights=round_mix_weights,
                preference_accuracy=(
                    round(sum(round_pref_accs) / len(round_pref_accs), 6)
                    if round_pref_accs
                    else 0.0
                ),
                preference_margin=(
                    round(sum(round_pref_margins) / len(round_pref_margins), 6)
                    if round_pref_margins
                    else 0.0
                ),
                prm_prune_savings=(
                    round(sum(round_prm_savings) / len(round_prm_savings), 6)
                    if round_prm_savings
                    else 0.0
                ),
                rollout_mismatch_verdict=worst_mismatch_verdict,
                rollout_mismatch_p95_gap=(
                    round(max(round_mismatch_gaps), 6) if round_mismatch_gaps else 0.0
                ),
                async_staleness_verdict=worst_staleness_verdict,
                async_staleness_mean_weight=(
                    round(
                        sum(round_staleness_weights) / len(round_staleness_weights), 6
                    )
                    if round_staleness_weights
                    else 1.0
                ),
                async_staleness_dropped=round_staleness_dropped,
                reasoning_budget_verdict=worst_budget_verdict,
                reasoning_budget_utilization=(
                    round(sum(round_budget_utils) / len(round_budget_utils), 6)
                    if round_budget_utils
                    else 0.0
                ),
                reasoning_recommended_budget=(
                    round(sum(round_rec_budgets) / len(round_rec_budgets), 2)
                    if round_rec_budgets
                    else 0.0
                ),
                kv_cache_verdict=worst_kv_verdict,
                kv_cache_utilization=(
                    round(max(round_kv_utils), 6) if round_kv_utils else 0.0
                ),
                kv_prefix_sharing_ratio=(
                    round(sum(round_kv_sharing) / len(round_kv_sharing), 6)
                    if round_kv_sharing
                    else 0.0
                ),
                context_compaction_verdict=worst_ctx_verdict,
                context_compression_ratio=(
                    round(sum(round_ctx_compressions) / len(round_ctx_compressions), 6)
                    if round_ctx_compressions
                    else 0.0
                ),
                lora_plasticity_verdict=round_lora_verdict,
                lora_forgetting_risk=round(round_lora_forgetting_risk, 6),
                reward_hacking_verdict=worst_hacking_verdict,
                reward_hacking_length_corr=(
                    round(max(round_hacking_corrs), 6) if round_hacking_corrs else 0.0
                ),
                tool_sla_verdict=round_tool_sla_verdict,
                diversity_verdict=worst_div_verdict,
                diversity_effective_ratio=(
                    round(sum(round_div_ratios) / len(round_div_ratios), 6)
                    if round_div_ratios
                    else 1.0
                ),
                curriculum_frontier_verdict=round_cur_frontier_verdict,
            )
            round_summaries.append(summary)

            if checkpoint_every_round or vllm_sync_client is not None:
                round_dir = self._save_resume_checkpoint(
                    model,
                    optimizer,
                    out_root / "checkpoints" / f"round_{round_idx:04d}",
                    completed_round=round_idx,
                    global_step=global_step,
                    round_summaries=round_summaries,
                    vllm_sync_history=vllm_sync_history,
                )
                round_ckpt_path = str(round_dir)
                summary.checkpoint_path = round_ckpt_path
                if vllm_sync_client is not None:
                    adapter_tag = f"{self.config.spec.key}-r{round_idx:04d}"
                    sync_event = vllm_sync_client.sync_adapter(
                        adapter_name=adapter_tag,
                        adapter_path=round_dir / "lora_adapter",
                    )
                    synced_adapter_name = adapter_tag
                    summary.vllm_synced_adapter = synced_adapter_name
                    vllm_sync_history.append(sync_event)
                    # Refresh persisted training_state with sync record
                    _atomic_write_json(
                        round_dir / "training_state.json",
                        {
                            "schema_version": 1,
                            "config_sha256": self._config_fingerprint(),
                            "model_key": self.config.spec.key,
                            "completed_round": int(round_idx),
                            "next_round": int(round_idx) + 1,
                            "global_step": int(global_step),
                            "seed": int(self.config.seed),
                            "adapter_dir": str(round_dir / "lora_adapter"),
                            "rounds": [r.to_dict() for r in round_summaries],
                            "vllm_sync_history": list(vllm_sync_history),
                        },
                    )
                _atomic_write_json(
                    out_root / "latest_checkpoint.json",
                    {
                        "checkpoint_dir": round_ckpt_path,
                        "completed_round": int(round_idx),
                        "global_step": int(global_step),
                        "vllm_synced_adapter": synced_adapter_name,
                    },
                )

        ckpt_dir = self._save_checkpoint(model, out_root / "lora_adapter")
        metrics_path = _atomic_write_json(
            out_root / "frontier_rl_metrics.json",
            [r.to_dict() for r in round_summaries],
        )
        result = FrontierRLResult(
            model_key=self.config.spec.key,
            model_id=self.model_path_override or self.config.spec.model_id,
            backend=self.config.resolved_backend,
            objective=self.config.objective,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            learning_rate=self.config.learning_rate,
            rollout_group_size=self.config.rollout_group_size,
            trainable_params=int(lora_info.get("trainable_params", 0)),
            total_params=int(lora_info.get("total_params", 0)),
            matched_module_count=int(lora_info.get("matched_module_count", 0)),
            checkpoint_dir=str(ckpt_dir),
            metrics_path=str(metrics_path),
            rounds=round_summaries,
            resumed_from=resumed_path_str,
            vllm_sync_history=vllm_sync_history,
        )
        _atomic_write_json(out_root / "frontier_rl_summary.json", result.to_dict())
        return result


def _validate_vllm_root_url(base_url: str) -> str:
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ValueError(
            f"Invalid vLLM endpoint base_url {base_url!r}; expected https:// or http://localhost"
        )
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(
            f"Plaintext http:// vLLM endpoint {base_url!r} is only allowed for localhost; use https://"
        )
    root = base_url.strip().rstrip("/")
    if root.endswith("/chat/completions"):
        root = root[: -len("/chat/completions")].rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")].rstrip("/")
    return root


def _validate_vllm_url(base_url: str) -> str:
    root = _validate_vllm_root_url(base_url)
    return f"{root}/v1/chat/completions"


class VLLMLoRASyncClient:
    """Live disaggregated LoRA weight hot-swap client for vLLM rollout servers.

    Calls vLLM's dynamic LoRA endpoints (``POST /v1/load_lora_adapter`` and
    ``POST /v1/unload_lora_adapter``) after each RL round so rollout workers
    sample from the latest updated policy weights with zero server restart.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "VLLM_API_KEY",
        timeout_seconds: float = 30.0,
        unload_previous: bool = True,
        max_retries: int = 2,
        transport_fn: (
            Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]
            | None
        ) = None,
    ) -> None:
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be > 0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.root_url = _validate_vllm_root_url(base_url)
        self.api_key = (
            api_key if api_key is not None else os.environ.get(api_key_env, "")
        ).strip()
        self.timeout_seconds = float(timeout_seconds)
        self.unload_previous = bool(unload_previous)
        self.max_retries = int(max_retries)
        self._transport_fn = transport_fn
        self.active_adapter: str | None = None
        self.sync_events: list[dict[str, Any]] = []

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.root_url}{path}"
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        req_timeout = float(self.timeout_seconds)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._transport_fn is not None:
                    return dict(
                        self._transport_fn(endpoint, headers, payload, req_timeout)
                    )
                import httpx

                with httpx.Client(timeout=req_timeout) as client:
                    resp = client.post(
                        endpoint, headers=headers, json=payload, timeout=req_timeout
                    )
                    resp.raise_for_status()
                    if resp.content:
                        try:
                            data = resp.json()
                            return data if isinstance(data, dict) else {"result": data}
                        except ValueError:
                            return {"text": resp.text}
                    return {"status": "ok"}
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
        assert last_exc is not None
        raise last_exc

    def health_check(self) -> dict[str, Any]:
        """Probe the disaggregated vLLM worker's ``/health`` endpoint."""
        endpoint = f"{self.root_url}/health"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        req_timeout = float(self.timeout_seconds)
        if self._transport_fn is not None:
            return dict(self._transport_fn(endpoint, headers, {}, req_timeout))
        import httpx

        with httpx.Client(timeout=req_timeout) as client:
            resp = client.get(endpoint, headers=headers, timeout=req_timeout)
            resp.raise_for_status()
            return {"ok": True, "status_code": resp.status_code, "endpoint": endpoint}

    def sync_adapter(
        self,
        *,
        adapter_name: str,
        adapter_path: str | Path,
        unload_previous: bool | None = None,
    ) -> dict[str, Any]:
        """Hot-load a fresh LoRA adapter into vLLM and optionally unload the previous one."""
        clean_name = adapter_name.strip()
        if not clean_name:
            raise ValueError("adapter_name must be non-empty")
        resolved_path = str(Path(adapter_path).resolve())
        previous = self.active_adapter

        load_resp = self._post(
            "/v1/load_lora_adapter",
            {"lora_name": clean_name, "lora_path": resolved_path},
        )
        should_unload = (
            self.unload_previous if unload_previous is None else bool(unload_previous)
        )
        unloaded: str | None = None
        if should_unload and previous and previous != clean_name:
            self._post("/v1/unload_lora_adapter", {"lora_name": previous})
            unloaded = previous

        self.active_adapter = clean_name
        event = {
            "version": len(self.sync_events) + 1,
            "adapter_name": clean_name,
            "adapter_path": resolved_path,
            "unloaded_previous": unloaded,
            "load_response": load_resp,
        }
        self.sync_events.append(event)
        return event


def create_vllm_rollout_fn(
    *,
    base_url: str,
    model: str,
    tokenizer: Any | None = None,
    api_key: str | None = None,
    api_key_env: str = "VLLM_API_KEY",
    temperature: float = 0.8,
    top_p: float = 1.0,
    max_tokens: int = 512,
    max_steps: int = 12,
    timeout_seconds: float = 60.0,
    active_model_fn: Callable[[], str] | None = None,
    transport_fn: (
        Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None
    ) = None,
) -> FrontierRolloutFn:
    """Create a disaggregated async vLLM rollout worker driving :class:`ClientMatterSandbox`.

    Queries a vLLM OpenAI-compatible ``/v1/chat/completions`` endpoint with
    ``logprobs=True`` across multi-turn StateSet Sandbox tool calls, returning
    per-token behavior ``old_logprobs`` for off-policy CISPO importance clipping.
    """
    endpoint = _validate_vllm_url(base_url)
    model_name = model.strip()
    if not model_name:
        raise ValueError("model must be non-empty")
    if max_tokens < 1 or max_steps < 1:
        raise ValueError("max_tokens and max_steps must be >= 1")
    if timeout_seconds <= 0.0:
        raise ValueError("timeout_seconds must be > 0")
    token = (
        api_key if api_key is not None else os.environ.get(api_key_env, "")
    ).strip()

    def _post(payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        req_timeout = float(timeout_seconds)
        if transport_fn is not None:
            return dict(transport_fn(endpoint, headers, payload, req_timeout))
        import httpx

        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                endpoint, headers=headers, json=payload, timeout=req_timeout
            )
            resp.raise_for_status()
            return dict(resp.json())

    def _encode_fallback(tok: Any, text: str) -> list[int]:
        if tok is not None and hasattr(tok, "encode"):
            ids = tok.encode(text)
            return [int(x) for x in ids] if ids else [1]
        data = text.encode("utf-8")
        return [int(b) for b in data] if data else [1]

    def _rollout(
        _model: Any,
        runner_tokenizer: Any,
        sandbox: ClientMatterSandbox,
        round_idx: int,
        rollout_idx: int,
    ) -> FrontierRolloutSample:
        del _model, round_idx, rollout_idx
        active_tok = tokenizer or runner_tokenizer
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _sandbox_system_prompt(sandbox)},
            {"role": "user", "content": sandbox.task.instruction},
        ]
        last_input_ids: list[int] = []
        last_mask: list[int] = []
        last_old_lp: list[float] = []
        assistant_texts: list[str] = []
        turn_token_spans: list[tuple[int, int]] = []
        turn_process_rewards: list[float] = []
        turn_state_hashes: list[int] = []

        for _ in range(int(max_steps)):
            if sandbox.completed or sandbox.execution_limit_reached:
                break
            anchor_hash = sandbox.state_fingerprint()
            prompt_ids = (
                _encode_chat_prompt(active_tok, messages)
                if active_tok is not None
                else _encode_fallback(
                    None,
                    "\n".join(f"{m['role']}: {m['content']}" for m in messages),
                )
            )
            if not prompt_ids:
                prompt_ids = [1]

            served_model = (
                active_model_fn().strip() if active_model_fn is not None else ""
            ) or model_name
            data = _post(
                {
                    "model": served_model,
                    "messages": messages,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "max_tokens": int(max_tokens),
                    "logprobs": True,
                }
            )
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                break
            choice = choices[0]
            msg = choice.get("message") or {}
            text = str(msg.get("content", "")) if isinstance(msg, dict) else ""

            lp_block = choice.get("logprobs") or {}
            lp_entries = (
                lp_block.get("content") if isinstance(lp_block, dict) else None
            ) or []
            comp_ids: list[int] = []
            comp_lps: list[float] = []
            for entry in lp_entries:
                if not isinstance(entry, dict):
                    continue
                lp_val = float(entry.get("logprob", 0.0))
                if "token_id" in entry and entry["token_id"] is not None:
                    comp_ids.append(int(entry["token_id"]))
                    comp_lps.append(lp_val)
                else:
                    tok_str = str(entry.get("token", ""))
                    sub_ids = _encode_fallback(active_tok, tok_str)
                    comp_ids.append(int(sub_ids[0]))
                    comp_lps.append(lp_val)

            if not comp_ids:
                comp_ids = _encode_fallback(active_tok, text)
                comp_lps = [-1.0] * len(comp_ids)

            full_ids = prompt_ids + comp_ids
            # Prompt token logprobs are masked out (response_mask == 0), so pad with 0.0
            prompt_pad = max(0, len(prompt_ids) - 1)
            old_lp = ([0.0] * prompt_pad + comp_lps)[-(len(full_ids) - 1) :]
            last_input_ids = full_ids
            last_mask = [0] * len(prompt_ids) + [1] * len(comp_ids)
            last_old_lp = old_lp
            turn_token_spans = [(max(0, len(prompt_ids) - 1), len(full_ids) - 1)]
            turn_state_hashes.append(anchor_hash)

            assistant_texts.append(text)
            messages.append({"role": "assistant", "content": text})
            calls = parse_tool_calls(ConversationTurn(role="assistant", content=text))
            if not calls:
                turn_process_rewards.append(0.0)
                break
            tool_outputs: list[str] = []
            step_reward = 0.0
            for call in calls:
                c_name = str(call["name"])
                c_args = dict(call.get("arguments") or {})
                res = sandbox.call_tool(c_name, c_args)
                step_reward += sandbox.score_tool_step(c_name, c_args, res)
                tool_outputs.append(json.dumps(res, ensure_ascii=False))
            turn_process_rewards.append(round(step_reward, 6))
            messages.append({"role": "user", "content": "\n".join(tool_outputs)})

        if not last_input_ids:
            last_input_ids = [1, 1]
            last_mask = [0, 1]
            last_old_lp = [-1.0]
        deliverable = sandbox.deliverable.strip() or (
            assistant_texts[-1].strip() if assistant_texts else ""
        )
        return FrontierRolloutSample(
            input_ids=last_input_ids,
            response_mask=last_mask,
            old_logprobs=last_old_lp,
            deliverable_text=deliverable,
            steps_taken=sandbox.steps_taken,
            turn_token_spans=turn_token_spans,
            turn_process_rewards=turn_process_rewards,
            turn_state_hashes=turn_state_hashes,
        )

    return _rollout


_RECOMMENDED_CLUSTER_NODES: dict[str, int] = {
    "muse-spark-open": 16,
    "nemotron-3.5-super-vl": 2,
    "beam-1.0": 8,
    "glm5.3": 8,
    "ergo-bf16": 32,
    "ergo": 32,
    "inkling-2-small": 0,
}


def export_frontier_rl_launch_bundle(
    config: FrontierRLConfig,
    output_dir: str | Path,
    *,
    num_nodes: int | None = None,
    gpus_per_node: int = 8,
    vllm_rollout_gpus: int = 8,
    rounds: int = 4,
    update_epochs: int = 2,
    tasks_file: str | None = None,
    judge_model: str | None = None,
    vllm_rollout_url: str | None = None,
    vllm_sync_url: str | None = None,
    checkpoint_every_round: bool = True,
) -> dict[str, Any]:
    """Export cluster-ready FSDP2+vLLM or Tinker launch files for a frontier RL run."""
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be >= 1")
    if rounds < 1 or update_epochs < 1:
        raise ValueError("rounds and update_epochs must be >= 1")

    spec = config.spec
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    nodes = (
        int(num_nodes)
        if num_nodes is not None
        else _RECOMMENDED_CLUSTER_NODES.get(spec.key, 4)
    )
    backend = config.resolved_backend

    preview = describe_frontier_rl(config)
    bundle_cfg: dict[str, Any] = {
        **preview,
        "execution": {
            "rounds": int(rounds),
            "update_epochs": int(update_epochs),
            "tasks_file": tasks_file,
            "judge_model": judge_model or "deterministic",
            "cluster": {
                "num_nodes": nodes,
                "gpus_per_node": int(gpus_per_node) if backend != "tinker" else 0,
                "total_learner_gpus": (
                    nodes * int(gpus_per_node) if backend != "tinker" else 0
                ),
                "vllm_rollout_gpus": (
                    int(vllm_rollout_gpus) if backend != "tinker" else 0
                ),
            },
        },
    }
    digest = hashlib.sha256(
        json.dumps(bundle_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    bundle_cfg["config_sha256"] = digest
    config_path = _atomic_write_json(out / "rl_config.json", bundle_cfg)

    fsdp_path: Path | None = None
    if backend == "tinker":
        cmd_parts = [
            "stateset-agents",
            "tinker-rl",
            "--base-model",
            shlex.quote(spec.model_id),
            "--lora-rank",
            str(config.lora_rank),
            "--learning-rate",
            str(config.learning_rate),
            "--group-size",
            str(config.rollout_group_size),
            "--rounds",
            str(rounds),
            "--loss-fn",
            (
                "cispo"
                if config.objective in {"dr_cispo", "cispo"}
                else "importance_sampling"
            ),
            "--output-dir",
            shlex.quote(str(out / "checkpoints")),
            "--no-dry-run",
        ]
        if judge_model:
            cmd_parts.extend(["--judge-model", shlex.quote(judge_model)])
        launch_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            ': "${TINKER_API_KEY:?Set TINKER_API_KEY before launching Inkling 2 Small RL}"\n'
            + " ".join(cmd_parts)
            + "\n"
        )
    else:
        fsdp_path = out / "fsdp_accelerate_config.yaml"
        fsdp_yaml = "\n".join(
            [
                "compute_environment: LOCAL_MACHINE",
                "distributed_type: FSDP",
                f"num_machines: {max(1, nodes)}",
                f"num_processes: {max(1, nodes) * int(gpus_per_node)}",
                "mixed_precision: bf16",
                "fsdp_config:",
                "  fsdp_version: 2",
                "  fsdp_sharding_strategy: FULL_SHARD",
                "  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP",
                "  fsdp_activation_checkpointing: true",
                "  fsdp_cpu_ram_efficient_loading: true",
                "  fsdp_use_orig_params: true",
                f"  # Model: {spec.model_id}@{spec.revision[:12]} ({spec.checkpoint_format})",
                f"  # Attention-only LoRA regex: {spec.lora_target_regex}",
                "",
            ]
        )
        fsdp_path.write_text(fsdp_yaml, encoding="utf-8")
        cmd_parts = [
            "torchrun",
            f"--nnodes={max(1, nodes)}",
            f"--nproc_per_node={int(gpus_per_node)}",
            "-m",
            "stateset_agents.cli",
            "frontier-rl",
            "--model",
            shlex.quote(spec.key),
            "--backend",
            shlex.quote(backend),
            "--objective",
            shlex.quote(config.objective),
            "--lora-rank",
            str(config.lora_rank),
            "--lora-alpha",
            str(config.lora_alpha),
            "--learning-rate",
            str(config.learning_rate),
            "--group-size",
            str(config.rollout_group_size),
            "--rounds",
            str(rounds),
            "--update-epochs",
            str(update_epochs),
            "--output-dir",
            shlex.quote(str(out / "checkpoints")),
            "--execute",
        ]
        if tasks_file:
            cmd_parts.extend(["--tasks-file", shlex.quote(tasks_file)])
        if judge_model:
            cmd_parts.extend(["--judge-model", shlex.quote(judge_model)])
        if vllm_rollout_url:
            cmd_parts.extend(["--vllm-rollout-url", shlex.quote(vllm_rollout_url)])
        if vllm_sync_url:
            cmd_parts.extend(["--vllm-sync-url", shlex.quote(vllm_sync_url)])
        if checkpoint_every_round:
            cmd_parts.append("--checkpoint-every-round")
        launch_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"# Model: {spec.display_name} ({spec.model_id}@{spec.revision[:12]})\n"
            f"# Recommended cluster: {max(1, nodes)}x{int(gpus_per_node)} learner GPUs"
            f" + {int(vllm_rollout_gpus)} vLLM rollout GPUs\n"
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
            + " ".join(cmd_parts)
            + "\n"
        )

    launch_path = out / "launch.sh"
    launch_path.write_text(launch_script, encoding="utf-8")
    os.chmod(launch_path, 0o700)
    return {
        "model_key": spec.key,
        "backend": backend,
        "config_path": str(config_path),
        "fsdp_config_path": str(fsdp_path) if fsdp_path is not None else None,
        "launch_script_path": str(launch_path),
        "config_sha256": digest,
        "recommended_nodes": nodes,
    }


__all__ = [
    "FRONTIER_RL_MODELS",
    "FrontierRLConfig",
    "FrontierRLModelSpec",
    "FrontierRLResult",
    "FrontierRLRoundSummary",
    "FrontierRLRunner",
    "FrontierRolloutFn",
    "FrontierRolloutSample",
    "VALID_FRONTIER_RL_BACKENDS",
    "VALID_FRONTIER_RL_OBJECTIVES",
    "VALID_TURN_CREDIT_MODES",
    "VLLMLoRASyncClient",
    "apply_frontier_text_lora",
    "create_vllm_rollout_fn",
    "describe_frontier_rl",
    "export_frontier_rl_launch_bundle",
    "match_frontier_lora_module_names",
    "resolve_frontier_rl_model",
]
