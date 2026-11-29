"""Unified Frontier RL Configuration & Text-Attention LoRA Adapter Helpers.

Covers all five frontier models in the controlled closed-universe RL stack:
1. ``muse-spark-open`` — ``meta-models/Muse-Spark-Open-816B-A42B`` (BF16 FSDP+EP)
2. ``nemotron-3.5-super-vl`` — ``nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16``
   (BF16 FSDP, language attention-only LoRA avoiding fused Mamba kernels & C-RADIO vision)
3. ``beam-1.0`` — ``reflection/Beam-1.0-501B-A23B`` (BF16 Apache-2.0 FSDP, gated GQA)
4. ``glm5.3`` — ``zai-org/GLM-5.3`` (FP8->BF16 load-time FSDP, sparse attention LoRA)
5. ``inkling-2-small`` — ``thinkingmachines/Inkling-2-Small`` (Tinker remote-autograd RL
   via :class:`~stateset_agents.remote.tinker_rl.TinkerRLRunner`; public HF weights are
   ModelOpt NVFP4 packed and blocked from naive local HF backprop)

Zero eager ``torch`` or ``peft`` imports.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from stateset_agents.core.frontier_models import get_frontier_model
from stateset_agents.remote.river_batches import MAX_LORA_RANK as RIVER_MAX_LORA_RANK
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
    )
    return {e.key: e for e in entries}


FRONTIER_RL_MODELS: dict[str, FrontierRLModelSpec] = _build_frontier_rl_registry()


def resolve_frontier_rl_model(name: str) -> FrontierRLModelSpec:
    """Resolve a frontier RL model by key, display name, or official HF model ID."""
    needle = name.strip().casefold()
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
    module_names: list[str], spec: FrontierRLModelSpec
) -> list[str]:
    """Return sorted module paths matching ``spec.lora_target_regex``."""
    pattern = re.compile(spec.lora_target_regex)
    return sorted(name for name in module_names if pattern.fullmatch(name))


def apply_frontier_text_lora(
    model: Any,
    spec: FrontierRLModelSpec,
    *,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.0,
) -> tuple[Any, dict[str, Any]]:
    """Attach attention-only PEFT LoRA adapters matching ``spec.lora_target_regex``.

    Freezes vision/audio encoders, Mamba mixers, MTP heads, and MoE experts,
    verifying at least one language-attention module is adapted before returning.
    """
    if spec.local_hf_training_blocker is not None:
        raise RuntimeError(
            f"{spec.display_name} local PEFT adaptation is blocked: "
            f"{spec.local_hf_training_blocker}"
        )
    all_names = [name for name, _ in model.named_modules() if name]
    matched = match_frontier_lora_module_names(all_names, spec)
    if not matched:
        raise ValueError(
            f"No modules in {type(model).__name__} matched {spec.key} LoRA regex "
            f"{spec.lora_target_regex!r}."
        )
    from peft import LoraConfig, TaskType, get_peft_model

    task_type = (
        TaskType.CAUSAL_LM if hasattr(model, "prepare_inputs_for_generation") else None
    )
    lora_cfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=spec.lora_target_regex,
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
        "matched_module_count": len(matched),
        "matched_modules_sample": matched[:8],
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


__all__ = [
    "FRONTIER_RL_MODELS",
    "FrontierRLConfig",
    "FrontierRLModelSpec",
    "VALID_FRONTIER_RL_BACKENDS",
    "VALID_FRONTIER_RL_OBJECTIVES",
    "apply_frontier_text_lora",
    "describe_frontier_rl",
    "match_frontier_lora_module_names",
    "resolve_frontier_rl_model",
]
