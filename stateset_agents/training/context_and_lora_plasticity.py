"""Context-Window Compaction Auditor & LoRA Plasticity / Catastrophic-Forgetting Guard.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.15.0 (32 Rayon-parallel native
kernels) with bit-exact NumPy/Python fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_context_compaction_plan,
    compute_lora_plasticity_audit,
)

VALID_CONTEXT_COMPACTION_VERDICTS: tuple[str, ...] = (
    "CONTEXT_FITS",
    "COMPACT_TURNS",
    "OVERFLOW_DROP",
)

VALID_LORA_PLASTICITY_VERDICTS: tuple[str, ...] = (
    "PLASTICITY_HEALTHY",
    "RANK_SATURATED",
    "FORGETTING_RISK",
)


@dataclass(frozen=True)
class ContextCompactionConfig:
    """Configuration for long-horizon trajectory context-window compaction planning."""

    context_budget_tokens: float = 32768.0
    recency_decay: float = 0.85
    pin_recent_turns: int = 2
    min_signal_retention: float = 0.70

    def __post_init__(self) -> None:
        if self.context_budget_tokens <= 0.0:
            raise ValueError(
                f"context_budget_tokens must be > 0, got {self.context_budget_tokens}"
            )
        if not (0.05 <= self.recency_decay <= 1.0):
            raise ValueError(
                f"recency_decay must be in [0.05, 1.0], got {self.recency_decay}"
            )
        if self.pin_recent_turns < 0:
            raise ValueError(
                f"pin_recent_turns must be >= 0, got {self.pin_recent_turns}"
            )
        if not (0.0 <= self.min_signal_retention <= 1.0):
            raise ValueError(
                "min_signal_retention must be in [0.0, 1.0], "
                f"got {self.min_signal_retention}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_budget_tokens": self.context_budget_tokens,
            "recency_decay": self.recency_decay,
            "pin_recent_turns": self.pin_recent_turns,
            "min_signal_retention": self.min_signal_retention,
        }


@dataclass(frozen=True)
class ContextCompactionReport:
    """Typed output of long-horizon trajectory context-window compaction planning."""

    verdict: str
    importance_scores: list[float]
    density_scores: list[float]
    keep_mask: list[bool]
    compacted_turn_indices: list[int]
    raw_tokens: float
    retained_tokens: float
    compacted_tokens: float
    compression_ratio: float
    retained_signal_ratio: float
    utilization_before: float
    utilization_after: float
    pinned_count: int
    compacted_count: int
    num_turns: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "importance_scores": [round(x, 6) for x in self.importance_scores],
            "density_scores": [round(x, 8) for x in self.density_scores],
            "keep_mask": list(self.keep_mask),
            "compacted_turn_indices": list(self.compacted_turn_indices),
            "raw_tokens": round(self.raw_tokens, 4),
            "retained_tokens": round(self.retained_tokens, 4),
            "compacted_tokens": round(self.compacted_tokens, 4),
            "compression_ratio": round(self.compression_ratio, 6),
            "retained_signal_ratio": round(self.retained_signal_ratio, 6),
            "utilization_before": round(self.utilization_before, 6),
            "utilization_after": round(self.utilization_after, 6),
            "pinned_count": self.pinned_count,
            "compacted_count": self.compacted_count,
            "num_turns": self.num_turns,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _context_action(
    verdict: str,
    compacted_count: int,
    compression_ratio: float,
    retained_signal_ratio: float,
) -> str:
    if verdict == "OVERFLOW_DROP":
        return (
            f"Context overflow: compaction retains only {retained_signal_ratio * 100.0:.1f}% "
            "of turn signal or pinned turns exceed budget; summarize earlier tool outputs "
            "or raise context_budget_tokens before rollout continuation."
        )
    if verdict == "COMPACT_TURNS":
        return (
            f"Compact {compacted_count} low-density turn(s) "
            f"({compression_ratio * 100.0:.1f}% tokens freed) while retaining "
            f"{retained_signal_ratio * 100.0:.1f}% of trajectory signal."
        )
    return "Trajectory fits cleanly inside context budget; no turn compaction needed."


def plan_context_compaction(
    turn_tokens: Sequence[float | int],
    *,
    turn_reward_signals: Sequence[float] | None = None,
    turn_novelty_scores: Sequence[float] | None = None,
    pinned_mask: Sequence[bool] | None = None,
    config: ContextCompactionConfig | None = None,
    context_budget_tokens: float | None = None,
    recency_decay: float | None = None,
    pin_recent_turns: int | None = None,
    min_signal_retention: float | None = None,
) -> ContextCompactionReport:
    """Plan long-horizon trajectory context compaction by turn signal density."""
    cfg = config or ContextCompactionConfig()
    eff_budget = float(
        context_budget_tokens
        if context_budget_tokens is not None
        else cfg.context_budget_tokens
    )
    eff_decay = float(recency_decay if recency_decay is not None else cfg.recency_decay)
    eff_pin_recent = int(
        pin_recent_turns if pin_recent_turns is not None else cfg.pin_recent_turns
    )
    eff_min_ret = float(
        min_signal_retention
        if min_signal_retention is not None
        else cfg.min_signal_retention
    )
    if eff_budget <= 0.0:
        raise ValueError(f"context_budget_tokens must be > 0, got {eff_budget}")
    if eff_pin_recent < 0:
        raise ValueError(f"pin_recent_turns must be >= 0, got {eff_pin_recent}")

    tok_list = [float(x) for x in turn_tokens]
    rew_list = (
        [float(x) for x in turn_reward_signals]
        if turn_reward_signals is not None
        else None
    )
    nov_list = (
        [float(x) for x in turn_novelty_scores]
        if turn_novelty_scores is not None
        else None
    )
    pin_list = [bool(x) for x in pinned_mask] if pinned_mask is not None else None

    raw = compute_context_compaction_plan(
        tok_list,
        turn_reward_signals=rew_list,
        turn_novelty_scores=nov_list,
        pinned_mask=pin_list,
        context_budget_tokens=eff_budget,
        recency_decay=eff_decay,
        pin_recent_turns=eff_pin_recent,
        min_signal_retention=eff_min_ret,
    )
    verdict = str(raw["verdict"])
    comp_cnt = int(raw["compacted_count"])
    comp_ratio = float(raw["compression_ratio"])
    ret_sig = float(raw["retained_signal_ratio"])
    return ContextCompactionReport(
        verdict=verdict,
        importance_scores=[float(x) for x in raw["importance_scores"]],
        density_scores=[float(x) for x in raw["density_scores"]],
        keep_mask=[bool(x) for x in raw["keep_mask"]],
        compacted_turn_indices=[int(x) for x in raw["compacted_turn_indices"]],
        raw_tokens=float(raw["raw_tokens"]),
        retained_tokens=float(raw["retained_tokens"]),
        compacted_tokens=float(raw["compacted_tokens"]),
        compression_ratio=comp_ratio,
        retained_signal_ratio=ret_sig,
        utilization_before=float(raw["utilization_before"]),
        utilization_after=float(raw["utilization_after"]),
        pinned_count=int(raw["pinned_count"]),
        compacted_count=comp_cnt,
        num_turns=int(raw["num_turns"]),
        recommended_action=_context_action(verdict, comp_cnt, comp_ratio, ret_sig),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


@dataclass(frozen=True)
class LoRAPlasticityConfig:
    """Configuration for LoRA spectral effective-rank plasticity & forgetting auditing."""

    rank_saturation_threshold: float = 0.85
    max_relative_update: float = 0.15
    max_forgetting_drift: float = 0.20

    def __post_init__(self) -> None:
        if not (0.10 <= self.rank_saturation_threshold <= 1.0):
            raise ValueError(
                "rank_saturation_threshold must be in [0.10, 1.0], "
                f"got {self.rank_saturation_threshold}"
            )
        if self.max_relative_update <= 0.0:
            raise ValueError(
                f"max_relative_update must be > 0, got {self.max_relative_update}"
            )
        if self.max_forgetting_drift <= 0.0:
            raise ValueError(
                f"max_forgetting_drift must be > 0, got {self.max_forgetting_drift}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_saturation_threshold": self.rank_saturation_threshold,
            "max_relative_update": self.max_relative_update,
            "max_forgetting_drift": self.max_forgetting_drift,
        }


@dataclass(frozen=True)
class LoRAPlasticityReport:
    """Typed output of LoRA spectral plasticity & catastrophic-forgetting audit."""

    verdict: str
    effective_ranks: list[float]
    rank_utilizations: list[float]
    relative_updates: list[float]
    layer_forgetting_drifts: list[float]
    recommended_ranks: list[float]
    mean_effective_rank: float
    mean_rank_utilization: float
    mean_relative_update: float
    max_relative_update_observed: float
    forgetting_risk_score: float
    recommended_lr_scale: float
    saturated_layer_indices: list[int]
    drifting_layer_indices: list[int]
    num_layers: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "effective_ranks": [round(x, 6) for x in self.effective_ranks],
            "rank_utilizations": [round(x, 6) for x in self.rank_utilizations],
            "relative_updates": [round(x, 6) for x in self.relative_updates],
            "layer_forgetting_drifts": [
                round(x, 6) for x in self.layer_forgetting_drifts
            ],
            "recommended_ranks": [round(x, 2) for x in self.recommended_ranks],
            "mean_effective_rank": round(self.mean_effective_rank, 6),
            "mean_rank_utilization": round(self.mean_rank_utilization, 6),
            "mean_relative_update": round(self.mean_relative_update, 6),
            "max_relative_update_observed": round(self.max_relative_update_observed, 6),
            "forgetting_risk_score": round(self.forgetting_risk_score, 6),
            "recommended_lr_scale": round(self.recommended_lr_scale, 6),
            "saturated_layer_indices": list(self.saturated_layer_indices),
            "drifting_layer_indices": list(self.drifting_layer_indices),
            "num_layers": self.num_layers,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _lora_action(
    verdict: str,
    lr_scale: float,
    saturated: list[int],
    drifting: list[int],
) -> str:
    if verdict == "FORGETTING_RISK":
        return (
            f"Scale adapter LR to {lr_scale:.2f}x and strengthen anchor KL/EWC "
            f"regularization on drifting layer(s) {drifting} to prevent catastrophic forgetting."
        )
    if verdict == "RANK_SATURATED":
        return (
            f"Increase LoRA rank on saturated layer(s) {saturated} (see recommended_ranks) "
            f"and moderate LR to {lr_scale:.2f}x to restore spectral plasticity."
        )
    return "LoRA spectral rank utilization and anchor forgetting drift are healthy."


def audit_lora_plasticity(
    singular_values: Sequence[Sequence[float]],
    *,
    delta_norms: Sequence[float] | None = None,
    base_norms: Sequence[float] | None = None,
    anchor_sensitivities: Sequence[float] | None = None,
    nominal_ranks: Sequence[float | int] | None = None,
    config: LoRAPlasticityConfig | None = None,
    rank_saturation_threshold: float | None = None,
    max_relative_update: float | None = None,
    max_forgetting_drift: float | None = None,
) -> LoRAPlasticityReport:
    """Audit LoRA adapter spectral effective rank, update norm ratio, and forgetting risk."""
    cfg = config or LoRAPlasticityConfig()
    eff_sat = float(
        rank_saturation_threshold
        if rank_saturation_threshold is not None
        else cfg.rank_saturation_threshold
    )
    eff_max_rel = float(
        max_relative_update
        if max_relative_update is not None
        else cfg.max_relative_update
    )
    eff_max_forg = float(
        max_forgetting_drift
        if max_forgetting_drift is not None
        else cfg.max_forgetting_drift
    )
    if not (0.10 <= eff_sat <= 1.0):
        raise ValueError(
            f"rank_saturation_threshold must be in [0.10, 1.0], got {eff_sat}"
        )
    if eff_max_rel <= 0.0:
        raise ValueError(f"max_relative_update must be > 0, got {eff_max_rel}")
    if eff_max_forg <= 0.0:
        raise ValueError(f"max_forgetting_drift must be > 0, got {eff_max_forg}")

    sv_mat = [[float(x) for x in row] for row in singular_values]
    dn_list = [float(x) for x in delta_norms] if delta_norms is not None else None
    bn_list = [float(x) for x in base_norms] if base_norms is not None else None
    sens_list = (
        [float(x) for x in anchor_sensitivities]
        if anchor_sensitivities is not None
        else None
    )
    nom_list = [float(x) for x in nominal_ranks] if nominal_ranks is not None else None

    raw = compute_lora_plasticity_audit(
        sv_mat,
        delta_norms=dn_list,
        base_norms=bn_list,
        anchor_sensitivities=sens_list,
        nominal_ranks=nom_list,
        rank_saturation_threshold=eff_sat,
        max_relative_update=eff_max_rel,
        max_forgetting_drift=eff_max_forg,
    )
    verdict = str(raw["verdict"])
    lr_scale = float(raw["recommended_lr_scale"])
    sat_idx = [int(x) for x in raw["saturated_layer_indices"]]
    drift_idx = [int(x) for x in raw["drifting_layer_indices"]]
    return LoRAPlasticityReport(
        verdict=verdict,
        effective_ranks=[float(x) for x in raw["effective_ranks"]],
        rank_utilizations=[float(x) for x in raw["rank_utilizations"]],
        relative_updates=[float(x) for x in raw["relative_updates"]],
        layer_forgetting_drifts=[float(x) for x in raw["layer_forgetting_drifts"]],
        recommended_ranks=[float(x) for x in raw["recommended_ranks"]],
        mean_effective_rank=float(raw["mean_effective_rank"]),
        mean_rank_utilization=float(raw["mean_rank_utilization"]),
        mean_relative_update=float(raw["mean_relative_update"]),
        max_relative_update_observed=float(raw["max_relative_update_observed"]),
        forgetting_risk_score=float(raw["forgetting_risk_score"]),
        recommended_lr_scale=lr_scale,
        saturated_layer_indices=sat_idx,
        drifting_layer_indices=drift_idx,
        num_layers=int(raw["num_layers"]),
        recommended_action=_lora_action(verdict, lr_scale, sat_idx, drift_idx),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


__all__ = [
    "VALID_CONTEXT_COMPACTION_VERDICTS",
    "VALID_LORA_PLASTICITY_VERDICTS",
    "ContextCompactionConfig",
    "ContextCompactionReport",
    "plan_context_compaction",
    "LoRAPlasticityConfig",
    "LoRAPlasticityReport",
    "audit_lora_plasticity",
]
