"""Disaggregated Async Policy-Lag Staleness Decay & MoE Expert Router Load-Balancing Guard.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.12.0 with bit-exact NumPy/Python
fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_async_staleness_weights,
    compute_moe_router_health,
)

VALID_STALENESS_VERDICTS: tuple[str, ...] = (
    "FRESH",
    "STALE_WARN",
    "SYNC_REQUIRED",
)

VALID_MOE_VERDICTS: tuple[str, ...] = (
    "BALANCED",
    "IMBALANCED_WARN",
    "EXPERT_COLLAPSE",
)


@dataclass(frozen=True)
class AsyncStalenessConfig:
    """Configuration for disaggregated async policy-lag staleness decay & hard lag gating."""

    half_life: float = 2.0
    max_lag: float = 4.0
    kl_decay: float = 1.0
    min_weight: float = 0.05

    def __post_init__(self) -> None:
        if self.half_life <= 0.0:
            raise ValueError(f"half_life must be > 0, got {self.half_life}")
        if self.max_lag < 0.0:
            raise ValueError(f"max_lag must be >= 0, got {self.max_lag}")
        if self.kl_decay < 0.0:
            raise ValueError(f"kl_decay must be >= 0, got {self.kl_decay}")
        if not (0.0 <= self.min_weight <= 1.0):
            raise ValueError(f"min_weight must be in [0, 1], got {self.min_weight}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_life": self.half_life,
            "max_lag": self.max_lag,
            "kl_decay": self.kl_decay,
            "min_weight": self.min_weight,
        }


@dataclass(frozen=True)
class AsyncStalenessReport:
    """Typed output of disaggregated async policy-lag staleness decay & advantage weighting."""

    verdict: str
    staleness_weights: list[float]
    weighted_advantages: list[float]
    dropped_mask: list[bool]
    retained_count: int
    dropped_count: int
    retained_fraction: float
    mean_weight: float
    mean_retained_weight: float
    mean_retained_lag: float
    max_observed_lag: float
    staleness_ess_ratio: float
    num_samples: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "staleness_weights": [round(x, 6) for x in self.staleness_weights],
            "weighted_advantages": [round(x, 6) for x in self.weighted_advantages],
            "dropped_mask": list(self.dropped_mask),
            "retained_count": self.retained_count,
            "dropped_count": self.dropped_count,
            "retained_fraction": round(self.retained_fraction, 6),
            "mean_weight": round(self.mean_weight, 6),
            "mean_retained_weight": round(self.mean_retained_weight, 6),
            "mean_retained_lag": round(self.mean_retained_lag, 6),
            "max_observed_lag": round(self.max_observed_lag, 6),
            "staleness_ess_ratio": round(self.staleness_ess_ratio, 6),
            "num_samples": self.num_samples,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _staleness_action(verdict: str) -> str:
    if verdict == "SYNC_REQUIRED":
        return "Trigger immediate vLLM/SGLang LoRA weight broadcast and pause stale rollout ingestion."
    if verdict == "STALE_WARN":
        return "Apply exponential staleness decay weights and schedule an asynchronous weight sync."
    return "Async rollout workers are synchronized; continue with standard updates."


def apply_async_staleness_decay(
    policy_lags: Sequence[float | int],
    raw_advantages: Sequence[float],
    *,
    seq_kls: Sequence[float] | None = None,
    config: AsyncStalenessConfig | None = None,
    half_life: float | None = None,
    max_lag: float | None = None,
    kl_decay: float | None = None,
    min_weight: float | None = None,
) -> AsyncStalenessReport:
    """Apply exponential policy-lag + sequence-KL staleness decay and hard lag filtering."""
    cfg = config or AsyncStalenessConfig()
    eff_hl = float(half_life if half_life is not None else cfg.half_life)
    eff_max_lag = float(max_lag if max_lag is not None else cfg.max_lag)
    eff_kl_decay = float(kl_decay if kl_decay is not None else cfg.kl_decay)
    eff_min_w = float(min_weight if min_weight is not None else cfg.min_weight)

    if eff_hl <= 0.0:
        raise ValueError(f"half_life must be > 0, got {eff_hl}")
    if eff_max_lag < 0.0:
        raise ValueError(f"max_lag must be >= 0, got {eff_max_lag}")

    lags_f = [float(x) for x in policy_lags]
    advs_f = [float(x) for x in raw_advantages]
    if len(lags_f) != len(advs_f):
        raise ValueError(
            f"policy_lags length ({len(lags_f)}) must match raw_advantages length ({len(advs_f)})"
        )
    kls_f = [float(x) for x in seq_kls] if seq_kls is not None else None
    if kls_f is not None and len(kls_f) != len(lags_f):
        raise ValueError(
            f"seq_kls length ({len(kls_f)}) must match policy_lags length ({len(lags_f)})"
        )

    raw = compute_async_staleness_weights(
        lags_f,
        advs_f,
        seq_kls=kls_f,
        half_life=eff_hl,
        max_lag=eff_max_lag,
        kl_decay=eff_kl_decay,
        min_weight=eff_min_w,
    )
    verdict = str(raw["verdict"])
    return AsyncStalenessReport(
        verdict=verdict,
        staleness_weights=[float(x) for x in raw["staleness_weights"]],
        weighted_advantages=[float(x) for x in raw["weighted_advantages"]],
        dropped_mask=[bool(x) for x in raw["dropped_mask"]],
        retained_count=int(raw["retained_count"]),
        dropped_count=int(raw["dropped_count"]),
        retained_fraction=float(raw["retained_fraction"]),
        mean_weight=float(raw["mean_weight"]),
        mean_retained_weight=float(raw["mean_retained_weight"]),
        mean_retained_lag=float(raw["mean_retained_lag"]),
        max_observed_lag=float(raw["max_observed_lag"]),
        staleness_ess_ratio=float(raw["staleness_ess_ratio"]),
        num_samples=int(raw["num_samples"]),
        recommended_action=_staleness_action(verdict),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class MoERouterConfig:
    """Configuration for Mixture-of-Experts (MoE) router load-balancing & collapse monitoring."""

    top_k: int = 2
    aux_loss_coef: float = 0.01
    collapse_gini_threshold: float = 0.45
    dead_expert_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.aux_loss_coef < 0.0:
            raise ValueError(f"aux_loss_coef must be >= 0, got {self.aux_loss_coef}")
        if not (0.0 <= self.collapse_gini_threshold <= 1.0):
            raise ValueError(
                f"collapse_gini_threshold must be in [0, 1], got {self.collapse_gini_threshold}"
            )
        if not (0.0 <= self.dead_expert_ratio <= 1.0):
            raise ValueError(
                f"dead_expert_ratio must be in [0, 1], got {self.dead_expert_ratio}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "aux_loss_coef": self.aux_loss_coef,
            "collapse_gini_threshold": self.collapse_gini_threshold,
            "dead_expert_ratio": self.dead_expert_ratio,
        }


@dataclass(frozen=True)
class MoERouterHealthReport:
    """Typed output of MoE expert router load-balancing aux loss & collapse guard."""

    verdict: str
    expert_load_fractions: list[float]
    expert_mean_probs: list[float]
    aux_loss_raw: float
    aux_loss_weighted: float
    normalized_load_entropy: float
    load_gini: float
    max_to_mean_load_ratio: float
    effective_experts: float
    dead_expert_indices: list[int] = field(default_factory=list)
    dead_expert_fraction: float = 0.0
    active_tokens: int = 0
    num_experts: int = 0
    top_k: int = 0
    recommended_action: str = ""
    rust_accelerated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "expert_load_fractions": [round(x, 6) for x in self.expert_load_fractions],
            "expert_mean_probs": [round(x, 6) for x in self.expert_mean_probs],
            "aux_loss_raw": round(self.aux_loss_raw, 6),
            "aux_loss_weighted": round(self.aux_loss_weighted, 6),
            "normalized_load_entropy": round(self.normalized_load_entropy, 6),
            "load_gini": round(self.load_gini, 6),
            "max_to_mean_load_ratio": round(self.max_to_mean_load_ratio, 6),
            "effective_experts": round(self.effective_experts, 6),
            "dead_expert_indices": list(self.dead_expert_indices),
            "dead_expert_fraction": round(self.dead_expert_fraction, 6),
            "active_tokens": self.active_tokens,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _moe_action(verdict: str) -> str:
    if verdict == "EXPERT_COLLAPSE":
        return "Escalate MoE load-balancing aux_loss_coef / router bias correction and freeze router LR."
    if verdict == "IMBALANCED_WARN":
        return "Increase MoE aux_loss_coef or bias-free DeepSeek load-balancing update rate."
    return "MoE expert routing is balanced; continue training with current router settings."


def assess_moe_router_health(
    router_probs: Sequence[Sequence[float]],
    *,
    mask: Sequence[float] | None = None,
    config: MoERouterConfig | None = None,
    top_k: int | None = None,
    aux_loss_coef: float | None = None,
    collapse_gini_threshold: float | None = None,
    dead_expert_ratio: float | None = None,
) -> MoERouterHealthReport:
    """Audit MoE router gating probabilities for load-balancing aux loss & expert collapse."""
    cfg = config or MoERouterConfig()
    eff_k = int(top_k if top_k is not None else cfg.top_k)
    eff_aux = float(aux_loss_coef if aux_loss_coef is not None else cfg.aux_loss_coef)
    eff_gini = float(
        collapse_gini_threshold
        if collapse_gini_threshold is not None
        else cfg.collapse_gini_threshold
    )
    eff_dead = float(
        dead_expert_ratio if dead_expert_ratio is not None else cfg.dead_expert_ratio
    )

    rows = [[float(v) for v in row] for row in router_probs]
    if not rows:
        return MoERouterHealthReport(
            verdict="BALANCED",
            expert_load_fractions=[],
            expert_mean_probs=[],
            aux_loss_raw=0.0,
            aux_loss_weighted=0.0,
            normalized_load_entropy=1.0,
            load_gini=0.0,
            max_to_mean_load_ratio=1.0,
            effective_experts=0.0,
            recommended_action=_moe_action("BALANCED"),
            rust_accelerated=False,
        )

    num_experts = len(rows[0])
    if num_experts == 0 or any(len(r) != num_experts for r in rows):
        raise ValueError("router_probs must be a non-empty rectangular [T, E] matrix")

    m_list = [float(x) for x in mask] if mask is not None else None
    if m_list is not None and len(m_list) != len(rows):
        raise ValueError(
            f"mask length ({len(m_list)}) must match router_probs rows ({len(rows)})"
        )

    raw = compute_moe_router_health(
        rows,
        mask=m_list,
        top_k=eff_k,
        aux_loss_coef=eff_aux,
        collapse_gini_threshold=eff_gini,
        dead_expert_ratio=eff_dead,
    )
    verdict = str(raw["verdict"])
    return MoERouterHealthReport(
        verdict=verdict,
        expert_load_fractions=[float(x) for x in raw["expert_load_fractions"]],
        expert_mean_probs=[float(x) for x in raw["expert_mean_probs"]],
        aux_loss_raw=float(raw["aux_loss_raw"]),
        aux_loss_weighted=float(raw["aux_loss_weighted"]),
        normalized_load_entropy=float(raw["normalized_load_entropy"]),
        load_gini=float(raw["load_gini"]),
        max_to_mean_load_ratio=float(raw["max_to_mean_load_ratio"]),
        effective_experts=float(raw["effective_experts"]),
        dead_expert_indices=[int(i) for i in raw["dead_expert_indices"]],
        dead_expert_fraction=float(raw["dead_expert_fraction"]),
        active_tokens=int(raw["active_tokens"]),
        num_experts=int(raw["num_experts"]),
        top_k=int(raw["top_k"]),
        recommended_action=_moe_action(verdict),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


__all__ = [
    "VALID_STALENESS_VERDICTS",
    "VALID_MOE_VERDICTS",
    "AsyncStalenessConfig",
    "AsyncStalenessReport",
    "apply_async_staleness_decay",
    "MoERouterConfig",
    "MoERouterHealthReport",
    "assess_moe_router_health",
]
