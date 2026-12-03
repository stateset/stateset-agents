"""Adaptive Reasoning-Budget / Thinking-Token Controller & Speculative Rollout Gate.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.13.0 with bit-exact NumPy/Python
fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_reasoning_budget_efficiency,
    compute_speculative_rollout_gate,
)

VALID_REASONING_BUDGET_VERDICTS: tuple[str, ...] = (
    "BUDGET_OPTIMAL",
    "BUDGET_WARN",
    "UNDER_BUDGETED",
    "OVERTHINKING_COLLAPSE",
)

VALID_SPECULATIVE_VERDICTS: tuple[str, ...] = (
    "SPEC_FAST",
    "SPEC_DEGRADED",
    "DISABLE_DRAFT",
)


@dataclass(frozen=True)
class ReasoningBudgetConfig:
    """Configuration for adaptive reasoning-token budget & overthinking control."""

    default_budget: float = 1024.0
    overthink_ratio_threshold: float = 1.25
    efficiency_bonus_weight: float = 0.15
    pass_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.default_budget < 1.0:
            raise ValueError(f"default_budget must be >= 1, got {self.default_budget}")
        if self.overthink_ratio_threshold <= 0.0:
            raise ValueError(
                f"overthink_ratio_threshold must be > 0, got {self.overthink_ratio_threshold}"
            )
        if not (0.0 <= self.efficiency_bonus_weight <= 1.0):
            raise ValueError(
                f"efficiency_bonus_weight must be in [0, 1], got {self.efficiency_bonus_weight}"
            )
        if not (0.0 <= self.pass_threshold <= 1.0):
            raise ValueError(
                f"pass_threshold must be in [0, 1], got {self.pass_threshold}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_budget": self.default_budget,
            "overthink_ratio_threshold": self.overthink_ratio_threshold,
            "efficiency_bonus_weight": self.efficiency_bonus_weight,
            "pass_threshold": self.pass_threshold,
        }


@dataclass(frozen=True)
class ReasoningBudgetReport:
    """Typed report for adaptive reasoning-token budget & efficiency shaping."""

    verdict: str
    utilizations: list[float]
    think_shares: list[float]
    efficiency_deltas: list[float]
    shaped_rewards: list[float]
    overthinking_mask: list[bool]
    mean_thinking_tokens: float
    mean_utilization: float
    p95_utilization: float
    overthinking_fraction: float
    wasted_thinking_tokens: float
    wasted_thinking_fraction: float
    pass_rate: float
    mean_pass_thinking_tokens: float
    recommended_budget: float
    num_samples: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "utilizations": [round(x, 6) for x in self.utilizations],
            "think_shares": [round(x, 6) for x in self.think_shares],
            "efficiency_deltas": [round(x, 6) for x in self.efficiency_deltas],
            "shaped_rewards": [round(x, 6) for x in self.shaped_rewards],
            "overthinking_mask": list(self.overthinking_mask),
            "mean_thinking_tokens": round(self.mean_thinking_tokens, 6),
            "mean_utilization": round(self.mean_utilization, 6),
            "p95_utilization": round(self.p95_utilization, 6),
            "overthinking_fraction": round(self.overthinking_fraction, 6),
            "wasted_thinking_tokens": round(self.wasted_thinking_tokens, 6),
            "wasted_thinking_fraction": round(self.wasted_thinking_fraction, 6),
            "pass_rate": round(self.pass_rate, 6),
            "mean_pass_thinking_tokens": round(self.mean_pass_thinking_tokens, 6),
            "recommended_budget": round(self.recommended_budget, 2),
            "num_samples": self.num_samples,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _budget_action(verdict: str, recommended_budget: float) -> str:
    if verdict == "OVERTHINKING_COLLAPSE":
        return (
            f"Tighten thinking-token budget to {recommended_budget:.0f} tokens and apply "
            "efficiency-calibrated advantage shaping to halt runaway reasoning loops."
        )
    if verdict == "UNDER_BUDGETED":
        return (
            f"Expand thinking-token budget to {recommended_budget:.0f} tokens to give hard "
            "multi-step tasks sufficient reasoning headroom."
        )
    if verdict == "BUDGET_WARN":
        return (
            f"Trim excess reasoning tokens toward {recommended_budget:.0f} tokens while "
            "preserving length-penalty-free outcome rubrics."
        )
    return (
        f"Reasoning budget utilization is optimal; maintain target near "
        f"{recommended_budget:.0f} tokens."
    )


def evaluate_reasoning_budget(
    thinking_tokens: Sequence[float | int],
    *,
    answer_tokens: Sequence[float | int] | None = None,
    rewards: Sequence[float] | None = None,
    target_budgets: Sequence[float | int] | None = None,
    config: ReasoningBudgetConfig | None = None,
    default_budget: float | None = None,
    overthink_ratio_threshold: float | None = None,
    efficiency_bonus_weight: float | None = None,
    pass_threshold: float | None = None,
) -> ReasoningBudgetReport:
    """Evaluate reasoning-token efficiency, overthinking waste, and adaptive budget sizing."""
    cfg = config or ReasoningBudgetConfig()
    eff_budget = float(
        default_budget if default_budget is not None else cfg.default_budget
    )
    eff_over = float(
        overthink_ratio_threshold
        if overthink_ratio_threshold is not None
        else cfg.overthink_ratio_threshold
    )
    eff_w = float(
        efficiency_bonus_weight
        if efficiency_bonus_weight is not None
        else cfg.efficiency_bonus_weight
    )
    eff_pass = float(
        pass_threshold if pass_threshold is not None else cfg.pass_threshold
    )

    if eff_budget < 1.0:
        raise ValueError(f"default_budget must be >= 1, got {eff_budget}")
    if eff_over <= 0.0:
        raise ValueError(f"overthink_ratio_threshold must be > 0, got {eff_over}")

    t_list = [float(x) for x in thinking_tokens]
    a_list = [float(x) for x in answer_tokens] if answer_tokens is not None else None
    r_list = [float(x) for x in rewards] if rewards is not None else None
    b_list = [float(x) for x in target_budgets] if target_budgets is not None else None

    raw = compute_reasoning_budget_efficiency(
        t_list,
        answer_tokens=a_list,
        rewards=r_list,
        target_budgets=b_list,
        default_budget=eff_budget,
        overthink_ratio_threshold=eff_over,
        efficiency_bonus_weight=eff_w,
        pass_threshold=eff_pass,
    )
    verdict = str(raw["verdict"])
    rec_budget = float(raw["recommended_budget"])
    return ReasoningBudgetReport(
        verdict=verdict,
        utilizations=[float(x) for x in raw["utilizations"]],
        think_shares=[float(x) for x in raw["think_shares"]],
        efficiency_deltas=[float(x) for x in raw["efficiency_deltas"]],
        shaped_rewards=[float(x) for x in raw["shaped_rewards"]],
        overthinking_mask=[bool(x) for x in raw["overthinking_mask"]],
        mean_thinking_tokens=float(raw["mean_thinking_tokens"]),
        mean_utilization=float(raw["mean_utilization"]),
        p95_utilization=float(raw["p95_utilization"]),
        overthinking_fraction=float(raw["overthinking_fraction"]),
        wasted_thinking_tokens=float(raw["wasted_thinking_tokens"]),
        wasted_thinking_fraction=float(raw["wasted_thinking_fraction"]),
        pass_rate=float(raw["pass_rate"]),
        mean_pass_thinking_tokens=float(raw["mean_pass_thinking_tokens"]),
        recommended_budget=rec_budget,
        num_samples=int(raw["num_samples"]),
        recommended_action=_budget_action(verdict, rec_budget),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class SpeculativeRolloutConfig:
    """Configuration for speculative / draft-verify rollout speedup & KL gating."""

    target_cost_ratio: float = 4.0
    min_acceptance_rate: float = 0.45
    min_speedup: float = 1.20
    max_draft_kl: float = 0.25

    def __post_init__(self) -> None:
        if self.target_cost_ratio < 1.0:
            raise ValueError(
                f"target_cost_ratio must be >= 1, got {self.target_cost_ratio}"
            )
        if not (0.0 <= self.min_acceptance_rate <= 1.0):
            raise ValueError(
                f"min_acceptance_rate must be in [0, 1], got {self.min_acceptance_rate}"
            )
        if self.min_speedup < 0.5:
            raise ValueError(f"min_speedup must be >= 0.5, got {self.min_speedup}")
        if self.max_draft_kl < 0.0:
            raise ValueError(f"max_draft_kl must be >= 0, got {self.max_draft_kl}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_cost_ratio": self.target_cost_ratio,
            "min_acceptance_rate": self.min_acceptance_rate,
            "min_speedup": self.min_speedup,
            "max_draft_kl": self.max_draft_kl,
        }


@dataclass(frozen=True)
class SpeculativeRolloutReport:
    """Typed report for speculative / draft-verify rollout acceleration gating."""

    verdict: str
    step_acceptance_rates: list[float]
    step_speedups: list[float]
    mean_acceptance_rate: float
    mean_emitted_tokens: float
    realized_speedup: float
    mean_draft_kl: float
    max_draft_kl_observed: float
    recommended_draft_k: int
    num_steps: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "step_acceptance_rates": [round(x, 6) for x in self.step_acceptance_rates],
            "step_speedups": [round(x, 6) for x in self.step_speedups],
            "mean_acceptance_rate": round(self.mean_acceptance_rate, 6),
            "mean_emitted_tokens": round(self.mean_emitted_tokens, 6),
            "realized_speedup": round(self.realized_speedup, 6),
            "mean_draft_kl": round(self.mean_draft_kl, 6),
            "max_draft_kl_observed": round(self.max_draft_kl_observed, 6),
            "recommended_draft_k": self.recommended_draft_k,
            "num_steps": self.num_steps,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _speculative_action(verdict: str, rec_k: int) -> str:
    if verdict == "DISABLE_DRAFT":
        return "Disable speculative draft model immediately and fall back to exact target-only rollouts until draft weights re-sync."
    if verdict == "SPEC_DEGRADED":
        return f"Shrink draft speculation horizon to K={rec_k} tokens and schedule an online draft-model distillation refresh."
    return f"Speculative rollout decoding is accelerating generation; run with draft horizon K={rec_k}."


def assess_speculative_rollout(
    accepted_tokens: Sequence[float | int],
    proposed_tokens: Sequence[float | int],
    *,
    draft_step_ms: Sequence[float] | None = None,
    target_verify_ms: Sequence[float] | None = None,
    draft_kl_divs: Sequence[float] | None = None,
    config: SpeculativeRolloutConfig | None = None,
    target_cost_ratio: float | None = None,
    min_acceptance_rate: float | None = None,
    min_speedup: float | None = None,
    max_draft_kl: float | None = None,
) -> SpeculativeRolloutReport:
    """Assess draft-verify speculative rollout acceptance, speedup, KL drift, and fallback gate."""
    cfg = config or SpeculativeRolloutConfig()
    eff_ratio = float(
        target_cost_ratio if target_cost_ratio is not None else cfg.target_cost_ratio
    )
    eff_acc = float(
        min_acceptance_rate
        if min_acceptance_rate is not None
        else cfg.min_acceptance_rate
    )
    eff_spd = float(min_speedup if min_speedup is not None else cfg.min_speedup)
    eff_kl = float(max_draft_kl if max_draft_kl is not None else cfg.max_draft_kl)

    if eff_ratio < 1.0:
        raise ValueError(f"target_cost_ratio must be >= 1, got {eff_ratio}")

    acc_list = [float(x) for x in accepted_tokens]
    prop_list = [float(x) for x in proposed_tokens]
    if len(acc_list) != len(prop_list):
        raise ValueError(
            f"accepted_tokens length ({len(acc_list)}) must match proposed_tokens length ({len(prop_list)})"
        )
    d_list = [float(x) for x in draft_step_ms] if draft_step_ms is not None else None
    t_list = (
        [float(x) for x in target_verify_ms] if target_verify_ms is not None else None
    )
    kl_list = [float(x) for x in draft_kl_divs] if draft_kl_divs is not None else None

    raw = compute_speculative_rollout_gate(
        acc_list,
        prop_list,
        draft_step_ms=d_list,
        target_verify_ms=t_list,
        draft_kl_divs=kl_list,
        target_cost_ratio=eff_ratio,
        min_acceptance_rate=eff_acc,
        min_speedup=eff_spd,
        max_draft_kl=eff_kl,
    )
    verdict = str(raw["verdict"])
    rec_k = int(raw["recommended_draft_k"])
    return SpeculativeRolloutReport(
        verdict=verdict,
        step_acceptance_rates=[float(x) for x in raw["step_acceptance_rates"]],
        step_speedups=[float(x) for x in raw["step_speedups"]],
        mean_acceptance_rate=float(raw["mean_acceptance_rate"]),
        mean_emitted_tokens=float(raw["mean_emitted_tokens"]),
        realized_speedup=float(raw["realized_speedup"]),
        mean_draft_kl=float(raw["mean_draft_kl"]),
        max_draft_kl_observed=float(raw["max_draft_kl_observed"]),
        recommended_draft_k=rec_k,
        num_steps=int(raw["num_steps"]),
        recommended_action=_speculative_action(verdict, rec_k),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


__all__ = [
    "VALID_REASONING_BUDGET_VERDICTS",
    "VALID_SPECULATIVE_VERDICTS",
    "ReasoningBudgetConfig",
    "ReasoningBudgetReport",
    "evaluate_reasoning_budget",
    "SpeculativeRolloutConfig",
    "SpeculativeRolloutReport",
    "assess_speculative_rollout",
]
