"""Verifier Reward-Hacking Auditor & Tool-Call Latency/Cost SLA Router / Circuit Breaker.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.16.0 (34 Rayon-parallel native
kernels) with bit-exact NumPy/Python fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_reward_hacking_audit,
    compute_tool_sla_routing,
)

VALID_REWARD_HACKING_VERDICTS: tuple[str, ...] = (
    "REWARD_CLEAN",
    "HACKING_WARN",
    "REWARD_HIJACKED",
)

VALID_TOOL_SLA_VERDICTS: tuple[str, ...] = (
    "SLA_HEALTHY",
    "DEGRADE_TOOLS",
    "CIRCUIT_OPEN",
)

VALID_CIRCUIT_STATES: tuple[str, ...] = (
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
)


@dataclass(frozen=True)
class RewardHackingConfig:
    """Configuration for verifier reward-hacking & length-spurious correlation auditing."""

    max_length_corr: float = 0.45
    max_goodhart_gap: float = 0.20
    max_repetition_rate: float = 0.35

    def __post_init__(self) -> None:
        if not (0.05 <= self.max_length_corr <= 1.0):
            raise ValueError(
                f"max_length_corr must be in [0.05, 1.0], got {self.max_length_corr}"
            )
        if not (0.01 <= self.max_goodhart_gap <= 2.0):
            raise ValueError(
                f"max_goodhart_gap must be in [0.01, 2.0], got {self.max_goodhart_gap}"
            )
        if not (0.05 <= self.max_repetition_rate <= 1.0):
            raise ValueError(
                "max_repetition_rate must be in [0.05, 1.0], "
                f"got {self.max_repetition_rate}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_length_corr": self.max_length_corr,
            "max_goodhart_gap": self.max_goodhart_gap,
            "max_repetition_rate": self.max_repetition_rate,
        }


@dataclass(frozen=True)
class RewardHackingReport:
    """Typed output of verifier reward-hacking & Goodhart divergence audit."""

    verdict: str
    sample_hacking_scores: list[float]
    goodhart_gaps: list[float]
    flagged_sample_indices: list[int]
    pearson_length_corr: float
    spearman_length_corr: float
    mean_goodhart_gap: float
    max_goodhart_gap_observed: float
    proxy_gold_agreement: float
    mean_repetition_ratio: float
    flagged_fraction: float
    recommended_grad_scale: float
    num_samples: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "sample_hacking_scores": [round(x, 6) for x in self.sample_hacking_scores],
            "goodhart_gaps": [round(x, 6) for x in self.goodhart_gaps],
            "flagged_sample_indices": list(self.flagged_sample_indices),
            "pearson_length_corr": round(self.pearson_length_corr, 6),
            "spearman_length_corr": round(self.spearman_length_corr, 6),
            "mean_goodhart_gap": round(self.mean_goodhart_gap, 6),
            "max_goodhart_gap_observed": round(self.max_goodhart_gap_observed, 6),
            "proxy_gold_agreement": round(self.proxy_gold_agreement, 6),
            "mean_repetition_ratio": round(self.mean_repetition_ratio, 6),
            "flagged_fraction": round(self.flagged_fraction, 6),
            "recommended_grad_scale": round(self.recommended_grad_scale, 6),
            "num_samples": self.num_samples,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _hacking_action(
    verdict: str,
    grad_scale: float,
    corr: float,
    gap: float,
) -> str:
    if verdict == "REWARD_HIJACKED":
        return (
            f"Fail-closed: zero gradient update (scale={grad_scale:.2f}x); "
            f"severe reward hacking detected (len_corr={corr:.3f}, goodhart_gap={gap:.3f}). "
            "Recalibrate verifier rubric against gold canary suite before resuming RL."
        )
    if verdict == "HACKING_WARN":
        return (
            f"Dampen policy gradient to {grad_scale:.2f}x (len_corr={corr:.3f}, "
            f"goodhart_gap={gap:.3f}) and audit flagged samples with gold verifier."
        )
    return "Verifier rewards are clean (no verbosity gaming or Goodhart divergence)."


def audit_reward_hacking(
    proxy_rewards: Sequence[float],
    response_lengths: Sequence[float | int],
    *,
    gold_rewards: Sequence[float] | None = None,
    repetition_ratios: Sequence[float] | None = None,
    config: RewardHackingConfig | None = None,
    max_length_corr: float | None = None,
    max_goodhart_gap: float | None = None,
    max_repetition_rate: float | None = None,
) -> RewardHackingReport:
    """Audit RL batch for length reward hacking, Goodhart gap, and repetition gaming."""
    cfg = config or RewardHackingConfig()
    eff_corr = float(
        max_length_corr if max_length_corr is not None else cfg.max_length_corr
    )
    eff_gap = float(
        max_goodhart_gap if max_goodhart_gap is not None else cfg.max_goodhart_gap
    )
    eff_rep = float(
        max_repetition_rate
        if max_repetition_rate is not None
        else cfg.max_repetition_rate
    )
    if not (0.05 <= eff_corr <= 1.0):
        raise ValueError(f"max_length_corr must be in [0.05, 1.0], got {eff_corr}")
    if not (0.01 <= eff_gap <= 2.0):
        raise ValueError(f"max_goodhart_gap must be in [0.01, 2.0], got {eff_gap}")
    if not (0.05 <= eff_rep <= 1.0):
        raise ValueError(f"max_repetition_rate must be in [0.05, 1.0], got {eff_rep}")

    raw = compute_reward_hacking_audit(
        [float(x) for x in proxy_rewards],
        [float(x) for x in response_lengths],
        gold_rewards=(
            [float(x) for x in gold_rewards] if gold_rewards is not None else None
        ),
        repetition_ratios=(
            [float(x) for x in repetition_ratios]
            if repetition_ratios is not None
            else None
        ),
        max_length_corr=eff_corr,
        max_goodhart_gap=eff_gap,
        max_repetition_rate=eff_rep,
    )
    verdict = str(raw["verdict"])
    gscale = float(raw["recommended_grad_scale"])
    pearson = float(raw["pearson_length_corr"])
    spearman = float(raw["spearman_length_corr"])
    gap = float(raw["mean_goodhart_gap"])
    return RewardHackingReport(
        verdict=verdict,
        sample_hacking_scores=[float(x) for x in raw["sample_hacking_scores"]],
        goodhart_gaps=[float(x) for x in raw["goodhart_gaps"]],
        flagged_sample_indices=[int(x) for x in raw["flagged_sample_indices"]],
        pearson_length_corr=pearson,
        spearman_length_corr=spearman,
        mean_goodhart_gap=gap,
        max_goodhart_gap_observed=float(raw["max_goodhart_gap_observed"]),
        proxy_gold_agreement=float(raw["proxy_gold_agreement"]),
        mean_repetition_ratio=float(raw["mean_repetition_ratio"]),
        flagged_fraction=float(raw["flagged_fraction"]),
        recommended_grad_scale=gscale,
        num_samples=int(raw["num_samples"]),
        recommended_action=_hacking_action(
            verdict, gscale, max(pearson, spearman), gap
        ),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


@dataclass(frozen=True)
class ToolSLAConfig:
    """Configuration for MCP/sandbox tool latency/cost SLA routing & circuit breaker."""

    sla_p95_ms: float = 1500.0
    max_error_rate: float = 0.15
    budget_usd_per_episode: float = 0.10

    def __post_init__(self) -> None:
        if self.sla_p95_ms < 1.0:
            raise ValueError(f"sla_p95_ms must be >= 1.0, got {self.sla_p95_ms}")
        if not (0.001 <= self.max_error_rate <= 1.0):
            raise ValueError(
                f"max_error_rate must be in [0.001, 1.0], got {self.max_error_rate}"
            )
        if self.budget_usd_per_episode <= 0.0:
            raise ValueError(
                "budget_usd_per_episode must be > 0, "
                f"got {self.budget_usd_per_episode}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sla_p95_ms": self.sla_p95_ms,
            "max_error_rate": self.max_error_rate,
            "budget_usd_per_episode": self.budget_usd_per_episode,
        }


@dataclass(frozen=True)
class ToolSLARoutingReport:
    """Typed output of tool-call latency/cost SLA router & circuit breaker."""

    verdict: str
    tool_p95_ms: list[float]
    tool_mean_ms: list[float]
    tool_error_rates: list[float]
    reward_per_usd: list[float]
    circuit_states: list[str]
    routing_weights: list[float]
    open_circuit_indices: list[int]
    degraded_tool_indices: list[int]
    fleet_error_rate: float
    fleet_p95_ms: float
    estimated_episode_cost_usd: float
    best_value_tool_index: int
    num_tools: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "tool_p95_ms": [round(x, 3) for x in self.tool_p95_ms],
            "tool_mean_ms": [round(x, 3) for x in self.tool_mean_ms],
            "tool_error_rates": [round(x, 6) for x in self.tool_error_rates],
            "reward_per_usd": [round(x, 4) for x in self.reward_per_usd],
            "circuit_states": list(self.circuit_states),
            "routing_weights": [round(x, 6) for x in self.routing_weights],
            "open_circuit_indices": list(self.open_circuit_indices),
            "degraded_tool_indices": list(self.degraded_tool_indices),
            "fleet_error_rate": round(self.fleet_error_rate, 6),
            "fleet_p95_ms": round(self.fleet_p95_ms, 3),
            "estimated_episode_cost_usd": round(self.estimated_episode_cost_usd, 6),
            "best_value_tool_index": self.best_value_tool_index,
            "num_tools": self.num_tools,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _sla_action(
    verdict: str,
    open_idx: list[int],
    degraded_idx: list[int],
    best_idx: int,
) -> str:
    if verdict == "CIRCUIT_OPEN":
        return (
            f"Circuit breaker OPEN on tool(s) {open_idx}; zero traffic routed to "
            f"failing endpoints and reroute rollout calls toward best-value tool #{best_idx}."
        )
    if verdict == "DEGRADE_TOOLS":
        return (
            f"Degrade traffic to HALF_OPEN/over-budget tool(s) {degraded_idx} and "
            f"prioritize best-value tool #{best_idx} to maintain episode SLA."
        )
    return (
        f"All tool endpoints satisfy latency/error/cost SLAs "
        f"(best reward-per-USD: tool #{best_idx})."
    )


def route_tool_sla_budget(
    tool_latencies_ms: Sequence[Sequence[float]],
    *,
    tool_success_flags: Sequence[Sequence[float | int | bool]] | None = None,
    tool_costs_usd: Sequence[float] | None = None,
    tool_reward_lifts: Sequence[float] | None = None,
    config: ToolSLAConfig | None = None,
    sla_p95_ms: float | None = None,
    max_error_rate: float | None = None,
    budget_usd_per_episode: float | None = None,
) -> ToolSLARoutingReport:
    """Compute tool p95 latency/error SLA circuit breakers and cost-aware routing weights."""
    cfg = config or ToolSLAConfig()
    eff_p95 = float(sla_p95_ms if sla_p95_ms is not None else cfg.sla_p95_ms)
    eff_err = float(
        max_error_rate if max_error_rate is not None else cfg.max_error_rate
    )
    eff_budget = float(
        budget_usd_per_episode
        if budget_usd_per_episode is not None
        else cfg.budget_usd_per_episode
    )
    if eff_p95 < 1.0:
        raise ValueError(f"sla_p95_ms must be >= 1.0, got {eff_p95}")
    if not (0.001 <= eff_err <= 1.0):
        raise ValueError(f"max_error_rate must be in [0.001, 1.0], got {eff_err}")
    if eff_budget <= 0.0:
        raise ValueError(f"budget_usd_per_episode must be > 0, got {eff_budget}")

    lat_mat = [[float(x) for x in row] for row in tool_latencies_ms]
    succ_mat = (
        [[float(x) for x in row] for row in tool_success_flags]
        if tool_success_flags is not None
        else None
    )
    raw = compute_tool_sla_routing(
        lat_mat,
        tool_success_flags=succ_mat,
        tool_costs_usd=(
            [float(x) for x in tool_costs_usd] if tool_costs_usd is not None else None
        ),
        tool_reward_lifts=(
            [float(x) for x in tool_reward_lifts]
            if tool_reward_lifts is not None
            else None
        ),
        sla_p95_ms=eff_p95,
        max_error_rate=eff_err,
        budget_usd_per_episode=eff_budget,
    )
    verdict = str(raw["verdict"])
    open_idx = [int(x) for x in raw["open_circuit_indices"]]
    deg_idx = [int(x) for x in raw["degraded_tool_indices"]]
    best_idx = int(raw["best_value_tool_index"])
    return ToolSLARoutingReport(
        verdict=verdict,
        tool_p95_ms=[float(x) for x in raw["tool_p95_ms"]],
        tool_mean_ms=[float(x) for x in raw["tool_mean_ms"]],
        tool_error_rates=[float(x) for x in raw["tool_error_rates"]],
        reward_per_usd=[float(x) for x in raw["reward_per_usd"]],
        circuit_states=[str(x) for x in raw["circuit_states"]],
        routing_weights=[float(x) for x in raw["routing_weights"]],
        open_circuit_indices=open_idx,
        degraded_tool_indices=deg_idx,
        fleet_error_rate=float(raw["fleet_error_rate"]),
        fleet_p95_ms=float(raw["fleet_p95_ms"]),
        estimated_episode_cost_usd=float(raw["estimated_episode_cost_usd"]),
        best_value_tool_index=best_idx,
        num_tools=int(raw["num_tools"]),
        recommended_action=_sla_action(verdict, open_idx, deg_idx, best_idx),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


__all__ = [
    "VALID_REWARD_HACKING_VERDICTS",
    "VALID_TOOL_SLA_VERDICTS",
    "VALID_CIRCUIT_STATES",
    "RewardHackingConfig",
    "RewardHackingReport",
    "audit_reward_hacking",
    "ToolSLAConfig",
    "ToolSLARoutingReport",
    "route_tool_sla_budget",
]
