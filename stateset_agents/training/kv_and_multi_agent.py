"""KV-Cache Prefix-Sharing Rollout Scheduler & Multi-Agent Tool-Dependency Credit Attribution.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.14.0 (30-kernel milestone) with
bit-exact NumPy/Python fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_kv_cache_prefix_schedule,
    compute_multi_agent_credit,
)

VALID_KV_SCHEDULE_VERDICTS: tuple[str, ...] = (
    "KV_HEALTHY",
    "THROTTLE_CONCURRENCY",
    "EVICT_OR_PREEMPT",
)

VALID_MULTI_AGENT_VERDICTS: tuple[str, ...] = (
    "BALANCED_TEAM",
    "FREE_RIDER_WARN",
    "BOTTLENECK_COLLAPSE",
)


@dataclass(frozen=True)
class KVCacheScheduleConfig:
    """Configuration for PagedAttention KV-cache prefix-sharing rollout scheduling."""

    kv_bytes_per_token: float = 131072.0
    kv_budget_gb: float = 32.0
    warn_utilization: float = 0.75
    critical_utilization: float = 0.90

    def __post_init__(self) -> None:
        if self.kv_bytes_per_token < 1.0:
            raise ValueError(
                f"kv_bytes_per_token must be >= 1, got {self.kv_bytes_per_token}"
            )
        if self.kv_budget_gb <= 0.0:
            raise ValueError(f"kv_budget_gb must be > 0, got {self.kv_budget_gb}")
        if not (0.1 <= self.warn_utilization <= 1.0):
            raise ValueError(
                f"warn_utilization must be in [0.1, 1.0], got {self.warn_utilization}"
            )
        if not (self.warn_utilization <= self.critical_utilization <= 1.0):
            raise ValueError(
                f"critical_utilization must be in [warn_utilization, 1.0], got {self.critical_utilization}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_budget_gb": self.kv_budget_gb,
            "warn_utilization": self.warn_utilization,
            "critical_utilization": self.critical_utilization,
        }


@dataclass(frozen=True)
class KVCacheScheduleReport:
    """Typed output of PagedAttention KV-cache prefix-sharing & memory pressure scheduler."""

    verdict: str
    raw_tokens: list[float]
    effective_tokens: list[float]
    saved_tokens: list[float]
    raw_kv_gb: float
    effective_kv_gb: float
    prefix_saved_gb: float
    prefix_sharing_ratio: float
    raw_utilization: float
    effective_utilization: float
    unique_prefix_groups: int
    max_safe_concurrency: int
    recommended_batch_scale: float
    num_rollouts: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "raw_tokens": [round(x, 4) for x in self.raw_tokens],
            "effective_tokens": [round(x, 4) for x in self.effective_tokens],
            "saved_tokens": [round(x, 4) for x in self.saved_tokens],
            "raw_kv_gb": round(self.raw_kv_gb, 6),
            "effective_kv_gb": round(self.effective_kv_gb, 6),
            "prefix_saved_gb": round(self.prefix_saved_gb, 6),
            "prefix_sharing_ratio": round(self.prefix_sharing_ratio, 6),
            "raw_utilization": round(self.raw_utilization, 6),
            "effective_utilization": round(self.effective_utilization, 6),
            "unique_prefix_groups": self.unique_prefix_groups,
            "max_safe_concurrency": self.max_safe_concurrency,
            "recommended_batch_scale": round(self.recommended_batch_scale, 6),
            "num_rollouts": self.num_rollouts,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _kv_action(verdict: str, batch_scale: float, safe_conc: int) -> str:
    if verdict == "EVICT_OR_PREEMPT":
        return (
            f"Preempt lowest-priority rollouts or scale batch to {batch_scale:.2f}x "
            f"(max safe concurrency={safe_conc}) and group prompts for radix/prefix KV sharing."
        )
    if verdict == "THROTTLE_CONCURRENCY":
        return (
            f"Throttle new rollout admission to {batch_scale:.2f}x "
            f"(max safe concurrency={safe_conc}) to prevent KV-cache eviction thrashing."
        )
    return (
        f"KV-cache headroom is healthy (max safe concurrency={safe_conc}); "
        "continue full rollout throughput."
    )


def schedule_kv_cache_rollouts(
    prompt_tokens: Sequence[float | int],
    completion_tokens: Sequence[float | int],
    *,
    prefix_group_ids: Sequence[int] | None = None,
    config: KVCacheScheduleConfig | None = None,
    kv_bytes_per_token: float | None = None,
    kv_budget_gb: float | None = None,
    warn_utilization: float | None = None,
    critical_utilization: float | None = None,
) -> KVCacheScheduleReport:
    """Evaluate KV-cache memory pressure, shared-prefix VRAM savings, and safe concurrency."""
    cfg = config or KVCacheScheduleConfig()
    eff_bpt = float(
        kv_bytes_per_token if kv_bytes_per_token is not None else cfg.kv_bytes_per_token
    )
    eff_gb = float(kv_budget_gb if kv_budget_gb is not None else cfg.kv_budget_gb)
    eff_warn = float(
        warn_utilization if warn_utilization is not None else cfg.warn_utilization
    )
    eff_crit = float(
        critical_utilization
        if critical_utilization is not None
        else cfg.critical_utilization
    )

    if eff_bpt < 1.0:
        raise ValueError(f"kv_bytes_per_token must be >= 1, got {eff_bpt}")
    if eff_gb <= 0.0:
        raise ValueError(f"kv_budget_gb must be > 0, got {eff_gb}")

    p_list = [float(x) for x in prompt_tokens]
    c_list = [float(x) for x in completion_tokens]
    if len(p_list) != len(c_list):
        raise ValueError(
            f"prompt_tokens length ({len(p_list)}) must match completion_tokens length ({len(c_list)})"
        )
    g_list = (
        [int(x) for x in prefix_group_ids] if prefix_group_ids is not None else None
    )
    if g_list is not None and len(g_list) != len(p_list):
        raise ValueError(
            f"prefix_group_ids length ({len(g_list)}) must match prompt_tokens length ({len(p_list)})"
        )

    raw = compute_kv_cache_prefix_schedule(
        p_list,
        c_list,
        prefix_group_ids=g_list,
        kv_bytes_per_token=eff_bpt,
        kv_budget_gb=eff_gb,
        warn_utilization=eff_warn,
        critical_utilization=eff_crit,
    )
    verdict = str(raw["verdict"])
    scale = float(raw["recommended_batch_scale"])
    safe_c = int(raw["max_safe_concurrency"])
    return KVCacheScheduleReport(
        verdict=verdict,
        raw_tokens=[float(x) for x in raw["raw_tokens"]],
        effective_tokens=[float(x) for x in raw["effective_tokens"]],
        saved_tokens=[float(x) for x in raw["saved_tokens"]],
        raw_kv_gb=float(raw["raw_kv_gb"]),
        effective_kv_gb=float(raw["effective_kv_gb"]),
        prefix_saved_gb=float(raw["prefix_saved_gb"]),
        prefix_sharing_ratio=float(raw["prefix_sharing_ratio"]),
        raw_utilization=float(raw["raw_utilization"]),
        effective_utilization=float(raw["effective_utilization"]),
        unique_prefix_groups=int(raw["unique_prefix_groups"]),
        max_safe_concurrency=safe_c,
        recommended_batch_scale=scale,
        num_rollouts=int(raw["num_rollouts"]),
        recommended_action=_kv_action(verdict, scale, safe_c),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class MultiAgentCreditConfig:
    """Configuration for multi-agent tool-dependency credit attribution & free-rider guard."""

    dependency_prop_alpha: float = 0.50
    team_weight: float = 0.60
    free_rider_threshold: float = 0.05

    def __post_init__(self) -> None:
        if not (0.0 <= self.dependency_prop_alpha <= 1.0):
            raise ValueError(
                f"dependency_prop_alpha must be in [0, 1], got {self.dependency_prop_alpha}"
            )
        if not (0.0 <= self.team_weight <= 1.0):
            raise ValueError(f"team_weight must be in [0, 1], got {self.team_weight}")
        if not (0.0 <= self.free_rider_threshold <= 0.5):
            raise ValueError(
                f"free_rider_threshold must be in [0, 0.5], got {self.free_rider_threshold}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dependency_prop_alpha": self.dependency_prop_alpha,
            "team_weight": self.team_weight,
            "free_rider_threshold": self.free_rider_threshold,
        }


@dataclass(frozen=True)
class MultiAgentCreditReport:
    """Typed output of multi-agent tool-dependency credit attribution."""

    verdict: str
    credit_shares: list[float]
    agent_credits: list[float]
    agent_advantages: list[float]
    upstream_influence: list[float]
    cost_adjusted_efficiency: list[float]
    credit_gini: float
    credit_entropy: float
    free_rider_indices: list[int] = field(default_factory=list)
    bottleneck_agent_index: int = 0
    num_agents: int = 0
    recommended_action: str = ""
    rust_accelerated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "credit_shares": [round(x, 6) for x in self.credit_shares],
            "agent_credits": [round(x, 6) for x in self.agent_credits],
            "agent_advantages": [round(x, 6) for x in self.agent_advantages],
            "upstream_influence": [round(x, 6) for x in self.upstream_influence],
            "cost_adjusted_efficiency": [
                round(x, 6) for x in self.cost_adjusted_efficiency
            ],
            "credit_gini": round(self.credit_gini, 6),
            "credit_entropy": round(self.credit_entropy, 6),
            "free_rider_indices": list(self.free_rider_indices),
            "bottleneck_agent_index": self.bottleneck_agent_index,
            "num_agents": self.num_agents,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _multi_agent_action(verdict: str, bottleneck: int, free_riders: list[int]) -> str:
    if verdict == "BOTTLENECK_COLLAPSE":
        return (
            f"Agent #{bottleneck} dominates team credit; rebalance task delegation and "
            "apply per-agent dependency-attributed advantages to prevent specialist collapse."
        )
    if verdict == "FREE_RIDER_WARN":
        return (
            f"Free-riding detected on agent(s) {free_riders}; reduce shared team_weight "
            "or prune redundant specialist roles."
        )
    return "Multi-agent credit distribution is balanced across all specialist roles."


def attribute_multi_agent_credit(
    agent_local_rewards: Sequence[float],
    *,
    dependency_matrix: Sequence[Sequence[float]] | None = None,
    team_reward: float = 1.0,
    agent_token_costs: Sequence[float | int] | None = None,
    config: MultiAgentCreditConfig | None = None,
    dependency_prop_alpha: float | None = None,
    team_weight: float | None = None,
    free_rider_threshold: float | None = None,
) -> MultiAgentCreditReport:
    """Attribute multi-agent RL credit across a cooperating tool-dependency DAG."""
    cfg = config or MultiAgentCreditConfig()
    eff_alpha = float(
        dependency_prop_alpha
        if dependency_prop_alpha is not None
        else cfg.dependency_prop_alpha
    )
    eff_tw = float(team_weight if team_weight is not None else cfg.team_weight)
    eff_fr = float(
        free_rider_threshold
        if free_rider_threshold is not None
        else cfg.free_rider_threshold
    )

    loc_list = [float(x) for x in agent_local_rewards]
    dep_rows = (
        [[float(v) for v in row] for row in dependency_matrix]
        if dependency_matrix is not None
        else None
    )
    cost_list = (
        [float(x) for x in agent_token_costs] if agent_token_costs is not None else None
    )

    raw = compute_multi_agent_credit(
        loc_list,
        dependency_matrix=dep_rows,
        team_reward=float(team_reward),
        agent_token_costs=cost_list,
        dependency_prop_alpha=eff_alpha,
        team_weight=eff_tw,
        free_rider_threshold=eff_fr,
    )
    verdict = str(raw["verdict"])
    fr_idx = [int(i) for i in raw["free_rider_indices"]]
    b_idx = int(raw["bottleneck_agent_index"])
    return MultiAgentCreditReport(
        verdict=verdict,
        credit_shares=[float(x) for x in raw["credit_shares"]],
        agent_credits=[float(x) for x in raw["agent_credits"]],
        agent_advantages=[float(x) for x in raw["agent_advantages"]],
        upstream_influence=[float(x) for x in raw["upstream_influence"]],
        cost_adjusted_efficiency=[float(x) for x in raw["cost_adjusted_efficiency"]],
        credit_gini=float(raw["credit_gini"]),
        credit_entropy=float(raw["credit_entropy"]),
        free_rider_indices=fr_idx,
        bottleneck_agent_index=b_idx,
        num_agents=int(raw["num_agents"]),
        recommended_action=_multi_agent_action(verdict, b_idx, fr_idx),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


__all__ = [
    "VALID_KV_SCHEDULE_VERDICTS",
    "VALID_MULTI_AGENT_VERDICTS",
    "KVCacheScheduleConfig",
    "KVCacheScheduleReport",
    "schedule_kv_cache_rollouts",
    "MultiAgentCreditConfig",
    "MultiAgentCreditReport",
    "attribute_multi_agent_credit",
]
