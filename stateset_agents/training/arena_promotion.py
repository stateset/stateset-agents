"""Bradley-Terry Elo Arena Rating, Paired Bootstrap Promotion Gate & Online Domain-Mix Balancing.

All public APIs avoid eager ``torch`` imports and delegate batch math to
``stateset_agents.core.rust_accelerator`` (``stateset_rl_core`` v0.9.0) with
bit-exact Python/NumPy fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArenaMatch:
    """One pairwise evaluation match between two models or checkpoints."""

    model_a: str
    model_b: str
    winner: str = "tie"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not str(self.model_a).strip() or not str(self.model_b).strip():
            raise ValueError("ArenaMatch model_a and model_b must be non-empty")
        w = float(self.weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError("ArenaMatch.weight must be finite and > 0.0")
        win_norm = str(self.winner).strip()
        if win_norm not in ("a", "b", "tie", self.model_a, self.model_b):
            raise ValueError(
                "ArenaMatch.winner must be 'a', 'b', 'tie', model_a, or model_b"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_arena_ratings(
    model_ids: Sequence[str],
    matches: Sequence[ArenaMatch | Mapping[str, Any]],
    *,
    init_elo: float = 1500.0,
    max_iters: int = 200,
    prior: float = 1e-3,
) -> dict[str, Any]:
    """Compute Bradley-Terry Elo ratings with 95% Fisher CIs over pairwise arena matches."""
    from stateset_agents.core import rust_accelerator

    models = [str(m).strip() for m in model_ids if str(m).strip()]
    if len(set(models)) != len(models):
        raise ValueError("model_ids must be unique")
    m = len(models)
    if m == 0:
        return {
            "num_models": 0,
            "champion_id": None,
            "leaderboard": [],
            "converged": True,
            "iterations": 0,
            "rust_accelerated": rust_accelerator.is_rust_available(),
        }

    idx_map = {name: i for i, name in enumerate(models)}
    wins: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((m, m), dtype=np.float64)
    ties: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((m, m), dtype=np.float64)
    match_count = 0

    for item in matches:
        if isinstance(item, ArenaMatch):
            ma, mb, win_raw, wt = item.model_a, item.model_b, item.winner, item.weight
        else:
            ma = str(item.get("model_a", "")).strip()
            mb = str(item.get("model_b", "")).strip()
            win_raw = str(item.get("winner", "tie")).strip()
            wt = float(item.get("weight", 1.0))
        if ma not in idx_map or mb not in idx_map or ma == mb:
            continue
        ia, ib = idx_map[ma], idx_map[mb]
        wt_c = max(0.0, wt if math.isfinite(wt) else 0.0)
        if wt_c <= 0.0:
            continue
        match_count += 1
        if win_raw in ("a", ma):
            wins[ia, ib] += wt_c
        elif win_raw in ("b", mb):
            wins[ib, ia] += wt_c
        else:
            ties[ia, ib] += wt_c
            ties[ib, ia] += wt_c

    raw = rust_accelerator.compute_bradley_terry_ratings(
        wins,
        ties,
        max_iters=int(max_iters),
        init_elo=float(init_elo),
        prior=float(prior),
    )
    ranking = [int(i) for i in raw["ranking_indices"]]
    leaderboard = [
        {
            "rank": pos + 1,
            "model_id": models[idx],
            "elo": round(float(raw["elo_ratings"][idx]), 2),
            "elo_se": round(float(raw["elo_se"][idx]), 2),
            "elo_ci_low": round(float(raw["elo_ci_low"][idx]), 2),
            "elo_ci_high": round(float(raw["elo_ci_high"][idx]), 2),
            "win_rate": round(float(raw["win_rates"][idx]), 4),
            "total_matches": round(float(raw["total_matches"][idx]), 2),
        }
        for pos, idx in enumerate(ranking)
    ]
    champ_idx = int(raw["champion_index"])
    return {
        "num_models": m,
        "num_matches": match_count,
        "champion_id": models[champ_idx],
        "leaderboard": leaderboard,
        "converged": bool(raw["converged"]),
        "iterations": int(raw["iterations"]),
        "rust_accelerated": bool(raw["rust_accelerated"]),
    }


@dataclass(frozen=True)
class PromotionGateConfig:
    """Fail-closed statistical deployment gate thresholds."""

    num_resamples: int = 2000
    alpha: float = 0.05
    min_lift: float = 0.0
    max_regression_rate: float = 0.10
    severe_regression_threshold: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_resamples < 1:
            raise ValueError("num_resamples must be >= 1")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0 or self.alpha >= 1.0:
            raise ValueError("alpha must be finite and in (0.0, 1.0)")
        if (
            not math.isfinite(self.max_regression_rate)
            or self.max_regression_rate < 0.0
            or self.max_regression_rate > 1.0
        ):
            raise ValueError("max_regression_rate must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_promotion_gate(
    candidate_scores: Sequence[float] | np.ndarray,
    baseline_scores: Sequence[float] | np.ndarray,
    *,
    config: PromotionGateConfig | None = None,
) -> dict[str, Any]:
    """Run deterministic SplitMix64 paired bootstrap promotion gating via Rust ``v0.9.0``."""
    from stateset_agents.core import rust_accelerator

    cfg = config or PromotionGateConfig()
    raw = rust_accelerator.compute_paired_bootstrap_promotion(
        np.asarray(candidate_scores, dtype=np.float64),
        np.asarray(baseline_scores, dtype=np.float64),
        num_resamples=cfg.num_resamples,
        alpha=cfg.alpha,
        min_lift=cfg.min_lift,
        max_regression_rate=cfg.max_regression_rate,
        severe_regression_threshold=cfg.severe_regression_threshold,
        seed=cfg.seed,
    )
    return {
        "mean_lift": round(float(raw["mean_lift"]), 6),
        "std_lift": round(float(raw["std_lift"]), 6),
        "cohens_d": round(float(raw["cohens_d"]), 6),
        "ci_low": round(float(raw["ci_low"]), 6),
        "ci_high": round(float(raw["ci_high"]), 6),
        "p_value_greater": round(float(raw["p_value_greater"]), 6),
        "win_rate": round(float(raw["win_rate"]), 6),
        "tie_rate": round(float(raw["tie_rate"]), 6),
        "loss_rate": round(float(raw["loss_rate"]), 6),
        "severe_regression_rate": round(float(raw["severe_regression_rate"]), 6),
        "verdict": str(raw["verdict"]),
        "num_samples": int(raw["num_samples"]),
        "num_resamples": int(raw["num_resamples"]),
        "rust_accelerated": bool(raw["rust_accelerated"]),
    }


class OnlineDataMixController:
    """Multiplicative-weights online domain-mix controller with anti-forgetting floor.

    Shifts rollout sampling weights toward domains exhibiting the highest positive
    learning progress (reward gain per round) while enforcing a strict minimum
    floor weight on every domain so mastered skills do not regress.
    """

    def __init__(
        self,
        domains: Sequence[str],
        *,
        eta: float = 0.5,
        min_weight: float = 0.10,
    ) -> None:
        doms = [str(d).strip() for d in domains if str(d).strip()]
        if not doms:
            raise ValueError("OnlineDataMixController requires at least one domain")
        if len(set(doms)) != len(doms):
            raise ValueError("OnlineDataMixController domain names must be unique")
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and >= 0.0")
        max_floor = 1.0 / float(len(doms))
        if (
            not math.isfinite(min_weight)
            or min_weight < 0.0
            or min_weight > max_floor + 1e-12
        ):
            raise ValueError(
                f"min_weight must be in [0.0, {max_floor:.4f}] for {len(doms)} domains"
            )
        self.domains: tuple[str, ...] = tuple(doms)
        self.eta = float(eta)
        self.min_weight = float(min(min_weight, max_floor))
        uniform = 1.0 / float(len(self.domains))
        self.weights: dict[str, float] = dict.fromkeys(self.domains, uniform)
        self._last_rewards: dict[str, float] = {}
        self.history: list[dict[str, float]] = []

    def update(self, domain_rewards: Mapping[str, float]) -> dict[str, float]:
        """Update domain sampling weights from observed per-domain mean rewards."""
        gains: dict[str, float] = {}
        for d in self.domains:
            if d in domain_rewards and math.isfinite(float(domain_rewards[d])):
                cur = float(domain_rewards[d])
                prev = self._last_rewards.get(d)
                gains[d] = (cur - prev) if prev is not None else 0.0
                self._last_rewards[d] = cur
            else:
                gains[d] = 0.0

        # Exponential-weights update over clipped learning gains
        unnorm: dict[str, float] = {}
        for d in self.domains:
            g_clip = max(-2.0, min(2.0, gains[d]))
            unnorm[d] = self.weights[d] * math.exp(self.eta * g_clip)
        total = sum(unnorm.values())
        if total <= 1e-12:
            raw_w = {d: 1.0 / float(len(self.domains)) for d in self.domains}
        else:
            raw_w = {d: v / total for d, v in unnorm.items()}

        # Project onto floor simplex: w_i = min_w + (1 - K * min_w) * raw_w_i
        rem = max(0.0, 1.0 - self.min_weight * float(len(self.domains)))
        self.weights = {d: self.min_weight + rem * raw_w[d] for d in self.domains}
        snap = {d: round(v, 6) for d, v in self.weights.items()}
        self.history.append(snap)
        return dict(self.weights)

    def summary(self) -> dict[str, Any]:
        top_dom = max(self.domains, key=lambda d: self.weights[d])
        return {
            "steps": len(self.history),
            "top_domain": top_dom,
            "weights": {d: round(v, 6) for d, v in self.weights.items()},
            "min_weight": round(self.min_weight, 6),
        }


__all__ = [
    "ArenaMatch",
    "OnlineDataMixController",
    "PromotionGateConfig",
    "compute_arena_ratings",
    "evaluate_promotion_gate",
]
