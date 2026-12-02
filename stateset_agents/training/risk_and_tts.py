"""Risk-Sensitive CVaR RL, Adaptive KL Trust-Region Control & Test-Time Compute Scaling.

All public APIs avoid eager ``torch`` imports and delegate batch computation to
``stateset_agents.core.rust_accelerator`` (``stateset_rl_core`` v0.8.0) with
bit-exact Python/NumPy fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CVaRConfig:
    """Configuration for Rockafellar-Uryasev CVaR tail-risk-sensitive RL advantages."""

    alpha: float = 0.25
    risk_weight: float = 0.50
    normalize_std: bool = False

    def __post_init__(self) -> None:
        a = float(self.alpha)
        b = float(self.risk_weight)
        if not math.isfinite(a) or a <= 0.0 or a > 1.0:
            raise ValueError("CVaRConfig.alpha must be finite and in (0.0, 1.0]")
        if not math.isfinite(b) or b < 0.0 or b > 1.0:
            raise ValueError("CVaRConfig.risk_weight must be finite and in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CVaRResult:
    """Output of grouped CVaR tail-risk-sensitive advantage calculation."""

    advantages: tuple[float, ...]
    group_means: tuple[float, ...]
    group_cvars: tuple[float, ...]
    group_blended_scores: tuple[float, ...]
    mean_reward: float
    mean_cvar: float
    tail_shortfall: float
    num_groups: int
    num_samples: int
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "advantages": [round(v, 6) for v in self.advantages],
            "group_means": [round(v, 6) for v in self.group_means],
            "group_cvars": [round(v, 6) for v in self.group_cvars],
            "group_blended_scores": [round(v, 6) for v in self.group_blended_scores],
            "mean_reward": round(self.mean_reward, 6),
            "mean_cvar": round(self.mean_cvar, 6),
            "tail_shortfall": round(self.tail_shortfall, 6),
            "num_groups": self.num_groups,
            "num_samples": self.num_samples,
            "rust_accelerated": self.rust_accelerated,
        }


def compute_cvar_advantages(
    rewards: Sequence[float] | np.ndarray,
    group_sizes: Sequence[int] | np.ndarray | None = None,
    *,
    alpha: float = 0.25,
    risk_weight: float = 0.50,
    normalize_std: bool = False,
) -> CVaRResult:
    """Compute grouped CVaR tail-risk zero-sum advantages via Rust ``v0.8.0``."""
    from stateset_agents.core import rust_accelerator

    cfg = CVaRConfig(
        alpha=float(alpha),
        risk_weight=float(risk_weight),
        normalize_std=bool(normalize_std),
    )
    raw = rust_accelerator.compute_cvar_risk_advantages(
        np.asarray(rewards, dtype=np.float64),
        (np.asarray(group_sizes, dtype=np.int64) if group_sizes is not None else None),
        alpha=cfg.alpha,
        risk_weight=cfg.risk_weight,
        normalize_std=cfg.normalize_std,
    )
    adv_arr = np.asarray(raw["advantages"], dtype=np.float64)
    return CVaRResult(
        advantages=tuple(float(v) for v in adv_arr.tolist()),
        group_means=tuple(float(v) for v in raw["group_means"]),
        group_cvars=tuple(float(v) for v in raw["group_cvars"]),
        group_blended_scores=tuple(float(v) for v in raw["group_blended_scores"]),
        mean_reward=float(raw["mean_reward"]),
        mean_cvar=float(raw["mean_cvar"]),
        tail_shortfall=float(raw["tail_shortfall"]),
        num_groups=int(raw["num_groups"]),
        num_samples=int(raw["num_samples"]),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


class AdaptiveKLController:
    """Proportional trust-region KL controller for online RL stability.

    Adjusts ``kl_coef`` multiplicatively when live KL divergence leaves the
    ``[target_kl * (1 - deadband), target_kl * (1 + deadband)]`` band:
    escalates ``kl_coef`` when policy drift exceeds target KL, and relaxes
    ``kl_coef`` when KL stays well below target so exploration is not choked.
    """

    def __init__(
        self,
        *,
        init_kl_coef: float = 0.05,
        target_kl: float = 0.02,
        min_kl_coef: float = 1e-4,
        max_kl_coef: float = 1.0,
        horizon: float = 5.0,
        deadband_ratio: float = 0.10,
    ) -> None:
        if not math.isfinite(target_kl) or target_kl <= 0.0:
            raise ValueError("target_kl must be finite and > 0.0")
        if not math.isfinite(min_kl_coef) or min_kl_coef <= 0.0:
            raise ValueError("min_kl_coef must be finite and > 0.0")
        if not math.isfinite(max_kl_coef) or max_kl_coef < min_kl_coef:
            raise ValueError("max_kl_coef must be finite and >= min_kl_coef")
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError("horizon must be finite and > 0.0")
        if not math.isfinite(deadband_ratio) or deadband_ratio < 0.0:
            raise ValueError("deadband_ratio must be finite and >= 0.0")

        self.target_kl = float(target_kl)
        self.min_kl_coef = float(min_kl_coef)
        self.max_kl_coef = float(max_kl_coef)
        self.horizon = float(horizon)
        self.deadband_ratio = float(deadband_ratio)
        self.kl_coef = min(self.max_kl_coef, max(self.min_kl_coef, float(init_kl_coef)))
        self.history: list[dict[str, Any]] = []
        self._increase_events = 0
        self._relax_events = 0

    def update(self, current_kl: float) -> dict[str, Any]:
        """Update ``kl_coef`` from observed batch KL divergence."""
        kl = max(0.0, float(current_kl) if math.isfinite(float(current_kl)) else 0.0)
        before = self.kl_coef
        rel_err = (kl - self.target_kl) / self.target_kl

        if abs(rel_err) <= self.deadband_ratio:
            action = "HOLD"
            scale = 1.0
        else:
            # Smooth bounded proportional adjustment clamped to [-0.5, +1.0]
            clipped_err = max(-0.5, min(1.0, rel_err))
            scale = 1.0 + clipped_err / max(1.0, self.horizon / 5.0)
            scale = max(0.5, min(2.0, scale))
            if rel_err > 0.0:
                action = "INCREASE_KL_PENALTY"
                self._increase_events += 1
            else:
                action = "RELAX_KL_PENALTY"
                self._relax_events += 1

        self.kl_coef = min(self.max_kl_coef, max(self.min_kl_coef, before * scale))
        rec = {
            "current_kl": round(kl, 6),
            "target_kl": round(self.target_kl, 6),
            "kl_coef_before": round(before, 6),
            "kl_coef_after": round(self.kl_coef, 6),
            "scale_factor": round(scale, 6),
            "action": action,
        }
        self.history.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        return {
            "steps": len(self.history),
            "target_kl": round(self.target_kl, 6),
            "current_kl_coef": round(self.kl_coef, 6),
            "increase_events": self._increase_events,
            "relax_events": self._relax_events,
            "last_action": self.history[-1]["action"] if self.history else "HOLD",
        }


def evaluate_test_time_scaling(
    candidate_scores: Sequence[Sequence[float]] | np.ndarray,
    verifier_labels: Sequence[Sequence[float]] | np.ndarray,
    *,
    ns: Sequence[int] = (1, 2, 4, 8),
    num_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate exact Best-of-N test-time scaling curves and verifier calibration via Rust ``v0.8.0``."""
    from stateset_agents.core import rust_accelerator

    n_list = [max(1, int(v)) for v in ns]
    if not n_list:
        raise ValueError("ns must contain at least one positive sample budget")
    raw = rust_accelerator.compute_test_time_scaling_metrics(
        np.asarray(candidate_scores, dtype=np.float64),
        np.asarray(verifier_labels, dtype=np.float64),
        n_list,
        num_bins=max(1, int(num_bins)),
    )
    return {
        "ns": [int(v) for v in raw["ns"]],
        "best_of_n_scores": [round(float(v), 6) for v in raw["best_of_n_scores"]],
        "oracle_scores": [round(float(v), 6) for v in raw["oracle_scores"]],
        "reranker_lifts": [round(float(v), 6) for v in raw["reranker_lifts"]],
        "eligible_counts": [int(v) for v in raw["eligible_counts"]],
        "mean_pass_at_1": round(float(raw["mean_pass_at_1"]), 6),
        "ece": round(float(raw["ece"]), 6),
        "brier_score": round(float(raw["brier_score"]), 6),
        "aurc": round(float(raw["aurc"]), 6),
        "num_tasks": int(raw["num_tasks"]),
        "num_candidates": int(raw["num_candidates"]),
        "rust_accelerated": bool(raw["rust_accelerated"]),
    }


def select_best_of_n_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "score",
    answer_key: str | None = None,
    id_key: str = "id",
    mode: str = "best_of_n",
) -> dict[str, Any]:
    """Select the winning test-time candidate via Best-of-N reranking or reward-weighted majority vote."""
    cand_list = list(candidates)
    if not cand_list:
        return {
            "mode": mode,
            "selected_index": -1,
            "selected_id": None,
            "selected_score": 0.0,
            "selected_answer": None,
            "num_candidates": 0,
        }

    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("best_of_n", "weighted_majority"):
        raise ValueError("mode must be 'best_of_n' or 'weighted_majority'")

    scores: list[float] = []
    for c in cand_list:
        raw_s = float(c.get(score_key, 0.0))
        scores.append(raw_s if math.isfinite(raw_s) else 0.0)

    if mode_norm == "weighted_majority" and answer_key is not None:
        cluster_weights: dict[str, float] = {}
        cluster_best_idx: dict[str, int] = {}
        for idx, c in enumerate(cand_list):
            ans = str(c.get(answer_key, "")).strip()
            w = max(1e-6, scores[idx])
            cluster_weights[ans] = cluster_weights.get(ans, 0.0) + w
            if (
                ans not in cluster_best_idx
                or scores[idx] > scores[cluster_best_idx[ans]]
            ):
                cluster_best_idx[ans] = idx
        best_ans = max(
            cluster_weights.keys(),
            key=lambda a: (cluster_weights[a], scores[cluster_best_idx[a]]),
        )
        best_idx = cluster_best_idx[best_ans]
        return {
            "mode": "weighted_majority",
            "selected_index": best_idx,
            "selected_id": str(
                cand_list[best_idx].get(id_key, f"candidate_{best_idx}")
            ),
            "selected_score": round(scores[best_idx], 6),
            "selected_answer": best_ans,
            "cluster_weight": round(cluster_weights[best_ans], 6),
            "num_candidates": len(cand_list),
        }

    best_idx = max(range(len(cand_list)), key=lambda i: (scores[i], -i))
    return {
        "mode": "best_of_n",
        "selected_index": best_idx,
        "selected_id": str(cand_list[best_idx].get(id_key, f"candidate_{best_idx}")),
        "selected_score": round(scores[best_idx], 6),
        "selected_answer": (
            str(cand_list[best_idx].get(answer_key, ""))
            if answer_key is not None
            else None
        ),
        "num_candidates": len(cand_list),
    }


__all__ = [
    "AdaptiveKLController",
    "CVaRConfig",
    "CVaRResult",
    "compute_cvar_advantages",
    "evaluate_test_time_scaling",
    "select_best_of_n_candidate",
]
