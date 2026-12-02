"""Primal-Dual Lagrangian Constrained RL, Multi-Objective Pareto Selection & Reward-Hacking Drift Detection.

All public APIs avoid eager ``torch`` imports and delegate batch math to
``stateset_agents.core.rust_accelerator`` (``stateset_rl_core`` v0.7.0) with
bit-exact Python/NumPy fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConstraintSpec:
    """Declarative SLA safety/cost constraint for Primal-Dual Lagrangian RL."""

    name: str
    cost_limit: float = 0.05
    init_lambda: float = 0.0
    dual_lr: float = 0.25
    max_lambda: float = 10.0

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("ConstraintSpec.name must be non-empty")
        if float(self.cost_limit) < 0.0 or not math.isfinite(float(self.cost_limit)):
            raise ValueError("cost_limit must be finite and >= 0.0")
        if float(self.init_lambda) < 0.0 or not math.isfinite(float(self.init_lambda)):
            raise ValueError("init_lambda must be finite and >= 0.0")
        if float(self.dual_lr) < 0.0 or not math.isfinite(float(self.dual_lr)):
            raise ValueError("dual_lr must be finite and >= 0.0")
        if float(self.max_lambda) < float(self.init_lambda) or not math.isfinite(
            float(self.max_lambda)
        ):
            raise ValueError("max_lambda must be finite and >= init_lambda")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConstrainedStepResult:
    """Result of one Primal-Dual Lagrangian reward shaping & dual-ascent step."""

    penalized_rewards: tuple[float, ...]
    total_cost_penalties: tuple[float, ...]
    mean_costs: dict[str, float]
    violation_rates: dict[str, float]
    lambdas_before: dict[str, float]
    lambdas_after: dict[str, float]
    feasible_fraction: float
    all_constraints_satisfied: bool
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "penalized_rewards": [round(v, 6) for v in self.penalized_rewards],
            "total_cost_penalties": [round(v, 6) for v in self.total_cost_penalties],
            "mean_costs": {k: round(v, 6) for k, v in self.mean_costs.items()},
            "violation_rates": {
                k: round(v, 6) for k, v in self.violation_rates.items()
            },
            "lambdas_before": {k: round(v, 6) for k, v in self.lambdas_before.items()},
            "lambdas_after": {k: round(v, 6) for k, v in self.lambdas_after.items()},
            "feasible_fraction": round(self.feasible_fraction, 6),
            "all_constraints_satisfied": self.all_constraints_satisfied,
            "rust_accelerated": self.rust_accelerated,
        }


class ConstrainedObjectiveController:
    """Stateful Primal-Dual Lagrangian controller enforcing multi-constraint SLAs.

    Penalizes rollout rewards as ``R_lag_i = R_task_i - sum_m lambda_m * C_{i,m}``
    and updates dual multipliers via projected gradient ascent:
    ``lambda_m <- clip(lambda_m + lr_m * (mean(C_m) - limit_m), 0, max_lambda_m)``.
    """

    def __init__(self, specs: Sequence[ConstraintSpec]) -> None:
        spec_list = list(specs)
        if not spec_list:
            raise ValueError(
                "ConstrainedObjectiveController requires at least one ConstraintSpec"
            )
        names = [s.name for s in spec_list]
        if len(set(names)) != len(names):
            raise ValueError("ConstraintSpec names must be unique")
        self.specs: tuple[ConstraintSpec, ...] = tuple(spec_list)
        self.lambdas: dict[str, float] = {
            s.name: float(s.init_lambda) for s in self.specs
        }
        self.history: list[dict[str, Any]] = []

    def step(
        self,
        task_rewards: Sequence[float] | np.ndarray,
        constraint_costs: (
            Sequence[Mapping[str, float]] | Sequence[Sequence[float]] | np.ndarray
        ),
        *,
        update_duals: bool = True,
    ) -> ConstrainedStepResult:
        """Apply Lagrangian penalties to a batch and optionally update dual multipliers."""
        from stateset_agents.core import rust_accelerator

        r_arr = np.asarray(task_rewards, dtype=np.float64).ravel()
        n = int(r_arr.shape[0])
        m = len(self.specs)

        if isinstance(constraint_costs, np.ndarray):
            c_arr = np.asarray(constraint_costs, dtype=np.float64)
            if c_arr.ndim == 1:
                c_arr = c_arr.reshape(n, 1)
        elif n > 0 and isinstance(constraint_costs[0], Mapping):
            rows = [
                [
                    float(cast_map.get(spec.name, 0.0))  # type: ignore[union-attr]
                    for spec in self.specs
                ]
                for cast_map in constraint_costs
            ]
            c_arr = np.asarray(rows, dtype=np.float64)
        else:
            c_arr = (
                np.asarray(constraint_costs, dtype=np.float64)
                if n > 0
                else np.zeros((0, m), dtype=np.float64)
            )
            if c_arr.ndim == 1:
                c_arr = c_arr.reshape(n, 1)

        if c_arr.shape != (n, m):
            raise ValueError(
                f"constraint_costs shape {c_arr.shape} does not match ({n}, {m})"
            )

        lambdas_before = dict(self.lambdas)
        l_vec = np.asarray([self.lambdas[s.name] for s in self.specs], dtype=np.float64)
        lim_vec = np.asarray([s.cost_limit for s in self.specs], dtype=np.float64)
        lr_vec = np.asarray([s.dual_lr for s in self.specs], dtype=np.float64)
        cap_vec = np.asarray([s.max_lambda for s in self.specs], dtype=np.float64)

        raw = rust_accelerator.compute_lagrangian_constrained_rewards(
            r_arr, c_arr, l_vec, lim_vec, lr_vec, cap_vec
        )
        updated_map = {
            spec.name: float(raw["updated_lambdas"][idx])
            for idx, spec in enumerate(self.specs)
        }
        if update_duals:
            self.lambdas = dict(updated_map)

        pen_arr = np.asarray(raw["penalized_rewards"], dtype=np.float64)
        cost_pen_arr = np.asarray(raw["total_cost_penalties"], dtype=np.float64)
        res = ConstrainedStepResult(
            penalized_rewards=tuple(float(v) for v in pen_arr.tolist()),
            total_cost_penalties=tuple(float(v) for v in cost_pen_arr.tolist()),
            mean_costs={
                spec.name: float(raw["mean_costs"][idx])
                for idx, spec in enumerate(self.specs)
            },
            violation_rates={
                spec.name: float(raw["violation_rates"][idx])
                for idx, spec in enumerate(self.specs)
            },
            lambdas_before=lambdas_before,
            lambdas_after=dict(self.lambdas),
            feasible_fraction=float(raw["feasible_fraction"]),
            all_constraints_satisfied=bool(raw["all_constraints_satisfied"]),
            rust_accelerated=bool(raw["rust_accelerated"]),
        )
        self.history.append(res.to_dict())
        return res

    def max_lambda(self) -> float:
        return max(self.lambdas.values(), default=0.0)

    def summary(self) -> dict[str, Any]:
        return {
            "steps": len(self.history),
            "specs": [s.to_dict() for s in self.specs],
            "current_lambdas": {k: round(v, 6) for k, v in self.lambdas.items()},
            "max_lambda": round(self.max_lambda(), 6),
            "last_feasible_fraction": (
                float(self.history[-1]["feasible_fraction"]) if self.history else 1.0
            ),
            "last_all_satisfied": (
                bool(self.history[-1]["all_constraints_satisfied"])
                if self.history
                else True
            ),
        }


def select_pareto_candidates(
    candidates: Sequence[Mapping[str, Any]],
    objective_keys: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    id_key: str = "id",
) -> dict[str, Any]:
    """Select non-dominated Pareto-optimal policies/checkpoints via Rust ``v0.7.0``."""
    from stateset_agents.core import rust_accelerator

    keys = [str(k) for k in objective_keys]
    if not keys:
        raise ValueError("objective_keys must be non-empty")
    cand_list = list(candidates)
    if not cand_list:
        return {
            "objective_keys": keys,
            "pareto_front_indices": [],
            "pareto_front_ids": [],
            "best_candidate_index": 0,
            "best_candidate_id": None,
            "dominated_counts": [],
            "crowding_distances": [],
            "weighted_scores": [],
            "pareto_fraction": 0.0,
            "num_candidates": 0,
            "rust_accelerated": rust_accelerator.is_rust_available(),
        }

    matrix = np.asarray(
        [[float(c.get(k, 0.0)) for k in keys] for c in cand_list],
        dtype=np.float64,
    )
    w_arr = (
        np.asarray([float(w) for w in weights], dtype=np.float64)
        if weights is not None
        else None
    )
    ranked = rust_accelerator.compute_pareto_frontier_ranks(matrix, w_arr)
    front_indices = [int(i) for i in ranked["pareto_front_indices"]]
    best_idx = int(ranked["best_pareto_index"])
    ids = [str(c.get(id_key, f"candidate_{i}")) for i, c in enumerate(cand_list)]
    return {
        "objective_keys": keys,
        "pareto_front_indices": front_indices,
        "pareto_front_ids": [ids[i] for i in front_indices],
        "best_candidate_index": best_idx,
        "best_candidate_id": ids[best_idx] if cand_list else None,
        "dominated_counts": [int(x) for x in ranked["dominated_counts"]],
        "crowding_distances": [
            round(float(x), 6) for x in ranked["crowding_distances"]
        ],
        "weighted_scores": [round(float(x), 6) for x in ranked["weighted_scores"]],
        "pareto_fraction": round(float(ranked["pareto_fraction"]), 6),
        "num_candidates": len(cand_list),
        "rust_accelerated": bool(ranked["rust_accelerated"]),
    }


def detect_reward_hacking_drift(
    proxy_rewards: Sequence[float],
    verifier_scores: Sequence[float],
    *,
    min_correlation: float = 0.65,
    max_calibration_gap: float = 0.15,
) -> dict[str, Any]:
    """Detect Goodhart reward hacking and proxy-vs-verifier calibration drift.

    Compares proxy rewards against ground-truth verifier scores across rollouts:
    flags ``REWARD_HACKING`` when correlation collapses below ``min_correlation``
    or when ``>= 25%`` of rollouts score high on proxy (``>= 0.75``) while failing
    the verifier (``<= 0.25``), and ``CALIBRATION_DRIFT`` when systematic
    over/under-estimation exceeds ``max_calibration_gap``.
    """
    p_arr = np.asarray(proxy_rewards, dtype=np.float64).ravel()
    v_arr = np.asarray(verifier_scores, dtype=np.float64).ravel()
    n = min(int(p_arr.shape[0]), int(v_arr.shape[0]))
    if n == 0:
        return {
            "num_samples": 0,
            "pearson_correlation": 1.0,
            "mean_calibration_gap": 0.0,
            "max_overestimation_gap": 0.0,
            "hacking_rate": 0.0,
            "verdict": "ALIGNED",
        }
    p_clean = np.where(np.isfinite(p_arr[:n]), p_arr[:n], 0.0)
    v_clean = np.where(np.isfinite(v_arr[:n]), v_arr[:n], 0.0)
    gaps = p_clean - v_clean
    mean_gap = float(np.mean(gaps))
    max_over = float(np.max(gaps))
    hacking_rate = float(np.mean((p_clean >= 0.75) & (v_clean <= 0.25)))

    if n < 2:
        corr = 1.0
    else:
        p_std = float(np.std(p_clean))
        v_std = float(np.std(v_clean))
        if p_std <= 1e-12 and v_std <= 1e-12:
            corr = 1.0 if abs(mean_gap) <= max_calibration_gap else 0.0
        elif p_std <= 1e-12 or v_std <= 1e-12:
            corr = 0.0
        else:
            corr = float(
                np.mean((p_clean - np.mean(p_clean)) * (v_clean - np.mean(v_clean)))
                / (p_std * v_std)
            )
            corr = max(-1.0, min(1.0, corr))

    if n >= 2 and (corr < float(min_correlation) or hacking_rate >= 0.25):
        verdict = "REWARD_HACKING"
    elif abs(mean_gap) > float(max_calibration_gap):
        verdict = "CALIBRATION_DRIFT"
    else:
        verdict = "ALIGNED"

    return {
        "num_samples": n,
        "pearson_correlation": round(corr, 6),
        "mean_calibration_gap": round(mean_gap, 6),
        "max_overestimation_gap": round(max_over, 6),
        "hacking_rate": round(hacking_rate, 6),
        "verdict": verdict,
    }


__all__ = [
    "ConstrainedObjectiveController",
    "ConstrainedStepResult",
    "ConstraintSpec",
    "detect_reward_hacking_drift",
    "select_pareto_candidates",
]
