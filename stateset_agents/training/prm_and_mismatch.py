"""Process Reward Model (PRM) Beam Scoring & Rollout-vs-Trainer Mismatch Calibration.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.11.0 with bit-exact NumPy/Python
fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_prm_beam_scores,
    compute_rollout_mismatch_calibration,
)

VALID_PRM_AGGREGATIONS: tuple[str, ...] = (
    "product",
    "min",
    "geomean",
    "last",
    "discounted",
)

VALID_MISMATCH_VERDICTS: tuple[str, ...] = (
    "ALIGNED",
    "MISMATCH_WARN",
    "FALLBACK_BF16_ROLLOUT",
)


@dataclass(frozen=True)
class PRMBeamConfig:
    """Configuration for multi-step Process Reward Model (PRM) beam aggregation & early pruning."""

    aggregation: str = "product"
    gamma: float = 0.95
    prune_threshold: float = 0.25
    top_k: int = 3

    def __post_init__(self) -> None:
        agg = str(self.aggregation or "product").strip().lower()
        if agg not in VALID_PRM_AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {VALID_PRM_AGGREGATIONS}, got {self.aggregation!r}"
            )
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not (0.0 <= self.prune_threshold <= 1.0):
            raise ValueError(
                f"prune_threshold must be in [0, 1], got {self.prune_threshold}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "aggregation": self.aggregation,
            "gamma": self.gamma,
            "prune_threshold": self.prune_threshold,
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class PRMBeamResult:
    """Typed output of multi-step PRM beam scoring and early-pruning simulation."""

    aggregation: str
    trajectory_scores: list[float]
    min_step_scores: list[float]
    product_scores: list[float]
    geomean_scores: list[float]
    pruned_at_step: list[int]
    active_steps: list[int]
    executed_steps: list[int]
    ranked_indices: list[int] = field(default_factory=list)
    top_k_indices: list[int] = field(default_factory=list)
    best_trajectory_index: int = 0
    best_trajectory_score: float = 0.0
    mean_trajectory_score: float = 0.0
    pruned_fraction: float = 0.0
    compute_savings_fraction: float = 0.0
    total_active_steps: int = 0
    total_executed_steps: int = 0
    num_trajectories: int = 0
    max_steps: int = 0
    rust_accelerated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "aggregation": self.aggregation,
            "trajectory_scores": [round(x, 6) for x in self.trajectory_scores],
            "min_step_scores": [round(x, 6) for x in self.min_step_scores],
            "product_scores": [round(x, 6) for x in self.product_scores],
            "geomean_scores": [round(x, 6) for x in self.geomean_scores],
            "pruned_at_step": list(self.pruned_at_step),
            "active_steps": list(self.active_steps),
            "executed_steps": list(self.executed_steps),
            "ranked_indices": list(self.ranked_indices),
            "top_k_indices": list(self.top_k_indices),
            "best_trajectory_index": self.best_trajectory_index,
            "best_trajectory_score": round(self.best_trajectory_score, 6),
            "mean_trajectory_score": round(self.mean_trajectory_score, 6),
            "pruned_fraction": round(self.pruned_fraction, 6),
            "compute_savings_fraction": round(self.compute_savings_fraction, 6),
            "total_active_steps": self.total_active_steps,
            "total_executed_steps": self.total_executed_steps,
            "num_trajectories": self.num_trajectories,
            "max_steps": self.max_steps,
            "rust_accelerated": self.rust_accelerated,
        }


def score_prm_beam(
    step_scores: Sequence[Sequence[float]],
    *,
    step_mask: Sequence[Sequence[float]] | None = None,
    config: PRMBeamConfig | None = None,
    aggregation: str | None = None,
    gamma: float | None = None,
    prune_threshold: float | None = None,
    top_k: int | None = None,
) -> PRMBeamResult:
    """Aggregate multi-step PRM candidate scores and quantify early-pruning compute savings.

    Supports both ragged (variable-length) and rectangular ``[N, S]`` step score sequences;
    ragged inputs are automatically padded with a zero-mask tail.
    """
    cfg = config or PRMBeamConfig()
    eff_agg = (
        (aggregation if aggregation is not None else cfg.aggregation).strip().lower()
    )
    if eff_agg not in VALID_PRM_AGGREGATIONS:
        raise ValueError(
            f"Unsupported PRM aggregation {eff_agg!r}; expected one of "
            f"{VALID_PRM_AGGREGATIONS}"
        )
    eff_gamma = float(gamma if gamma is not None else cfg.gamma)
    eff_prune = float(
        prune_threshold if prune_threshold is not None else cfg.prune_threshold
    )
    eff_top_k = max(1, int(top_k if top_k is not None else cfg.top_k))

    rows = [[float(v) for v in row] for row in step_scores]
    if not rows:
        return PRMBeamResult(
            aggregation=eff_agg,
            trajectory_scores=[],
            min_step_scores=[],
            product_scores=[],
            geomean_scores=[],
            pruned_at_step=[],
            active_steps=[],
            executed_steps=[],
        )

    max_len = max((len(r) for r in rows), default=0)
    if max_len == 0:
        return PRMBeamResult(
            aggregation=eff_agg,
            trajectory_scores=[0.0] * len(rows),
            min_step_scores=[0.0] * len(rows),
            product_scores=[0.0] * len(rows),
            geomean_scores=[0.0] * len(rows),
            pruned_at_step=[-1] * len(rows),
            active_steps=[0] * len(rows),
            executed_steps=[0] * len(rows),
            ranked_indices=list(range(len(rows))),
            top_k_indices=list(range(min(eff_top_k, len(rows)))),
            num_trajectories=len(rows),
            max_steps=0,
        )

    is_ragged = any(len(r) != max_len for r in rows)
    padded_scores: list[list[float]] = []
    padded_mask: list[list[float]] | None = None

    if step_mask is not None:
        mask_rows = [[float(v) for v in row] for row in step_mask]
        if len(mask_rows) != len(rows):
            raise ValueError(
                f"step_mask length ({len(mask_rows)}) must match step_scores ({len(rows)})"
            )
        padded_mask = []
        for r, mr in zip(rows, mask_rows, strict=True):
            if len(mr) != len(r):
                raise ValueError(
                    "Each step_mask row must match its corresponding step_scores row length"
                )
            pad = max_len - len(r)
            padded_scores.append(r + [0.0] * pad)
            padded_mask.append(mr + [0.0] * pad)
    elif is_ragged:
        padded_mask = []
        for r in rows:
            pad = max_len - len(r)
            padded_scores.append(r + [0.0] * pad)
            padded_mask.append([1.0] * len(r) + [0.0] * pad)
    else:
        padded_scores = rows

    raw = compute_prm_beam_scores(
        padded_scores,
        step_mask=padded_mask,
        aggregation=eff_agg,
        gamma=eff_gamma,
        prune_threshold=eff_prune,
    )
    traj_scores = [float(x) for x in raw["trajectory_scores"]]
    ranked = sorted(
        range(len(traj_scores)),
        key=lambda idx: (-traj_scores[idx], idx),
    )

    return PRMBeamResult(
        aggregation=str(raw["aggregation"]),
        trajectory_scores=traj_scores,
        min_step_scores=[float(x) for x in raw["min_step_scores"]],
        product_scores=[float(x) for x in raw["product_scores"]],
        geomean_scores=[float(x) for x in raw["geomean_scores"]],
        pruned_at_step=[int(x) for x in raw["pruned_at_step"]],
        active_steps=[int(x) for x in raw["active_steps"]],
        executed_steps=[int(x) for x in raw["executed_steps"]],
        ranked_indices=ranked,
        top_k_indices=ranked[:eff_top_k],
        best_trajectory_index=int(raw["best_trajectory_index"]),
        best_trajectory_score=float(raw["best_trajectory_score"]),
        mean_trajectory_score=float(raw["mean_trajectory_score"]),
        pruned_fraction=float(raw["pruned_fraction"]),
        compute_savings_fraction=float(raw["compute_savings_fraction"]),
        total_active_steps=int(raw["total_active_steps"]),
        total_executed_steps=int(raw["total_executed_steps"]),
        num_trajectories=int(raw["num_trajectories"]),
        max_steps=int(raw["max_steps"]),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class RolloutMismatchConfig:
    """Configuration for FP8/MXFP4 rollout-vs-BF16 trainer log-probability mismatch calibration."""

    tis_cap: float = 2.0
    warn_p95_gap: float = 0.08
    critical_p95_gap: float = 0.20
    min_tis_ess_ratio: float = 0.40

    def __post_init__(self) -> None:
        if self.tis_cap < 1.0:
            raise ValueError(f"tis_cap must be >= 1.0, got {self.tis_cap}")
        if self.warn_p95_gap < 0.0:
            raise ValueError(f"warn_p95_gap must be >= 0, got {self.warn_p95_gap}")
        if self.critical_p95_gap < self.warn_p95_gap:
            raise ValueError(
                f"critical_p95_gap ({self.critical_p95_gap}) must be >= warn_p95_gap ({self.warn_p95_gap})"
            )
        if not (0.0 <= self.min_tis_ess_ratio <= 1.0):
            raise ValueError(
                f"min_tis_ess_ratio must be in [0, 1], got {self.min_tis_ess_ratio}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tis_cap": self.tis_cap,
            "warn_p95_gap": self.warn_p95_gap,
            "critical_p95_gap": self.critical_p95_gap,
            "min_tis_ess_ratio": self.min_tis_ess_ratio,
        }


@dataclass(frozen=True)
class RolloutMismatchReport:
    """Typed output of inference-vs-trainer mismatch calibration & TIS correction."""

    verdict: str
    tis_weights: list[list[float]]
    seq_mean_abs_gaps: list[float]
    mean_abs_logp_gap: float
    p95_abs_logp_gap: float
    max_abs_logp_gap: float
    tis_clipped_fraction: float
    mean_tis_weight: float
    tis_ess_ratio: float
    kl_forward_k3: float
    kl_reverse_k3: float
    kl_asymmetry: float
    active_tokens: int
    batch_size: int
    seq_len: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self, *, include_weights: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "verdict": self.verdict,
            "seq_mean_abs_gaps": [round(x, 6) for x in self.seq_mean_abs_gaps],
            "mean_abs_logp_gap": round(self.mean_abs_logp_gap, 6),
            "p95_abs_logp_gap": round(self.p95_abs_logp_gap, 6),
            "max_abs_logp_gap": round(self.max_abs_logp_gap, 6),
            "tis_clipped_fraction": round(self.tis_clipped_fraction, 6),
            "mean_tis_weight": round(self.mean_tis_weight, 6),
            "tis_ess_ratio": round(self.tis_ess_ratio, 6),
            "kl_forward_k3": round(self.kl_forward_k3, 6),
            "kl_reverse_k3": round(self.kl_reverse_k3, 6),
            "kl_asymmetry": round(self.kl_asymmetry, 6),
            "active_tokens": self.active_tokens,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }
        if include_weights:
            payload["tis_weights"] = [
                [round(w, 6) for w in row] for row in self.tis_weights
            ]
        return payload


def _recommended_action_for_verdict(verdict: str) -> str:
    if verdict == "FALLBACK_BF16_ROLLOUT":
        return "Disable FP8/MXFP4 rollout engine and fall back to BF16 rollout logprobs immediately."
    if verdict == "MISMATCH_WARN":
        return "Apply Truncated Importance Sampling (TIS) weights and re-sync FP8/MXFP4 rollout scales."
    return "Rollout engine aligned with trainer; continue with standard TIS-monitored updates."


def assess_rollout_mismatch(
    trainer_logps: Sequence[Sequence[float]],
    rollout_logps: Sequence[Sequence[float]],
    *,
    mask: Sequence[Sequence[float]] | None = None,
    config: RolloutMismatchConfig | None = None,
    tis_cap: float | None = None,
    warn_p95_gap: float | None = None,
    critical_p95_gap: float | None = None,
    min_tis_ess_ratio: float | None = None,
) -> RolloutMismatchReport:
    """Audit inference-vs-trainer log-probability drift and compute TIS correction weights."""
    cfg = config or RolloutMismatchConfig()
    eff_cap = float(tis_cap if tis_cap is not None else cfg.tis_cap)
    eff_warn = float(warn_p95_gap if warn_p95_gap is not None else cfg.warn_p95_gap)
    eff_crit = float(
        critical_p95_gap if critical_p95_gap is not None else cfg.critical_p95_gap
    )
    eff_min_ess = float(
        min_tis_ess_ratio if min_tis_ess_ratio is not None else cfg.min_tis_ess_ratio
    )

    t_rows = [[float(v) for v in row] for row in trainer_logps]
    r_rows = [[float(v) for v in row] for row in rollout_logps]
    if len(t_rows) != len(r_rows):
        raise ValueError(
            f"trainer_logps batch ({len(t_rows)}) must match rollout_logps batch ({len(r_rows)})"
        )
    if not t_rows:
        return RolloutMismatchReport(
            verdict="ALIGNED",
            tis_weights=[],
            seq_mean_abs_gaps=[],
            mean_abs_logp_gap=0.0,
            p95_abs_logp_gap=0.0,
            max_abs_logp_gap=0.0,
            tis_clipped_fraction=0.0,
            mean_tis_weight=1.0,
            tis_ess_ratio=1.0,
            kl_forward_k3=0.0,
            kl_reverse_k3=0.0,
            kl_asymmetry=0.0,
            active_tokens=0,
            batch_size=0,
            seq_len=0,
            recommended_action=_recommended_action_for_verdict("ALIGNED"),
            rust_accelerated=False,
        )

    seq_len = len(t_rows[0])
    if any(len(row) != seq_len for row in t_rows) or any(
        len(row) != seq_len for row in r_rows
    ):
        raise ValueError(
            "trainer_logps and rollout_logps must be rectangular with matching [B, T] shape"
        )

    m_rows: list[list[float]] | None = None
    if mask is not None:
        m_rows = [[float(v) for v in row] for row in mask]
        if len(m_rows) != len(t_rows) or any(len(row) != seq_len for row in m_rows):
            raise ValueError("mask must match [B, T] shape of trainer_logps")

    raw = compute_rollout_mismatch_calibration(
        t_rows,
        r_rows,
        mask=m_rows,
        tis_cap=eff_cap,
        warn_p95_gap=eff_warn,
        critical_p95_gap=eff_crit,
        min_tis_ess_ratio=eff_min_ess,
    )
    verdict = str(raw["verdict"])
    tis_arr = raw["tis_weights"]
    tis_rows = [
        [float(v) for v in row]
        for row in (tis_arr.tolist() if hasattr(tis_arr, "tolist") else tis_arr)
    ]

    return RolloutMismatchReport(
        verdict=verdict,
        tis_weights=tis_rows,
        seq_mean_abs_gaps=[float(x) for x in raw["seq_mean_abs_gaps"]],
        mean_abs_logp_gap=float(raw["mean_abs_logp_gap"]),
        p95_abs_logp_gap=float(raw["p95_abs_logp_gap"]),
        max_abs_logp_gap=float(raw["max_abs_logp_gap"]),
        tis_clipped_fraction=float(raw["tis_clipped_fraction"]),
        mean_tis_weight=float(raw["mean_tis_weight"]),
        tis_ess_ratio=float(raw["tis_ess_ratio"]),
        kl_forward_k3=float(raw["kl_forward_k3"]),
        kl_reverse_k3=float(raw["kl_reverse_k3"]),
        kl_asymmetry=float(raw["kl_asymmetry"]),
        active_tokens=int(raw["active_tokens"]),
        batch_size=int(raw["batch_size"]),
        seq_len=int(raw["seq_len"]),
        recommended_action=_recommended_action_for_verdict(verdict),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


__all__ = [
    "VALID_PRM_AGGREGATIONS",
    "VALID_MISMATCH_VERDICTS",
    "PRMBeamConfig",
    "PRMBeamResult",
    "score_prm_beam",
    "RolloutMismatchConfig",
    "RolloutMismatchReport",
    "assess_rollout_mismatch",
]
