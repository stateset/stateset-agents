"""Synthetic Trajectory Deduplication / Diversity Guard & Verifiable Curriculum Frontier Scheduler.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.17.0 (36 Rayon-parallel native
kernels) with bit-exact NumPy/Python fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_curriculum_frontier_schedule,
    compute_trajectory_diversity_audit,
)

VALID_DIVERSITY_VERDICTS: tuple[str, ...] = (
    "DIVERSITY_HEALTHY",
    "REDUNDANCY_WARN",
    "MODE_COLLAPSE",
)

VALID_CURRICULUM_FRONTIER_VERDICTS: tuple[str, ...] = (
    "FRONTIER_OPTIMAL",
    "SATURATED_EASY",
    "STUCK_HARD",
)


@dataclass(frozen=True)
class TrajectoryDiversityConfig:
    """Configuration for rollout deduplication & policy-diversity mode-collapse guard."""

    dup_sim_threshold: float = 0.92
    collapse_dup_fraction: float = 0.50
    min_effective_diversity: float = 0.35

    def __post_init__(self) -> None:
        if not (0.50 <= self.dup_sim_threshold <= 0.9999):
            raise ValueError(
                "dup_sim_threshold must be in [0.50, 0.9999], "
                f"got {self.dup_sim_threshold}"
            )
        if not (0.10 <= self.collapse_dup_fraction <= 1.0):
            raise ValueError(
                "collapse_dup_fraction must be in [0.10, 1.0], "
                f"got {self.collapse_dup_fraction}"
            )
        if not (0.05 <= self.min_effective_diversity <= 1.0):
            raise ValueError(
                "min_effective_diversity must be in [0.05, 1.0], "
                f"got {self.min_effective_diversity}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dup_sim_threshold": self.dup_sim_threshold,
            "collapse_dup_fraction": self.collapse_dup_fraction,
            "min_effective_diversity": self.min_effective_diversity,
        }


@dataclass(frozen=True)
class TrajectoryDiversityReport:
    """Typed output of trajectory deduplication & diversity mode-collapse auditing."""

    verdict: str
    keep_mask: list[bool]
    dedup_weights: list[float]
    max_neighbor_sims: list[float]
    duplicate_indices: list[int]
    mean_pairwise_similarity: float
    max_pairwise_similarity: float
    duplicate_fraction: float
    effective_unique_count: float
    effective_unique_ratio: float
    recommended_temp_scale: float
    unique_count: int
    num_trajectories: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "keep_mask": list(self.keep_mask),
            "dedup_weights": [round(x, 6) for x in self.dedup_weights],
            "max_neighbor_sims": [round(x, 6) for x in self.max_neighbor_sims],
            "duplicate_indices": list(self.duplicate_indices),
            "mean_pairwise_similarity": round(self.mean_pairwise_similarity, 6),
            "max_pairwise_similarity": round(self.max_pairwise_similarity, 6),
            "duplicate_fraction": round(self.duplicate_fraction, 6),
            "effective_unique_count": round(self.effective_unique_count, 6),
            "effective_unique_ratio": round(self.effective_unique_ratio, 6),
            "recommended_temp_scale": round(self.recommended_temp_scale, 4),
            "unique_count": self.unique_count,
            "num_trajectories": self.num_trajectories,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _diversity_action(
    verdict: str,
    temp_scale: float,
    dup_frac: float,
    unique_cnt: int,
    total_cnt: int,
) -> str:
    if verdict == "MODE_COLLAPSE":
        return (
            f"Mode collapse detected ({unique_cnt}/{total_cnt} unique, "
            f"{dup_frac * 100.0:.1f}% duplicates): apply dedup_weights to RL advantages "
            f"and raise sampling temperature by {temp_scale:.2f}x."
        )
    if verdict == "REDUNDANCY_WARN":
        return (
            f"Elevated rollout redundancy ({dup_frac * 100.0:.1f}% duplicates): "
            f"reweight clones with dedup_weights and nudge temperature by {temp_scale:.2f}x."
        )
    return (
        f"Rollout diversity is healthy ({unique_cnt}/{total_cnt} unique trajectories)."
    )


def audit_trajectory_diversity(
    trajectory_embeddings: Sequence[Sequence[float]],
    *,
    trajectory_rewards: Sequence[float] | None = None,
    config: TrajectoryDiversityConfig | None = None,
    dup_sim_threshold: float | None = None,
    collapse_dup_fraction: float | None = None,
    min_effective_diversity: float | None = None,
) -> TrajectoryDiversityReport:
    """Audit rollout diversity, deduplicate near-clones, and detect mode collapse."""
    cfg = config or TrajectoryDiversityConfig()
    eff_dup = float(
        dup_sim_threshold if dup_sim_threshold is not None else cfg.dup_sim_threshold
    )
    eff_col = float(
        collapse_dup_fraction
        if collapse_dup_fraction is not None
        else cfg.collapse_dup_fraction
    )
    eff_div = float(
        min_effective_diversity
        if min_effective_diversity is not None
        else cfg.min_effective_diversity
    )
    if not (0.50 <= eff_dup <= 0.9999):
        raise ValueError(f"dup_sim_threshold must be in [0.50, 0.9999], got {eff_dup}")
    if not (0.10 <= eff_col <= 1.0):
        raise ValueError(f"collapse_dup_fraction must be in [0.10, 1.0], got {eff_col}")
    if not (0.05 <= eff_div <= 1.0):
        raise ValueError(
            f"min_effective_diversity must be in [0.05, 1.0], got {eff_div}"
        )

    emb_mat = [[float(x) for x in row] for row in trajectory_embeddings]
    rew_list = (
        [float(x) for x in trajectory_rewards]
        if trajectory_rewards is not None
        else None
    )
    raw = compute_trajectory_diversity_audit(
        emb_mat,
        trajectory_rewards=rew_list,
        dup_sim_threshold=eff_dup,
        collapse_dup_fraction=eff_col,
        min_effective_diversity=eff_div,
    )
    verdict = str(raw["verdict"])
    temp_s = float(raw["recommended_temp_scale"])
    dup_f = float(raw["duplicate_fraction"])
    u_cnt = int(raw["unique_count"])
    tot = int(raw["num_trajectories"])
    return TrajectoryDiversityReport(
        verdict=verdict,
        keep_mask=[bool(x) for x in raw["keep_mask"]],
        dedup_weights=[float(x) for x in raw["dedup_weights"]],
        max_neighbor_sims=[float(x) for x in raw["max_neighbor_sims"]],
        duplicate_indices=[int(x) for x in raw["duplicate_indices"]],
        mean_pairwise_similarity=float(raw["mean_pairwise_similarity"]),
        max_pairwise_similarity=float(raw["max_pairwise_similarity"]),
        duplicate_fraction=dup_f,
        effective_unique_count=float(raw["effective_unique_count"]),
        effective_unique_ratio=float(raw["effective_unique_ratio"]),
        recommended_temp_scale=temp_s,
        unique_count=u_cnt,
        num_trajectories=tot,
        recommended_action=_diversity_action(verdict, temp_s, dup_f, u_cnt, tot),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


@dataclass(frozen=True)
class CurriculumFrontierConfig:
    """Configuration for verifiable ZPD curriculum frontier scheduling."""

    mastery_threshold: float = 0.90
    stuck_threshold: float = 0.05
    min_attempts_for_retire: float = 4.0
    exploration_floor: float = 0.02

    def __post_init__(self) -> None:
        if not (0.55 <= self.mastery_threshold <= 1.0):
            raise ValueError(
                "mastery_threshold must be in [0.55, 1.0], "
                f"got {self.mastery_threshold}"
            )
        if not (0.0 <= self.stuck_threshold <= 0.45):
            raise ValueError(
                f"stuck_threshold must be in [0.0, 0.45], got {self.stuck_threshold}"
            )
        if self.min_attempts_for_retire < 1.0:
            raise ValueError(
                "min_attempts_for_retire must be >= 1.0, "
                f"got {self.min_attempts_for_retire}"
            )
        if not (0.0 <= self.exploration_floor <= 0.25):
            raise ValueError(
                "exploration_floor must be in [0.0, 0.25], "
                f"got {self.exploration_floor}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mastery_threshold": self.mastery_threshold,
            "stuck_threshold": self.stuck_threshold,
            "min_attempts_for_retire": self.min_attempts_for_retire,
            "exploration_floor": self.exploration_floor,
        }


@dataclass(frozen=True)
class CurriculumFrontierReport:
    """Typed output of verifiable ZPD curriculum frontier scheduling."""

    verdict: str
    frontier_scores: list[float]
    sampling_probs: list[float]
    task_statuses: list[str]
    frontier_indices: list[int]
    mastered_indices: list[int]
    stuck_indices: list[int]
    mean_pass_rate: float
    frontier_task_fraction: float
    mastered_fraction: float
    stuck_fraction: float
    expected_info_gain: float
    num_tasks: int
    recommended_action: str
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "frontier_scores": [round(x, 6) for x in self.frontier_scores],
            "sampling_probs": [round(x, 6) for x in self.sampling_probs],
            "task_statuses": list(self.task_statuses),
            "frontier_indices": list(self.frontier_indices),
            "mastered_indices": list(self.mastered_indices),
            "stuck_indices": list(self.stuck_indices),
            "mean_pass_rate": round(self.mean_pass_rate, 6),
            "frontier_task_fraction": round(self.frontier_task_fraction, 6),
            "mastered_fraction": round(self.mastered_fraction, 6),
            "stuck_fraction": round(self.stuck_fraction, 6),
            "expected_info_gain": round(self.expected_info_gain, 6),
            "num_tasks": self.num_tasks,
            "recommended_action": self.recommended_action,
            "rust_accelerated": self.rust_accelerated,
        }


def _frontier_action(
    verdict: str,
    mastered_frac: float,
    stuck_frac: float,
    info_gain: float,
) -> str:
    if verdict == "SATURATED_EASY":
        return (
            f"Curriculum saturated ({mastered_frac * 100.0:.1f}% mastered): "
            "synthesize harder multi-step variants and retire easy tasks to low review weight."
        )
    if verdict == "STUCK_HARD":
        return (
            f"Curriculum stalled ({stuck_frac * 100.0:.1f}% stuck): inject intermediate "
            "scaffolding or OPD/SDPO demonstrations for zero-pass tasks."
        )
    return (
        f"Curriculum focused on active ZPD learning frontier "
        f"(expected info gain={info_gain:.3f})."
    )


def schedule_curriculum_frontier(
    task_pass_rates: Sequence[float],
    *,
    task_reward_vars: Sequence[float] | None = None,
    task_attempts: Sequence[float | int] | None = None,
    task_staleness_rounds: Sequence[float | int] | None = None,
    config: CurriculumFrontierConfig | None = None,
    mastery_threshold: float | None = None,
    stuck_threshold: float | None = None,
    min_attempts_for_retire: float | None = None,
    exploration_floor: float | None = None,
) -> CurriculumFrontierReport:
    """Compute ZPD curriculum frontier priorities, retirement sets, and sampling probs."""
    cfg = config or CurriculumFrontierConfig()
    eff_mastery = float(
        mastery_threshold if mastery_threshold is not None else cfg.mastery_threshold
    )
    eff_stuck = float(
        stuck_threshold if stuck_threshold is not None else cfg.stuck_threshold
    )
    eff_att = float(
        min_attempts_for_retire
        if min_attempts_for_retire is not None
        else cfg.min_attempts_for_retire
    )
    eff_floor = float(
        exploration_floor if exploration_floor is not None else cfg.exploration_floor
    )
    if not (0.55 <= eff_mastery <= 1.0):
        raise ValueError(f"mastery_threshold must be in [0.55, 1.0], got {eff_mastery}")
    if not (0.0 <= eff_stuck <= 0.45):
        raise ValueError(f"stuck_threshold must be in [0.0, 0.45], got {eff_stuck}")
    if eff_att < 1.0:
        raise ValueError(f"min_attempts_for_retire must be >= 1.0, got {eff_att}")
    if not (0.0 <= eff_floor <= 0.25):
        raise ValueError(f"exploration_floor must be in [0.0, 0.25], got {eff_floor}")

    raw = compute_curriculum_frontier_schedule(
        [float(x) for x in task_pass_rates],
        task_reward_vars=(
            [float(x) for x in task_reward_vars]
            if task_reward_vars is not None
            else None
        ),
        task_attempts=(
            [float(x) for x in task_attempts] if task_attempts is not None else None
        ),
        task_staleness_rounds=(
            [float(x) for x in task_staleness_rounds]
            if task_staleness_rounds is not None
            else None
        ),
        mastery_threshold=eff_mastery,
        stuck_threshold=eff_stuck,
        min_attempts_for_retire=eff_att,
        exploration_floor=eff_floor,
    )
    verdict = str(raw["verdict"])
    m_frac = float(raw["mastered_fraction"])
    s_frac = float(raw["stuck_fraction"])
    ig = float(raw["expected_info_gain"])
    return CurriculumFrontierReport(
        verdict=verdict,
        frontier_scores=[float(x) for x in raw["frontier_scores"]],
        sampling_probs=[float(x) for x in raw["sampling_probs"]],
        task_statuses=[str(x) for x in raw["task_statuses"]],
        frontier_indices=[int(x) for x in raw["frontier_indices"]],
        mastered_indices=[int(x) for x in raw["mastered_indices"]],
        stuck_indices=[int(x) for x in raw["stuck_indices"]],
        mean_pass_rate=float(raw["mean_pass_rate"]),
        frontier_task_fraction=float(raw["frontier_task_fraction"]),
        mastered_fraction=m_frac,
        stuck_fraction=s_frac,
        expected_info_gain=ig,
        num_tasks=int(raw["num_tasks"]),
        recommended_action=_frontier_action(verdict, m_frac, s_frac, ig),
        rust_accelerated=bool(raw.get("rust_accelerated", False)),
    )


__all__ = [
    "VALID_DIVERSITY_VERDICTS",
    "VALID_CURRICULUM_FRONTIER_VERDICTS",
    "TrajectoryDiversityConfig",
    "TrajectoryDiversityReport",
    "audit_trajectory_diversity",
    "CurriculumFrontierConfig",
    "CurriculumFrontierReport",
    "schedule_curriculum_frontier",
]
