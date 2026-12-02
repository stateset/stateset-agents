"""Offline-to-online preference alignment (DPO / SimPO / ORPO / IPO) & Verifier Ensemble Meta-Judge.

All primitives are zero-eager-``torch``, strictly typed, deterministic, and
accelerated by Rust Core ``stateset_rl_core`` v0.10.0 with bit-exact NumPy/Python
fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from stateset_agents.core.rust_accelerator import (
    compute_preference_losses,
    compute_verifier_ensemble_scores,
)

VALID_PREFERENCE_METHODS: tuple[str, ...] = ("dpo", "simpo", "orpo", "ipo")


@dataclass(frozen=True)
class PreferenceConfig:
    """Configuration for offline-to-online preference optimization."""

    method: str = "dpo"
    beta: float = 0.1
    gamma: float = 0.5
    label_smoothing: float = 0.0
    min_reward_margin: float = 0.05

    def __post_init__(self) -> None:
        m = str(self.method or "dpo").strip().lower()
        if m not in VALID_PREFERENCE_METHODS:
            raise ValueError(
                f"method must be one of {VALID_PREFERENCE_METHODS}, got {self.method!r}"
            )
        if self.beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {self.gamma}")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError(
                f"label_smoothing must be in [0, 0.5), got {self.label_smoothing}"
            )
        if self.min_reward_margin < 0.0:
            raise ValueError(
                f"min_reward_margin must be >= 0, got {self.min_reward_margin}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "beta": self.beta,
            "gamma": self.gamma,
            "label_smoothing": self.label_smoothing,
            "min_reward_margin": self.min_reward_margin,
        }


@dataclass(frozen=True)
class PreferencePair:
    """A single mined (chosen, rejected) rollout index pair with verified reward gap."""

    chosen_index: int
    rejected_index: int
    chosen_reward: float
    rejected_reward: float
    reward_margin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chosen_index": self.chosen_index,
            "rejected_index": self.rejected_index,
            "chosen_reward": round(self.chosen_reward, 6),
            "rejected_reward": round(self.rejected_reward, 6),
            "reward_margin": round(self.reward_margin, 6),
        }


@dataclass(frozen=True)
class PreferenceBatchResult:
    """Typed output of batched DPO / SimPO / ORPO / IPO preference computation."""

    method: str
    losses: list[float]
    chosen_rewards: list[float]
    rejected_rewards: list[float]
    margins: list[float]
    grad_chosen: list[float]
    grad_rejected: list[float]
    mean_loss: float
    mean_margin: float
    accuracy: float
    mean_chosen_reward: float
    mean_rejected_reward: float
    num_pairs: int
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "losses": [round(x, 6) for x in self.losses],
            "chosen_rewards": [round(x, 6) for x in self.chosen_rewards],
            "rejected_rewards": [round(x, 6) for x in self.rejected_rewards],
            "margins": [round(x, 6) for x in self.margins],
            "grad_chosen": [round(x, 6) for x in self.grad_chosen],
            "grad_rejected": [round(x, 6) for x in self.grad_rejected],
            "mean_loss": round(self.mean_loss, 6),
            "mean_margin": round(self.mean_margin, 6),
            "accuracy": round(self.accuracy, 6),
            "mean_chosen_reward": round(self.mean_chosen_reward, 6),
            "mean_rejected_reward": round(self.mean_rejected_reward, 6),
            "num_pairs": self.num_pairs,
            "rust_accelerated": self.rust_accelerated,
        }


def build_preference_pairs_from_rollouts(
    rewards: Sequence[float],
    *,
    min_margin: float = 0.05,
    max_pairs: int | None = None,
) -> list[PreferencePair]:
    """Mine high-contrast ``(chosen, rejected)`` preference pairs from rollout rewards.

    Pairs are sorted descending by verified reward margin for deterministic,
    curriculum-friendly preference extraction from on-policy RL groups.
    """
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n < 2:
        return []
    threshold = max(0.0, float(min_margin))
    pairs: list[PreferencePair] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            gap = vals[i] - vals[j]
            if gap >= threshold and gap > 1e-12:
                pairs.append(
                    PreferencePair(
                        chosen_index=i,
                        rejected_index=j,
                        chosen_reward=vals[i],
                        rejected_reward=vals[j],
                        reward_margin=gap,
                    )
                )
    pairs.sort(
        key=lambda p: (-p.reward_margin, p.chosen_index, p.rejected_index),
    )
    if max_pairs is not None and max_pairs >= 0:
        return pairs[: int(max_pairs)]
    return pairs


def compute_preference_batch(
    chosen_logps: Sequence[float],
    rejected_logps: Sequence[float],
    *,
    ref_chosen_logps: Sequence[float] | None = None,
    ref_rejected_logps: Sequence[float] | None = None,
    chosen_lengths: Sequence[float] | None = None,
    rejected_lengths: Sequence[float] | None = None,
    config: PreferenceConfig | None = None,
    method: str | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    label_smoothing: float | None = None,
) -> PreferenceBatchResult:
    """Evaluate DPO / SimPO / ORPO / IPO preference losses and analytical gradients."""
    cfg = config or PreferenceConfig()
    eff_method = (method if method is not None else cfg.method).strip().lower()
    if eff_method not in VALID_PREFERENCE_METHODS:
        raise ValueError(
            f"Unsupported preference method {eff_method!r}; expected one of "
            f"{VALID_PREFERENCE_METHODS}"
        )
    eff_beta = float(beta if beta is not None else cfg.beta)
    eff_gamma = float(gamma if gamma is not None else cfg.gamma)
    eff_eps = float(
        label_smoothing if label_smoothing is not None else cfg.label_smoothing
    )

    raw = compute_preference_losses(
        list(chosen_logps),
        list(rejected_logps),
        ref_chosen_logps=(
            list(ref_chosen_logps) if ref_chosen_logps is not None else None
        ),
        ref_rejected_logps=(
            list(ref_rejected_logps) if ref_rejected_logps is not None else None
        ),
        chosen_lengths=list(chosen_lengths) if chosen_lengths is not None else None,
        rejected_lengths=(
            list(rejected_lengths) if rejected_lengths is not None else None
        ),
        method=eff_method,
        beta=eff_beta,
        gamma=eff_gamma,
        label_smoothing=eff_eps,
    )
    return PreferenceBatchResult(
        method=str(raw["method"]),
        losses=[float(x) for x in raw["losses"]],
        chosen_rewards=[float(x) for x in raw["chosen_rewards"]],
        rejected_rewards=[float(x) for x in raw["rejected_rewards"]],
        margins=[float(x) for x in raw["margins"]],
        grad_chosen=[float(x) for x in raw["grad_chosen"]],
        grad_rejected=[float(x) for x in raw["grad_rejected"]],
        mean_loss=float(raw["mean_loss"]),
        mean_margin=float(raw["mean_margin"]),
        accuracy=float(raw["accuracy"]),
        mean_chosen_reward=float(raw["mean_chosen_reward"]),
        mean_rejected_reward=float(raw["mean_rejected_reward"]),
        num_pairs=int(raw["num_pairs"]),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class VerifierEnsembleConfig:
    """Configuration for multi-judge Verifier Ensemble Meta-Judge aggregation."""

    abstention_std_threshold: float = 0.25
    auto_calibrate: bool = True
    pass_threshold: float = 0.5
    outlier_weight_ratio: float = 0.35

    def __post_init__(self) -> None:
        if self.abstention_std_threshold < 0.0:
            raise ValueError(
                "abstention_std_threshold must be >= 0, got "
                f"{self.abstention_std_threshold}"
            )
        if not (0.0 <= self.pass_threshold <= 1.0):
            raise ValueError(
                f"pass_threshold must be in [0, 1], got {self.pass_threshold}"
            )
        if not (0.0 <= self.outlier_weight_ratio <= 1.0):
            raise ValueError(
                f"outlier_weight_ratio must be in [0, 1], got {self.outlier_weight_ratio}"
            )


@dataclass(frozen=True)
class VerifierEnsembleSummary:
    """Typed output of multi-judge reliability-weighted meta-judge consensus."""

    judge_names: list[str]
    consensus_scores: list[float]
    disagreement_stds: list[float]
    sample_agreements: list[float]
    abstain_mask: list[bool]
    effective_judge_weights: dict[str, float]
    judge_disagreement_mse: dict[str, float]
    flagged_outlier_judges: list[str] = field(default_factory=list)
    mean_consensus_score: float = 0.0
    mean_agreement: float = 0.0
    abstention_rate: float = 0.0
    pass_rate: float = 0.0
    effective_num_judges: float = 0.0
    num_samples: int = 0
    num_judges: int = 0
    rust_accelerated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_names": list(self.judge_names),
            "consensus_scores": [round(x, 6) for x in self.consensus_scores],
            "disagreement_stds": [round(x, 6) for x in self.disagreement_stds],
            "sample_agreements": [round(x, 6) for x in self.sample_agreements],
            "abstain_mask": list(self.abstain_mask),
            "effective_judge_weights": {
                k: round(v, 6) for k, v in self.effective_judge_weights.items()
            },
            "judge_disagreement_mse": {
                k: round(v, 6) for k, v in self.judge_disagreement_mse.items()
            },
            "flagged_outlier_judges": list(self.flagged_outlier_judges),
            "mean_consensus_score": round(self.mean_consensus_score, 6),
            "mean_agreement": round(self.mean_agreement, 6),
            "abstention_rate": round(self.abstention_rate, 6),
            "pass_rate": round(self.pass_rate, 6),
            "effective_num_judges": round(self.effective_num_judges, 6),
            "num_samples": self.num_samples,
            "num_judges": self.num_judges,
            "rust_accelerated": self.rust_accelerated,
        }


def aggregate_verifier_ensemble(
    judge_scores: Sequence[Sequence[float]],
    *,
    judge_names: Sequence[str] | None = None,
    judge_reliabilities: Sequence[float] | None = None,
    config: VerifierEnsembleConfig | None = None,
    abstention_std_threshold: float | None = None,
    auto_calibrate: bool | None = None,
    pass_threshold: float | None = None,
) -> VerifierEnsembleSummary:
    """Aggregate scores from multiple verifiers with median-anchored outlier suppression."""
    cfg = config or VerifierEnsembleConfig()
    rows = [[float(v) for v in row] for row in judge_scores]
    if not rows:
        return VerifierEnsembleSummary(
            judge_names=list(judge_names) if judge_names else [],
            consensus_scores=[],
            disagreement_stds=[],
            sample_agreements=[],
            abstain_mask=[],
            effective_judge_weights={},
            judge_disagreement_mse={},
        )
    num_judges = len(rows[0])
    if num_judges == 0 or any(len(r) != num_judges for r in rows):
        raise ValueError("judge_scores must be a non-empty rectangular [N, J] matrix")

    names = (
        [str(nm) for nm in judge_names]
        if judge_names is not None
        else [f"judge_{idx}" for idx in range(num_judges)]
    )
    if len(names) != num_judges:
        raise ValueError(
            f"judge_names length ({len(names)}) must match num_judges ({num_judges})"
        )

    eff_abs = float(
        abstention_std_threshold
        if abstention_std_threshold is not None
        else cfg.abstention_std_threshold
    )
    eff_cal = bool(auto_calibrate if auto_calibrate is not None else cfg.auto_calibrate)
    eff_pass = float(
        pass_threshold if pass_threshold is not None else cfg.pass_threshold
    )

    raw = compute_verifier_ensemble_scores(
        rows,
        judge_reliabilities=(
            [float(w) for w in judge_reliabilities]
            if judge_reliabilities is not None
            else None
        ),
        abstention_std_threshold=eff_abs,
        auto_calibrate=eff_cal,
        pass_threshold=eff_pass,
    )
    weights_list = [float(w) for w in raw["effective_judge_weights"]]
    mse_list = [float(m) for m in raw["judge_disagreement_mse"]]
    uniform_ref = 1.0 / float(num_judges)
    outliers = [
        names[idx]
        for idx, w in enumerate(weights_list)
        if num_judges >= 3 and w < cfg.outlier_weight_ratio * uniform_ref
    ]

    return VerifierEnsembleSummary(
        judge_names=names,
        consensus_scores=[float(x) for x in raw["consensus_scores"]],
        disagreement_stds=[float(x) for x in raw["disagreement_stds"]],
        sample_agreements=[float(x) for x in raw["sample_agreements"]],
        abstain_mask=[bool(x) for x in raw["abstain_mask"]],
        effective_judge_weights={names[i]: weights_list[i] for i in range(num_judges)},
        judge_disagreement_mse={names[i]: mse_list[i] for i in range(num_judges)},
        flagged_outlier_judges=outliers,
        mean_consensus_score=float(raw["mean_consensus_score"]),
        mean_agreement=float(raw["mean_agreement"]),
        abstention_rate=float(raw["abstention_rate"]),
        pass_rate=float(raw["pass_rate"]),
        effective_num_judges=float(raw["effective_num_judges"]),
        num_samples=int(raw["num_samples"]),
        num_judges=int(raw["num_judges"]),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


__all__ = [
    "VALID_PREFERENCE_METHODS",
    "PreferenceConfig",
    "PreferencePair",
    "PreferenceBatchResult",
    "build_preference_pairs_from_rollouts",
    "compute_preference_batch",
    "VerifierEnsembleConfig",
    "VerifierEnsembleSummary",
    "aggregate_verifier_ensemble",
]
