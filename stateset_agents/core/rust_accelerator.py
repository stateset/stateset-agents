"""
Rust-accelerated computation module for StateSet RL Framework.

This module provides Python bindings to high-performance Rust implementations
of critical RL operations. Falls back to pure Python implementations when
the Rust extension is not available.

Usage:
    from stateset_agents.core.rust_accelerator import (
        compute_group_advantages,
        compute_gae,
        normalize_rewards,
    )
"""

import logging
import math
from typing import Any, cast

import numpy as np

logger = logging.getLogger(__name__)

# Try to import Rust extension
_RUST_AVAILABLE = False
try:
    import stateset_rl_core as _rust_core

    _RUST_AVAILABLE = True
    logger.info("Rust acceleration enabled (stateset_rl_core)")
except ImportError:
    logger.info(
        "Rust acceleration not available. Install with: "
        "cd rust_core && maturin develop --release"
    )
    _rust_core = None


def is_rust_available() -> bool:
    """Check if Rust acceleration is available."""
    return _RUST_AVAILABLE


def compute_group_advantages(
    rewards: np.ndarray,
    baseline_type: str = "mean",
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute group-relative advantages for GRPO training.

    Uses Rust acceleration when available, falls back to NumPy.

    Args:
        rewards: 2D array of shape (num_groups, group_size) or 1D array
        baseline_type: "mean", "median", or "min"
        normalize: Whether to normalize advantages

    Returns:
        Array of advantages
    """
    rewards = np.asarray(rewards, dtype=np.float64)

    if _RUST_AVAILABLE and rewards.ndim == 2:
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.compute_group_advantages(rewards, baseline_type, normalize)
            ),
        )

    # Pure Python fallback
    if rewards.ndim == 1:
        rewards = rewards.reshape(1, -1)

    all_advantages: list[float] = []
    for group_rewards in rewards:
        if baseline_type == "median":
            baseline = np.median(group_rewards)
        elif baseline_type == "min":
            baseline = np.min(group_rewards)
        else:
            baseline = np.mean(group_rewards)

        advantages = group_rewards - baseline

        if normalize and len(advantages) > 1:
            std = np.std(advantages)
            if std > 1e-8:
                advantages = (advantages - np.mean(advantages)) / (std + 1e-8)

        all_advantages.extend(float(value) for value in advantages)

    return cast(np.ndarray, np.array(all_advantages, dtype=np.float64))


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> np.ndarray:
    """
    Compute Generalized Advantage Estimation.

    Args:
        rewards: Per-step rewards
        values: Value estimates (length = len(rewards) + 1 for bootstrap)
        gamma: Discount factor
        gae_lambda: GAE lambda parameter

    Returns:
        Array of advantage estimates
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if _RUST_AVAILABLE:
        return cast(
            np.ndarray,
            np.asarray(_rust_core.compute_gae(rewards, values, gamma, gae_lambda)),
        )

    # Pure Python fallback
    n = len(rewards)
    advantages: np.ndarray = np.zeros(n)
    gae = 0.0

    for t in reversed(range(n)):
        next_value = float(values[t + 1]) if t + 1 < len(values) else 0.0
        current_value = float(values[t]) if t < len(values) else 0.0

        delta = rewards[t] + gamma * next_value - current_value
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae

    return advantages


def batch_compute_gae(
    all_rewards: list[np.ndarray],
    all_values: list[np.ndarray],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> list[np.ndarray]:
    """
    Batch compute GAE for multiple trajectories in parallel.

    Args:
        all_rewards: List of reward arrays
        all_values: List of value arrays
        gamma: Discount factor
        gae_lambda: GAE lambda parameter

    Returns:
        List of advantage arrays
    """
    all_rewards = [np.asarray(r, dtype=np.float64) for r in all_rewards]
    all_values = [np.asarray(v, dtype=np.float64) for v in all_values]

    if _RUST_AVAILABLE:
        return [
            cast(np.ndarray, np.asarray(a))
            for a in _rust_core.batch_compute_gae(
                all_rewards, all_values, gamma, gae_lambda
            )
        ]

    # Sequential fallback
    return [
        compute_gae(r, v, gamma, gae_lambda)
        for r, v in zip(all_rewards, all_values, strict=False)
    ]


def normalize_rewards(
    rewards: np.ndarray,
    running_mean: float = 0.0,
    running_var: float = 1.0,
    count: int = 0,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, float, float, int]:
    """
    Normalize rewards using running statistics.

    Args:
        rewards: Rewards to normalize
        running_mean: Current running mean
        running_var: Current running variance
        count: Current sample count
        epsilon: Numerical stability constant

    Returns:
        Tuple of (normalized_rewards, new_mean, new_var, new_count)
    """
    rewards = np.asarray(rewards, dtype=np.float64)

    if _RUST_AVAILABLE:
        raw_normalized, raw_mean, raw_var, raw_count = _rust_core.normalize_rewards(
            rewards, running_mean, running_var, count, epsilon
        )
        return (
            cast(np.ndarray, np.asarray(raw_normalized)),
            float(raw_mean),
            float(raw_var),
            int(raw_count),
        )

    # Pure Python Welford's algorithm
    mean = running_mean
    m2 = running_var * count
    n = count

    for reward in rewards:
        n += 1
        delta = reward - mean
        mean += delta / n
        delta2 = reward - mean
        m2 += delta * delta2

    new_var = m2 / n if n > 1 else 0.0
    std = np.sqrt(new_var + epsilon)
    normalized = (rewards - mean) / std

    return normalized, mean, new_var, n


def clip_rewards(
    rewards: np.ndarray,
    min_val: float,
    max_val: float,
) -> np.ndarray:
    """Clip rewards to a specified range."""
    rewards = np.asarray(rewards, dtype=np.float64)

    if _RUST_AVAILABLE:
        return cast(
            np.ndarray, np.asarray(_rust_core.clip_rewards(rewards, min_val, max_val))
        )

    return cast(np.ndarray, np.clip(rewards, min_val, max_val))


def compute_gspo_importance_ratios(
    log_probs_new: np.ndarray,
    log_probs_old: np.ndarray,
    sequence_lengths: np.ndarray,
) -> np.ndarray:
    """
    Compute GSPO sequence-level importance ratios.

    Implements: s_i(θ) = (π_θ(y_i|x) / π_θ_old(y_i|x))^(1/|y_i|)

    Args:
        log_probs_new: Sum of log probs under new policy per sequence
        log_probs_old: Sum of log probs under old policy per sequence
        sequence_lengths: Length of each sequence

    Returns:
        Array of importance ratios
    """
    log_probs_new = np.asarray(log_probs_new, dtype=np.float64)
    log_probs_old = np.asarray(log_probs_old, dtype=np.float64)
    sequence_lengths = np.asarray(sequence_lengths, dtype=np.int64)

    if _RUST_AVAILABLE:
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.compute_gspo_importance_ratios(
                    log_probs_new, log_probs_old, sequence_lengths
                )
            ),
        )

    # Pure Python fallback
    log_ratios = log_probs_new - log_probs_old
    lengths = np.maximum(sequence_lengths, 1)  # Avoid division by zero
    normalized_log_ratios = log_ratios / lengths
    return cast(np.ndarray, np.exp(normalized_log_ratios))


def apply_gspo_clipping(
    ratios: np.ndarray,
    advantages: np.ndarray,
    clip_left: float = 3e-4,
    clip_right: float = 4e-4,
) -> np.ndarray:
    """
    Apply GSPO clipping to importance ratios.

    Args:
        ratios: Importance ratios
        advantages: Advantage values
        clip_left: Left clipping bound
        clip_right: Right clipping bound

    Returns:
        Clipped surrogate objectives
    """
    ratios = np.asarray(ratios, dtype=np.float64)
    advantages = np.asarray(advantages, dtype=np.float64)

    if _RUST_AVAILABLE:
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.apply_gspo_clipping(
                    ratios, advantages, clip_left, clip_right
                )
            ),
        )

    # Pure Python fallback
    unclipped = ratios * advantages
    clipped_ratios = np.where(
        advantages >= 0,
        np.minimum(ratios, 1.0 + clip_right),
        np.maximum(ratios, 1.0 - clip_left),
    )
    clipped = clipped_ratios * advantages
    return cast(np.ndarray, np.minimum(unclipped, clipped))


def compute_ppo_surrogate(
    ratios: np.ndarray,
    advantages: np.ndarray,
    clip_epsilon: float = 0.2,
) -> np.ndarray:
    """
    Compute PPO clipped surrogate objective.

    Args:
        ratios: Importance ratios (π_new / π_old)
        advantages: Advantage estimates
        clip_epsilon: PPO clipping parameter

    Returns:
        Clipped surrogate objectives
    """
    ratios = np.asarray(ratios, dtype=np.float64)
    advantages = np.asarray(advantages, dtype=np.float64)

    if _RUST_AVAILABLE:
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.compute_ppo_surrogate(ratios, advantages, clip_epsilon)
            ),
        )

    unclipped = ratios * advantages
    clipped = np.clip(ratios, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    return cast(np.ndarray, np.minimum(unclipped, clipped))


def compute_dr_grpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Compute Dr. GRPO unscaled group-mean advantages (zero std division).

    Uses Rayon-parallel Rust ``stateset_rl_core.compute_dr_grpo_advantages``
    when available and falls back to NumPy with identical output.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return cast(np.ndarray, np.array([], dtype=np.float64))
    if arr.ndim == 1:
        arr_2d = arr.reshape(1, -1)
    else:
        arr_2d = arr

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_dr_grpo_advantages"):
        return cast(
            np.ndarray,
            np.asarray(_rust_core.compute_dr_grpo_advantages(arr_2d), dtype=np.float64),
        )

    if arr_2d.shape[1] <= 1:
        return cast(np.ndarray, np.zeros(arr_2d.size, dtype=np.float64))
    means = np.mean(arr_2d, axis=1, keepdims=True)
    return cast(np.ndarray, (arr_2d - means).reshape(-1).astype(np.float64))


def compute_cispo_surrogate(
    ratios: np.ndarray,
    advantages: np.ndarray,
    logp_cur: np.ndarray,
    is_cap: float = 5.0,
) -> np.ndarray:
    """Compute per-element CISPO surrogate loss: ``-min(ratio, is_cap) * adv * logp_cur``."""
    r = np.asarray(ratios, dtype=np.float64)
    a = np.asarray(advantages, dtype=np.float64)
    lp = np.asarray(logp_cur, dtype=np.float64)

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_cispo_surrogate"):
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.compute_cispo_surrogate(r, a, lp, float(is_cap)),
                dtype=np.float64,
            ),
        )

    weight = np.minimum(r, float(is_cap))
    return cast(np.ndarray, (-weight * a * lp).astype(np.float64))


def compute_dr_cispo_batch_loss(
    logp_cur: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    *,
    is_cap: float = 5.0,
    ratio_clamp: float = 20.0,
    max_completion_length: int | None = None,
) -> tuple[float, float, float]:
    """Compute scalar Dr. GRPO + CISPO batch loss, clip fraction, and mean ratio."""
    cur = np.asarray(logp_cur, dtype=np.float64)
    old = np.asarray(logp_old, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=np.float64)

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_dr_cispo_batch_loss"):
        loss_v, clip_v, ratio_v = _rust_core.compute_dr_cispo_batch_loss(
            cur,
            old,
            adv,
            m,
            float(is_cap),
            float(ratio_clamp),
            int(max_completion_length) if max_completion_length is not None else None,
        )
        return float(loss_v), float(clip_v), float(ratio_v)

    if cur.size == 0:
        return 0.0, 0.0, 1.0
    diff = np.clip(cur - old, -float(ratio_clamp), float(ratio_clamp))
    ratio = np.exp(diff)
    weight = np.minimum(ratio, float(is_cap))
    per_tok = -weight * adv[:, None] * cur
    active = m > 0.0
    loss_sum = float(np.sum(per_tok * np.where(active, m, 0.0)))
    mask_sum = float(np.sum(np.where(active, m, 0.0)))
    clipped_sum = float(np.sum(np.where(active & (ratio > float(is_cap)), m, 0.0)))
    ratio_sum = float(np.sum(np.where(active, ratio * m, 0.0)))
    if max_completion_length is not None and max_completion_length > 0:
        denom = float(cur.shape[0] * int(max_completion_length))
    else:
        denom = max(mask_sum, 1.0)
    safe_mask = max(mask_sum, 1.0)
    return loss_sum / denom, clipped_sum / safe_mask, ratio_sum / safe_mask


def compute_token_kl_divergence(
    logp_cur: np.ndarray,
    logp_ref: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    estimator: str = "k3",
    clamp: float = 20.0,
) -> tuple[float, float, int]:
    """Compute masked token-level KL divergence using Schulman's k1, k2, or k3 estimator.

    Args:
        logp_cur: Current policy token log-probabilities ``[B, T]`` (or 1D ``[T]``).
        logp_ref: Reference policy token log-probabilities matching ``logp_cur``.
        mask: Optional float mask matching ``logp_cur`` (defaults to all ones).
        estimator: ``"k1"``, ``"k2"``, or ``"k3"`` (default, unbiased non-negative).
        clamp: Symmetric clamp on ``logp_ref - logp_cur`` before exponentiation.

    Returns:
        Tuple of ``(mean_kl, max_kl, active_tokens)``.
    """
    if estimator not in ("k1", "k2", "k3"):
        raise ValueError(
            f"Unsupported KL estimator '{estimator}'; expected one of 'k1', 'k2', 'k3'"
        )
    cur = np.ascontiguousarray(logp_cur, dtype=np.float64)
    ref = np.ascontiguousarray(logp_ref, dtype=np.float64)
    if cur.ndim == 1:
        cur = cur.reshape(1, -1)
    if ref.ndim == 1:
        ref = ref.reshape(1, -1)
    if cur.shape != ref.shape:
        raise ValueError("Shape mismatch between logp_cur and logp_ref")
    if mask is None:
        m = np.ones_like(cur, dtype=np.float64)
    else:
        m = np.ascontiguousarray(mask, dtype=np.float64)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        if m.shape != cur.shape:
            raise ValueError("Shape mismatch between logp_cur and mask")

    if cur.size == 0:
        return 0.0, 0.0, 0

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_token_kl_divergence"):
        mean_kl, max_kl, active = _rust_core.compute_token_kl_divergence(
            cur, ref, m, str(estimator), float(clamp)
        )
        return float(mean_kl), float(max_kl), int(active)

    active_mask = m > 0.0
    active_count = int(np.sum(active_mask))
    if active_count == 0:
        return 0.0, 0.0, 0
    weights = m[active_mask]
    mask_sum = float(np.sum(weights))
    if mask_sum <= 0.0:
        return 0.0, 0.0, 0
    d = np.clip(ref[active_mask] - cur[active_mask], -float(clamp), float(clamp))
    if estimator == "k1":
        kl = -d
    elif estimator == "k2":
        kl = 0.5 * d * d
    else:
        kl = np.exp(d) - d - 1.0
    return float(np.sum(kl * weights) / mask_sum), float(np.max(kl)), active_count


def compute_sequence_ratio_stats(
    logp_cur: np.ndarray,
    logp_old: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    is_cap: float = 5.0,
    ratio_clamp: float = 20.0,
) -> dict[str, float | int]:
    """Fused importance-ratio diagnostics: mean/max ratio, clip & CISPO cap fractions, Kish ESS, and GSPO sequence ratio."""
    cur = np.ascontiguousarray(logp_cur, dtype=np.float64)
    old = np.ascontiguousarray(logp_old, dtype=np.float64)
    if cur.ndim == 1:
        cur = cur.reshape(1, -1)
    if old.ndim == 1:
        old = old.reshape(1, -1)
    if cur.shape != old.shape:
        raise ValueError("Shape mismatch between logp_cur and logp_old")
    if mask is None:
        m = np.ones_like(cur, dtype=np.float64)
    else:
        m = np.ascontiguousarray(mask, dtype=np.float64)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        if m.shape != cur.shape:
            raise ValueError("Shape mismatch between logp_cur and mask")

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_sequence_ratio_stats"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_sequence_ratio_stats(
                cur,
                old,
                m,
                float(clip_low),
                float(clip_high),
                float(is_cap),
                float(ratio_clamp),
            ),
        )
        return {
            "ratio_mean": float(raw["ratio_mean"]),
            "ratio_max": float(raw["ratio_max"]),
            "clip_fraction": float(raw["clip_fraction"]),
            "cispo_cap_fraction": float(raw["cispo_cap_fraction"]),
            "effective_sample_size": float(raw["effective_sample_size"]),
            "gspo_mean_seq_ratio": float(raw["gspo_mean_seq_ratio"]),
            "active_tokens": int(raw["active_tokens"]),
        }

    empty: dict[str, float | int] = {
        "ratio_mean": 1.0,
        "ratio_max": 1.0,
        "clip_fraction": 0.0,
        "cispo_cap_fraction": 0.0,
        "effective_sample_size": 0.0,
        "gspo_mean_seq_ratio": 1.0,
        "active_tokens": 0,
    }
    if cur.size == 0:
        return empty
    active = m > 0.0
    active_tokens = int(np.sum(active))
    if active_tokens == 0:
        return empty

    w_pos = np.where(active, m, 0.0)
    mask_sum = float(np.sum(w_pos))
    if mask_sum <= 0.0:
        return empty

    raw_diff = cur - old
    clamped = np.clip(raw_diff, -float(ratio_clamp), float(ratio_clamp))
    r_active = np.exp(clamped[active])
    w_active = m[active]
    ratio_sum = float(np.sum(r_active * w_active))
    ratio_sq_sum = float(np.sum((r_active * r_active) * w_active))
    lo = 1.0 - float(clip_low)
    hi = 1.0 + float(clip_high)
    clip_sum = float(np.sum(w_active[(r_active < lo) | (r_active > hi)]))
    cispo_sum = float(np.sum(w_active[r_active > float(is_cap)]))

    row_m = np.sum(w_pos, axis=1)
    valid_rows = row_m > 0.0
    if np.any(valid_rows):
        row_log = np.sum(raw_diff * w_pos, axis=1)[valid_rows] / row_m[valid_rows]
        gspo_mean = float(
            np.mean(np.exp(np.clip(row_log, -float(ratio_clamp), float(ratio_clamp))))
        )
    else:
        gspo_mean = 1.0

    return {
        "ratio_mean": ratio_sum / mask_sum,
        "ratio_max": float(np.max(r_active)),
        "clip_fraction": clip_sum / mask_sum,
        "cispo_cap_fraction": cispo_sum / mask_sum,
        "effective_sample_size": (
            (ratio_sum * ratio_sum) / ratio_sq_sum if ratio_sq_sum > 0.0 else 0.0
        ),
        "gspo_mean_seq_ratio": gspo_mean,
        "active_tokens": active_tokens,
    }


def assess_rollout_health(
    logp_cur: np.ndarray,
    logp_old: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    logp_ref: np.ndarray | None = None,
    policy_lag: int = 0,
    kl_estimator: str = "k3",
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    is_cap: float = 5.0,
    max_kl: float = 0.15,
    min_ess_ratio: float = 0.25,
    max_cispo_cap_fraction: float = 0.15,
    max_clip_fraction: float = 0.35,
    max_policy_lag: int = 2,
) -> dict[str, Any]:
    """Sub-millisecond Rust-accelerated off-policy rollout staleness & KL guard.

    Combines Kish effective sample size (ESS), PPO/DAPO clip fraction, CISPO
    importance-weight cap saturation, GSPO sequence ratio, and optional
    Schulman ``k1``/``k2``/``k3`` KL divergence into a single actionable verdict
    (``CONTINUE``, ``THROTTLE_ROLLOUTS``, ``SYNC_WEIGHTS_NOW``, or ``ROLLBACK``).
    """
    ratio_stats = compute_sequence_ratio_stats(
        logp_cur,
        logp_old,
        mask,
        clip_low=clip_low,
        clip_high=clip_high,
        is_cap=is_cap,
    )
    active_tokens = int(ratio_stats["active_tokens"])
    ess = float(ratio_stats["effective_sample_size"])
    ess_ratio = ess / max(active_tokens, 1) if active_tokens > 0 else 1.0

    kl_mean = 0.0
    kl_max = 0.0
    if logp_ref is not None:
        kl_mean, kl_max, _ = compute_token_kl_divergence(
            logp_cur, logp_ref, mask, estimator=kl_estimator
        )

    reasons: list[str] = []
    action = "CONTINUE"
    status = "healthy"

    if active_tokens == 0:
        reasons.append("no_active_tokens")
    else:
        if logp_ref is not None and kl_mean > 2.0 * max_kl:
            action = "ROLLBACK"
            status = "critical"
            reasons.append(
                f"kl_{kl_estimator}_critical:{kl_mean:.4f}>{2.0 * max_kl:.4f}"
            )
        elif ess_ratio < 0.5 * min_ess_ratio:
            action = "ROLLBACK"
            status = "critical"
            reasons.append(f"ess_collapse:{ess_ratio:.3f}<{0.5 * min_ess_ratio:.3f}")
        elif float(ratio_stats["ratio_max"]) > 50.0:
            action = "ROLLBACK"
            status = "critical"
            reasons.append(f"ratio_spike:{float(ratio_stats['ratio_max']):.2f}>50.0")
        else:
            if policy_lag > max_policy_lag:
                action = "SYNC_WEIGHTS_NOW"
                status = "degraded"
                reasons.append(f"policy_lag:{policy_lag}>{max_policy_lag}")
            if ess_ratio < min_ess_ratio:
                action = "SYNC_WEIGHTS_NOW"
                status = "degraded"
                reasons.append(f"low_ess_ratio:{ess_ratio:.3f}<{min_ess_ratio:.3f}")
            if float(ratio_stats["cispo_cap_fraction"]) > max_cispo_cap_fraction:
                action = "SYNC_WEIGHTS_NOW"
                status = "degraded"
                reasons.append(
                    f"cispo_cap_saturated:{float(ratio_stats['cispo_cap_fraction']):.3f}>{max_cispo_cap_fraction:.3f}"
                )
            if action == "CONTINUE":
                if logp_ref is not None and kl_mean > max_kl:
                    action = "THROTTLE_ROLLOUTS"
                    status = "warning"
                    reasons.append(
                        f"kl_{kl_estimator}_elevated:{kl_mean:.4f}>{max_kl:.4f}"
                    )
                if float(ratio_stats["clip_fraction"]) > max_clip_fraction:
                    action = "THROTTLE_ROLLOUTS"
                    status = "warning"
                    reasons.append(
                        f"high_clip_fraction:{float(ratio_stats['clip_fraction']):.3f}>{max_clip_fraction:.3f}"
                    )

    return {
        "status": status,
        "action": action,
        "reasons": reasons,
        "rust_accelerated": bool(_RUST_AVAILABLE),
        "ess_ratio": round(float(ess_ratio), 6),
        "kl_estimator": kl_estimator,
        "kl_mean": round(float(kl_mean), 6),
        "kl_max": round(float(kl_max), 6),
        "policy_lag": int(policy_lag),
        "ratio_stats": ratio_stats,
    }


def score_hierarchical_rubric(
    passed: list[bool],
    issue_groups: list[str],
    *,
    criteria_weight: float = 0.50,
    issue_group_weight: float = 0.35,
    all_pass_bonus: float = 0.15,
) -> dict[str, Any]:
    """Score binary rubric verdicts across issue groups with enforced zero length penalty."""
    if _RUST_AVAILABLE and hasattr(_rust_core, "score_hierarchical_rubric"):
        return dict(
            _rust_core.score_hierarchical_rubric(
                [bool(p) for p in passed],
                [str(g) for g in issue_groups],
                float(criteria_weight),
                float(issue_group_weight),
                float(all_pass_bonus),
            )
        )

    total = min(len(passed), len(issue_groups))
    if total == 0:
        return {
            "reward": 0.0,
            "criteria_passed": 0,
            "criteria_total": 0,
            "criteria_fraction": 0.0,
            "issue_groups_passed": 0,
            "issue_groups_total": 0,
            "issue_group_fraction": 0.0,
            "all_criteria_passed": False,
            "all_pass_bonus_awarded": 0.0,
            "length_penalty": 0.0,
        }

    c_pass = sum(1 for i in range(total) if passed[i])
    c_frac = c_pass / total
    grouped: dict[str, list[bool]] = {}
    for i in range(total):
        grouped.setdefault(str(issue_groups[i]), []).append(bool(passed[i]))
    g_total = len(grouped)
    g_pass = sum(1 for items in grouped.values() if all(items))
    g_frac = g_pass / g_total
    all_ok = c_pass == total
    bonus = float(all_pass_bonus) if all_ok else 0.0
    reward = (
        float(criteria_weight) * c_frac + float(issue_group_weight) * g_frac + bonus
    )
    return {
        "reward": round(float(reward), 6),
        "criteria_passed": c_pass,
        "criteria_total": total,
        "criteria_fraction": round(float(c_frac), 6),
        "issue_groups_passed": g_pass,
        "issue_groups_total": g_total,
        "issue_group_fraction": round(float(g_frac), 6),
        "all_criteria_passed": all_ok,
        "all_pass_bonus_awarded": round(float(bonus), 6),
        "length_penalty": 0.0,
    }


def batch_score_hierarchical_rubrics(
    batch_passed: list[list[bool]] | np.ndarray,
    batch_issue_groups: list[list[str]] | list[str] | np.ndarray,
    *,
    criteria_weight: float = 0.50,
    issue_group_weight: float = 0.35,
    all_pass_bonus: float = 0.15,
) -> np.ndarray:
    """Batch-score multiple rubric verdict sequences (Rayon-parallel when Rust is installed).

    Accepts either:
    - Homogeneous zero-copy matrix form: ``batch_passed`` as 2D bool array ``[N, C]``
      and ``batch_issue_groups`` as 1D group labels/IDs ``[C]`` (shared rubric), OR
    - Ragged per-row lists: ``batch_passed: list[list[bool]]`` and
      ``batch_issue_groups: list[list[str]]``.
    """
    is_shared_matrix = isinstance(batch_passed, np.ndarray) and batch_passed.ndim == 2
    if is_shared_matrix:
        mat = np.ascontiguousarray(batch_passed, dtype=np.bool_)
        if isinstance(batch_issue_groups, np.ndarray) and np.issubdtype(
            batch_issue_groups.dtype, np.integer
        ):
            gids = np.ascontiguousarray(batch_issue_groups, dtype=np.int64)
        else:
            label_map: dict[str, int] = {}
            raw_labels = (
                batch_issue_groups[0]
                if isinstance(batch_issue_groups, list)
                and batch_issue_groups
                and isinstance(batch_issue_groups[0], list)
                else batch_issue_groups
            )
            gids = np.array(
                [label_map.setdefault(str(lbl), len(label_map)) for lbl in raw_labels],
                dtype=np.int64,
            )
        if _RUST_AVAILABLE and hasattr(
            _rust_core, "batch_score_hierarchical_rubrics_matrix"
        ):
            return cast(
                np.ndarray,
                np.asarray(
                    _rust_core.batch_score_hierarchical_rubrics_matrix(
                        mat,
                        gids,
                        float(criteria_weight),
                        float(issue_group_weight),
                        float(all_pass_bonus),
                    ),
                    dtype=np.float64,
                ),
            )
        groups_str = [str(g) for g in gids.tolist()]
        return cast(
            np.ndarray,
            np.array(
                [
                    score_hierarchical_rubric(
                        row.tolist(),
                        groups_str,
                        criteria_weight=criteria_weight,
                        issue_group_weight=issue_group_weight,
                        all_pass_bonus=all_pass_bonus,
                    )["reward"]
                    for row in mat
                ],
                dtype=np.float64,
            ),
        )

    passed_rows = cast(list[list[bool]], batch_passed)
    group_rows = cast(list[list[str]], batch_issue_groups)
    if _RUST_AVAILABLE and hasattr(_rust_core, "batch_score_hierarchical_rubrics"):
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.batch_score_hierarchical_rubrics(
                    passed_rows,
                    group_rows,
                    float(criteria_weight),
                    float(issue_group_weight),
                    float(all_pass_bonus),
                ),
                dtype=np.float64,
            ),
        )
    return cast(
        np.ndarray,
        np.array(
            [
                score_hierarchical_rubric(
                    p,
                    g,
                    criteria_weight=criteria_weight,
                    issue_group_weight=issue_group_weight,
                    all_pass_bonus=all_pass_bonus,
                )["reward"]
                for p, g in zip(passed_rows, group_rows, strict=False)
            ],
            dtype=np.float64,
        ),
    )


def compute_gigpo_step_advantages(
    episode_rewards: list[float] | np.ndarray,
    step_rewards: list[list[float]],
    anchor_state_ids: list[list[int]],
    *,
    episode_weight: float = 1.0,
    step_weight: float = 0.5,
    gamma: float = 0.98,
    normalize_std: bool = False,
) -> dict[str, Any]:
    """Compute GiGPO macro episode + micro anchor-state step-group advantages.

    Uses Rust ``stateset_rl_core.compute_gigpo_step_advantages`` when available
    and falls back to an exact pure-Python implementation otherwise.
    """
    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_gigpo_step_advantages"):
        ep_in = (
            episode_rewards.tolist()
            if isinstance(episode_rewards, np.ndarray)
            else episode_rewards
        )
        try:
            raw = cast(
                dict[str, Any],
                _rust_core.compute_gigpo_step_advantages(
                    ep_in,
                    step_rewards,
                    anchor_state_ids,
                    float(episode_weight),
                    float(step_weight),
                    float(gamma),
                    bool(normalize_std),
                ),
            )
        except OverflowError:
            masked_anchors = [
                [int(a) & 0xFFFFFFFFFFFFFFFF for a in row] for row in anchor_state_ids
            ]
            raw = cast(
                dict[str, Any],
                _rust_core.compute_gigpo_step_advantages(
                    ep_in,
                    step_rewards,
                    masked_anchors,
                    float(episode_weight),
                    float(step_weight),
                    float(gamma),
                    bool(normalize_std),
                ),
            )
        raw["rust_accelerated"] = True
        return raw

    ep_list = [
        float(v) if np.isfinite(float(v)) else 0.0
        for v in np.asarray(episode_rewards).tolist()
    ]
    step_list = [
        [float(x) if np.isfinite(float(x)) else 0.0 for x in row]
        for row in step_rewards
    ]
    anchor_list = [
        [int(a) & 0xFFFFFFFFFFFFFFFF for a in row] for row in anchor_state_ids
    ]

    n = min(len(ep_list), len(step_list), len(anchor_list))
    if n == 0:
        return {
            "episode_advantages": [],
            "step_returns": [],
            "step_advantages": [],
            "turn_advantages": [],
            "anchor_group_count": 0,
            "shared_step_fraction": 0.0,
            "rust_accelerated": False,
        }

    g = max(0.0, min(1.0, float(gamma) if np.isfinite(float(gamma)) else 0.0))
    w_ep = float(episode_weight) if np.isfinite(float(episode_weight)) else 0.0
    w_step = float(step_weight) if np.isfinite(float(step_weight)) else 0.0

    clean_ep = ep_list[:n]
    if n <= 1:
        ep_advs = [0.0] * n
    else:
        ep_mean = sum(clean_ep) / n
        centered = [r - ep_mean for r in clean_ep]
        if normalize_std:
            var = sum(c * c for c in centered) / n
            std = float(np.sqrt(var))
            ep_advs = [c / std for c in centered] if std > 1e-8 else [0.0] * n
        else:
            ep_advs = centered

    step_returns: list[list[float]] = []
    step_advantages: list[list[float]] = []
    anchor_groups: dict[int, list[tuple[int, int]]] = {}
    total_steps = 0

    for i in range(n):
        t_len = min(len(step_list[i]), len(anchor_list[i]))
        rets = [0.0] * t_len
        running = 0.0
        for t in range(t_len - 1, -1, -1):
            running = step_list[i][t] + g * running
            rets[t] = running
        for t in range(t_len):
            anchor_groups.setdefault(anchor_list[i][t], []).append((i, t))
        total_steps += t_len
        step_returns.append(rets)
        step_advantages.append([0.0] * t_len)

    anchor_group_count = 0
    shared_steps = 0
    for members in anchor_groups.values():
        m = len(members)
        if m < 2:
            continue
        anchor_group_count += 1
        shared_steps += m
        mean_g = sum(step_returns[ep][t] for ep, t in members) / m
        if normalize_std:
            var = sum((step_returns[ep][t] - mean_g) ** 2 for ep, t in members) / m
            std = float(np.sqrt(var))
            if std > 1e-8:
                for ep, t in members:
                    step_advantages[ep][t] = (step_returns[ep][t] - mean_g) / std
        else:
            for ep, t in members:
                step_advantages[ep][t] = step_returns[ep][t] - mean_g

    turn_advantages = [
        [w_ep * ep_advs[i] + w_step * sa for sa in step_advantages[i]] for i in range(n)
    ]
    shared_step_fraction = (shared_steps / total_steps) if total_steps > 0 else 0.0
    return {
        "episode_advantages": ep_advs,
        "step_returns": step_returns,
        "step_advantages": step_advantages,
        "turn_advantages": turn_advantages,
        "anchor_group_count": anchor_group_count,
        "shared_step_fraction": shared_step_fraction,
        "rust_accelerated": False,
    }


def batch_expand_turn_advantages(
    turn_advantages: list[list[float]] | list[tuple[float, ...]],
    turn_spans: list[list[tuple[int, int]]],
    seq_len: int,
) -> np.ndarray:
    """Expand per-turn advantages onto a ``[B, seq_len]`` float64 matrix.

    Prompt, tool-observation, and pad positions remain exact ``0.0``.
    Uses Rayon-parallel ``stateset_rl_core.batch_expand_turn_advantages`` when available.
    """
    bsz = len(turn_advantages)
    t_len = max(0, int(seq_len))
    if bsz == 0 or t_len == 0:
        return cast(np.ndarray, np.zeros((bsz, t_len), dtype=np.float64))

    if _RUST_AVAILABLE and hasattr(_rust_core, "batch_expand_turn_advantages"):
        spans_in = (
            turn_spans
            if len(turn_spans) >= bsz
            else [*turn_spans, *([] for _ in range(bsz - len(turn_spans)))]
        )
        return cast(
            np.ndarray,
            np.asarray(
                _rust_core.batch_expand_turn_advantages(
                    turn_advantages, spans_in, t_len
                ),
                dtype=np.float64,
            ),
        )

    adv_rows = [[float(x) for x in row] for row in turn_advantages]
    span_rows = [
        [(max(0, int(s)), max(0, int(e))) for s, e in row] for row in turn_spans
    ]
    if len(span_rows) < bsz:
        span_rows.extend([[] for _ in range(bsz - len(span_rows))])

    out: np.ndarray[Any, np.dtype[np.float64]] = np.zeros(
        (bsz, t_len), dtype=np.float64
    )
    for b in range(bsz):
        for adv, (s, e) in zip(adv_rows[b], span_rows[b], strict=False):
            lo = min(s, t_len)
            hi = min(e, t_len)
            if lo < hi:
                out[b, lo:hi] = adv if np.isfinite(adv) else 0.0
    return cast(np.ndarray, out)


def compute_opd_reverse_kl_advantages(
    student_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    rl_advantages: np.ndarray | None = None,
    opd_coef: float = 1.0,
    rl_coef: float = 1.0,
    adv_clip: float = 5.0,
    center_per_token: bool = False,
) -> dict[str, Any]:
    """Compute dense On-Policy Reverse-KL Distillation (OPD) + optional RL blend.

    Uses Rust ``stateset_rl_core.compute_opd_reverse_kl_advantages`` when installed
    with a bit-exact NumPy fallback. Inactive mask positions remain exact ``0.0``.
    """
    s = np.ascontiguousarray(student_logprobs, dtype=np.float64)
    t = np.ascontiguousarray(teacher_logprobs, dtype=np.float64)
    if s.ndim == 1:
        s = s.reshape(1, -1)
    if t.ndim == 1:
        t = t.reshape(1, -1)
    if s.shape != t.shape:
        raise ValueError("Shape mismatch between student_logprobs and teacher_logprobs")
    if mask is None:
        m = np.ones_like(s, dtype=np.float64)
    else:
        m = np.ascontiguousarray(mask, dtype=np.float64)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        if m.shape != s.shape:
            raise ValueError("Shape mismatch between student_logprobs and mask")

    rl_arr: np.ndarray | None = None
    if rl_advantages is not None:
        rl_raw = np.asarray(rl_advantages, dtype=np.float64)
        if rl_raw.ndim == 1 and rl_raw.shape[0] == s.shape[0]:
            rl_arr = np.ascontiguousarray(
                np.broadcast_to(rl_raw[:, None], s.shape), dtype=np.float64
            )
        else:
            if rl_raw.ndim == 1:
                rl_raw = rl_raw.reshape(1, -1)
            if rl_raw.shape != s.shape:
                raise ValueError(
                    "Shape mismatch between rl_advantages and student_logprobs"
                )
            rl_arr = np.ascontiguousarray(rl_raw, dtype=np.float64)

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_opd_reverse_kl_advantages"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_opd_reverse_kl_advantages(
                s,
                t,
                m,
                rl_arr,
                float(opd_coef),
                float(rl_coef),
                float(adv_clip),
                bool(center_per_token),
            ),
        )
        return {
            "advantages": np.asarray(raw["advantages"], dtype=np.float64),
            "reverse_kl_mean": float(raw["reverse_kl_mean"]),
            "mean_logprob_gap": float(raw["mean_logprob_gap"]),
            "clipped_fraction": float(raw["clipped_fraction"]),
            "active_tokens": int(raw["active_tokens"]),
            "rust_accelerated": True,
        }

    if s.size == 0:
        return {
            "advantages": np.zeros_like(s, dtype=np.float64),
            "reverse_kl_mean": 0.0,
            "mean_logprob_gap": 0.0,
            "clipped_fraction": 0.0,
            "active_tokens": 0,
            "rust_accelerated": False,
        }

    m_clean = np.where(np.isfinite(m), m, 0.0)
    active = m_clean > 0.0
    active_tokens = int(np.sum(active))
    mask_sum = float(np.sum(np.where(active, m_clean, 0.0)))
    if active_tokens == 0 or mask_sum <= 0.0:
        return {
            "advantages": np.zeros_like(s, dtype=np.float64),
            "reverse_kl_mean": 0.0,
            "mean_logprob_gap": 0.0,
            "clipped_fraction": 0.0,
            "active_tokens": 0,
            "rust_accelerated": False,
        }

    clip_bound = max(
        abs(float(adv_clip) if np.isfinite(float(adv_clip)) else 0.0), 1e-6
    )
    w_opd = float(opd_coef) if np.isfinite(float(opd_coef)) else 0.0
    w_rl = float(rl_coef) if np.isfinite(float(rl_coef)) else 0.0

    s_clean = np.where(np.isfinite(s), s, 0.0)
    t_clean = np.where(np.isfinite(t), t, 0.0)
    gap = t_clean - s_clean
    d_kl = np.clip(gap, -20.0, 20.0)
    k3 = np.exp(d_kl) - d_kl - 1.0
    clipped_gap = np.clip(gap, -clip_bound, clip_bound)

    w_act = np.where(active, m_clean, 0.0)
    kl_mean = float(np.sum(k3 * w_act) / mask_sum)
    gap_mean = float(np.sum(gap * w_act) / mask_sum)
    clipped_frac = float(
        np.sum(np.where(active & (np.abs(gap) > clip_bound), m_clean, 0.0)) / mask_sum
    )
    opd_mean = (
        float(np.sum(clipped_gap * w_act) / mask_sum) if center_per_token else 0.0
    )

    rl_term = (
        w_rl * np.where(np.isfinite(rl_arr), rl_arr, 0.0)
        if rl_arr is not None
        else np.zeros_like(s, dtype=np.float64)
    )
    adv_out = np.where(active, rl_term + w_opd * (clipped_gap - opd_mean), 0.0)
    return {
        "advantages": cast(np.ndarray, adv_out.astype(np.float64)),
        "reverse_kl_mean": kl_mean,
        "mean_logprob_gap": gap_mean,
        "clipped_fraction": clipped_frac,
        "active_tokens": active_tokens,
        "rust_accelerated": False,
    }


def compute_tree_branch_advantages(
    parent_ids: list[int],
    node_rewards: list[float],
    is_leaf: list[bool],
    *,
    gamma: float = 1.0,
    normalize_std: bool = False,
    leave_one_out: bool = False,
) -> dict[str, Any]:
    """Bottom-up TreeRPO / TreePO branching credit assignment over a rollout tree.

    Uses Rust ``stateset_rl_core.compute_tree_branch_advantages`` when installed,
    failing closed on invalid parent links or cycles.
    """
    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_tree_branch_advantages"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_tree_branch_advantages(
                parent_ids,
                node_rewards,
                is_leaf,
                float(gamma),
                bool(normalize_std),
                bool(leave_one_out),
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    from collections import deque

    n = min(len(parent_ids), len(node_rewards), len(is_leaf))
    if n == 0:
        return {
            "node_values": [],
            "node_advantages": [],
            "branch_point_count": 0,
            "leaf_count": 0,
            "max_depth": 0,
            "prefix_sharing_savings": 0.0,
            "rust_accelerated": False,
        }

    g = max(0.0, min(1.0, float(gamma) if np.isfinite(float(gamma)) else 0.0))
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i in range(n):
        p = int(parent_ids[i])
        if p < 0:
            roots.append(i)
        else:
            if p >= n or p == i:
                raise ValueError(f"Invalid parent_id {p} for node {i} (n={n})")
            children[p].append(i)
    if not roots:
        raise ValueError(
            "Rollout tree must have at least one root node (parent_id < 0)"
        )

    depths = [0] * n
    visited = [False] * n
    order: list[int] = []
    q: deque[int] = deque()
    for r in roots:
        visited[r] = True
        q.append(r)
    while q:
        u = q.popleft()
        order.append(u)
        for v in children[u]:
            if visited[v]:
                raise ValueError(f"Cycle or multi-parent detected at node {v}")
            visited[v] = True
            depths[v] = depths[u] + 1
            q.append(v)
    if len(order) != n:
        raise ValueError(
            f"Disconnected cycle detected: only {len(order)}/{n} nodes reachable from roots"
        )

    node_values = [0.0] * n
    leaf_count = 0
    max_depth = 0
    sum_leaf_depths = 0
    for u in reversed(order):
        r_val = float(node_rewards[u]) if np.isfinite(float(node_rewards[u])) else 0.0
        if depths[u] > max_depth:
            max_depth = depths[u]
        if not children[u] or bool(is_leaf[u]):
            node_values[u] = r_val
            leaf_count += 1
            sum_leaf_depths += depths[u]
        else:
            node_values[u] = r_val + g * (
                sum(node_values[c] for c in children[u]) / len(children[u])
            )

    node_advantages = [0.0] * n
    branch_point_count = 0
    for u in range(n):
        kids = children[u]
        m = len(kids)
        if m < 2:
            continue
        branch_point_count += 1
        total_v = sum(node_values[c] for c in kids)
        mean_v = total_v / m
        if leave_one_out:
            denom = float(m - 1)
            for c in kids:
                node_advantages[c] = node_values[c] - (
                    (total_v - node_values[c]) / denom
                )
        elif normalize_std:
            var = sum((node_values[c] - mean_v) ** 2 for c in kids) / m
            std = float(np.sqrt(var))
            if std > 1e-8:
                for c in kids:
                    node_advantages[c] = (node_values[c] - mean_v) / std
        else:
            for c in kids:
                node_advantages[c] = node_values[c] - mean_v

    unique_edges = max(0, n - len(roots))
    savings = (
        1.0 - (unique_edges / sum_leaf_depths)
        if sum_leaf_depths > 0 and sum_leaf_depths >= unique_edges
        else 0.0
    )
    return {
        "node_values": node_values,
        "node_advantages": node_advantages,
        "branch_point_count": branch_point_count,
        "leaf_count": leaf_count,
        "max_depth": max_depth,
        "prefix_sharing_savings": savings,
        "rust_accelerated": False,
    }


def select_entropy_fork_points(
    token_uncertainties: np.ndarray,
    mask: np.ndarray | None,
    turn_spans: list[list[tuple[int, int]]],
    *,
    max_forks_per_episode: int = 2,
    min_uncertainty: float = 0.5,
) -> dict[str, Any]:
    """Select highest-uncertainty decision turns per trajectory for TreeRPO branching.

    Uses Rust ``stateset_rl_core.select_entropy_fork_points`` when available and
    falls back to a bit-exact pure-Python implementation otherwise.
    """
    u = np.ascontiguousarray(token_uncertainties, dtype=np.float64)
    if u.ndim == 1:
        u = u.reshape(1, -1)
    if mask is None:
        m = np.ones_like(u, dtype=np.float64)
    else:
        m = np.ascontiguousarray(mask, dtype=np.float64)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        if m.shape != u.shape:
            raise ValueError("Shape mismatch between token_uncertainties and mask")

    bsz, seq_len = u.shape
    if _RUST_AVAILABLE and hasattr(_rust_core, "select_entropy_fork_points"):
        spans_in = (
            turn_spans
            if len(turn_spans) >= bsz
            else [*turn_spans, *([] for _ in range(bsz - len(turn_spans)))]
        )
        raw = cast(
            dict[str, Any],
            _rust_core.select_entropy_fork_points(
                u,
                m,
                spans_in,
                max(0, int(max_forks_per_episode)),
                float(min_uncertainty),
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if bsz == 0 or seq_len == 0:
        return {
            "fork_turn_indices": [],
            "turn_mean_uncertainty": [],
            "turn_max_uncertainty": [],
            "total_forks_selected": 0,
            "mean_prefix_reuse_fraction": 0.0,
            "rust_accelerated": False,
        }

    thresh = max(
        0.0,
        float(min_uncertainty) if np.isfinite(float(min_uncertainty)) else 0.0,
    )
    max_f = max(0, int(max_forks_per_episode))
    fork_indices: list[list[int]] = []
    turn_means: list[list[float]] = []
    turn_maxes: list[list[float]] = []
    total_forks = 0
    reuse_sum = 0.0
    reuse_cnt = 0

    for b in range(bsz):
        spans = turn_spans[b] if b < len(turn_spans) else []
        means: list[float] = []
        maxes: list[float] = []
        candidates: list[tuple[int, float, float]] = []
        total_active = 0
        for t_idx, (s, e) in enumerate(spans):
            lo = max(0, min(int(s), seq_len))
            hi = max(0, min(int(e), seq_len))
            sum_u = 0.0
            w_sum = 0.0
            max_u = 0.0
            act = 0
            if lo < hi:
                for pos in range(lo, hi):
                    w_raw = float(m[b, pos])
                    w = w_raw if np.isfinite(w_raw) else 0.0
                    if w <= 0.0:
                        continue
                    u_raw = float(u[b, pos])
                    uv = max(0.0, u_raw if np.isfinite(u_raw) else 0.0)
                    sum_u += uv * w
                    w_sum += w
                    if uv > max_u:
                        max_u = uv
                    act += 1
            mean_u = (sum_u / w_sum) if w_sum > 0.0 else 0.0
            means.append(mean_u)
            maxes.append(max_u)
            total_active += act
            if act > 0 and mean_u >= thresh:
                candidates.append((t_idx, mean_u, max_u))

        candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))
        selected = sorted(item[0] for item in candidates[:max_f])
        total_forks += len(selected)
        if selected and total_active > 0:
            fork_start = max(0, min(int(spans[selected[0]][0]), seq_len))
            prefix_active = sum(
                1
                for pos in range(fork_start)
                if np.isfinite(float(m[b, pos])) and float(m[b, pos]) > 0.0
            )
            reuse_sum += prefix_active / total_active
            reuse_cnt += 1
        fork_indices.append(selected)
        turn_means.append(means)
        turn_maxes.append(maxes)

    return {
        "fork_turn_indices": fork_indices,
        "turn_mean_uncertainty": turn_means,
        "turn_max_uncertainty": turn_maxes,
        "total_forks_selected": total_forks,
        "mean_prefix_reuse_fraction": (reuse_sum / reuse_cnt) if reuse_cnt > 0 else 0.0,
        "rust_accelerated": False,
    }


def compute_pass_at_k_batch(
    total_samples: list[int] | np.ndarray,
    correct_samples: list[int] | np.ndarray,
    ks: list[int] = [1, 2, 4, 8],  # noqa: B006
) -> dict[str, Any]:
    """Compute overflow-free unbiased ``pass@k``, without-replacement ``pass^k``, and τ-bench IID ``pass^k``."""
    tot_list = (
        [int(x) for x in total_samples.tolist()]
        if isinstance(total_samples, np.ndarray)
        else [int(x) for x in total_samples]
    )
    cor_list = (
        [int(x) for x in correct_samples.tolist()]
        if isinstance(correct_samples, np.ndarray)
        else [int(x) for x in correct_samples]
    )
    k_list = [max(0, int(k)) for k in ks]

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_pass_at_k_batch"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_pass_at_k_batch(tot_list, cor_list, k_list),
        )
        raw["rust_accelerated"] = True
        return raw

    num_tasks = min(len(tot_list), len(cor_list))
    num_ks = len(k_list)
    pass_at_k = [0.0] * num_ks
    pass_pow_k = [0.0] * num_ks
    pass_pow_k_iid = [0.0] * num_ks
    eligible = [0] * num_ks

    for ki, k in enumerate(k_list):
        if k == 0 or num_tasks == 0:
            continue
        sum_at = 0.0
        sum_pow = 0.0
        sum_iid = 0.0
        elig = 0
        for i in range(num_tasks):
            n = tot_list[i]
            if n < k:
                continue
            c = max(0, min(cor_list[i], n))
            if n - c < k:
                pat = 1.0
            else:
                fp = 1.0
                for j in range(k):
                    fp *= (n - c - j) / (n - j)
                pat = max(0.0, min(1.0, 1.0 - fp))
            if c < k:
                ppow = 0.0
            else:
                ap = 1.0
                for j in range(k):
                    ap *= (c - j) / (n - j)
                ppow = max(0.0, min(1.0, ap))
            sum_at += pat
            sum_pow += ppow
            sum_iid += (c / n) ** k
            elig += 1
        eligible[ki] = elig
        if elig > 0:
            pass_at_k[ki] = sum_at / elig
            pass_pow_k[ki] = sum_pow / elig
            pass_pow_k_iid[ki] = sum_iid / elig

    return {
        "ks": k_list,
        "pass_at_k": pass_at_k,
        "pass_pow_k": pass_pow_k,
        "pass_pow_k_iid": pass_pow_k_iid,
        "eligible_tasks": eligible,
        "num_tasks": num_tasks,
        "rust_accelerated": False,
    }


def compute_dapo_overlong_shaping(
    base_rewards: list[float] | np.ndarray,
    response_lengths: list[int] | np.ndarray,
    max_length: int,
    cache_length: int,
    max_penalty: float = 1.0,
) -> dict[str, Any]:
    """Apply DAPO Soft Overlong Punishment & length-budget shaping across a batch.

    Within ``[0, max_length - cache_length]`` the penalty is exact ``0.0``.
    Within ``(max_length - cache_length, max_length)`` the penalty ramps linearly
    down to ``-max_penalty``, saturating at ``-max_penalty`` at or beyond
    ``max_length``.
    """
    rew_arr = np.ascontiguousarray(np.asarray(base_rewards, dtype=np.float64)).ravel()
    len_arr = np.ascontiguousarray(
        np.maximum(np.asarray(response_lengths, dtype=np.int64), 0)
    ).ravel()
    ml = max(0, int(max_length))
    cl = max(0, int(cache_length))
    mp = max(0.0, float(max_penalty)) if math.isfinite(float(max_penalty)) else 0.0

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_dapo_overlong_shaping"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_dapo_overlong_shaping(rew_arr, len_arr, ml, cl, mp),
        )
        raw["rust_accelerated"] = True
        return raw

    n = min(int(rew_arr.shape[0]), int(len_arr.shape[0]))
    if n == 0:
        return {
            "shaped_rewards": np.zeros((0,), dtype=np.float64),
            "penalties": np.zeros((0,), dtype=np.float64),
            "soft_penalized_fraction": 0.0,
            "truncated_fraction": 0.0,
            "mean_penalty": 0.0,
            "mean_length": 0.0,
            "p95_length": 0.0,
            "num_samples": 0,
            "rust_accelerated": False,
        }

    safe_limit = max(0, ml - cl)
    rew_list = rew_arr[:n].tolist()
    len_list = len_arr[:n].tolist()
    shaped_rewards: list[float] = []
    penalties: list[float] = []
    pen_sum = 0.0
    len_sum = 0.0
    pen_cnt = 0
    trunc_cnt = 0
    for i in range(n):
        r = rew_list[i] if math.isfinite(rew_list[i]) else 0.0
        length = int(len_list[i])
        if ml == 0 or mp == 0.0 or length <= safe_limit:
            pen = 0.0
        elif length >= ml or cl == 0:
            pen = -mp
        else:
            pen = -((length - safe_limit) / float(cl)) * mp
        shaped_rewards.append(r + pen)
        penalties.append(pen)
        pen_sum += pen
        len_sum += float(length)
        if pen < 0.0:
            pen_cnt += 1
        if ml > 0 and length >= ml:
            trunc_cnt += 1

    sorted_lens = sorted(len_list)
    p95_idx = min(n - 1, int(math.floor((n - 1) * 0.95 + 0.5)))
    denom = float(n)
    return {
        "shaped_rewards": np.asarray(shaped_rewards, dtype=np.float64),
        "penalties": np.asarray(penalties, dtype=np.float64),
        "soft_penalized_fraction": pen_cnt / denom,
        "truncated_fraction": trunc_cnt / denom,
        "mean_penalty": pen_sum / denom,
        "mean_length": len_sum / denom,
        "p95_length": float(sorted_lens[p95_idx]),
        "num_samples": n,
        "rust_accelerated": False,
    }


def compute_entropy_health_stats(
    token_entropies: np.ndarray,
    logp_cur: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    entropy_floor: float = 0.08,
    entropy_ceiling: float = 2.5,
    max_clip_high_pos_frac: float = 0.25,
) -> dict[str, Any]:
    """Compute masked token-entropy health & asymmetric clip-saturation diagnostics."""
    h_arr = np.ascontiguousarray(np.asarray(token_entropies, dtype=np.float64))
    lc_arr = np.ascontiguousarray(np.asarray(logp_cur, dtype=np.float64))
    lo_arr = np.ascontiguousarray(np.asarray(logp_old, dtype=np.float64))
    adv_in = np.asarray(advantages, dtype=np.float64)
    if h_arr.ndim == 1:
        h_arr = h_arr[None, :]
        lc_arr = lc_arr.reshape(1, -1)
        lo_arr = lo_arr.reshape(1, -1)
    if adv_in.ndim == 1 and adv_in.shape[0] == h_arr.shape[0]:
        adv_arr = np.ascontiguousarray(
            np.broadcast_to(adv_in[:, None], h_arr.shape).copy()
        )
    elif adv_in.ndim == 1 and adv_in.shape[0] == h_arr.shape[1] and h_arr.shape[0] == 1:
        adv_arr = np.ascontiguousarray(adv_in[None, :])
    else:
        adv_arr = np.ascontiguousarray(adv_in)
    if mask is None:
        m_arr = np.ones_like(h_arr, dtype=np.float64)
    else:
        m_in = np.asarray(mask, dtype=np.float64)
        m_arr = np.ascontiguousarray(m_in[None, :] if m_in.ndim == 1 else m_in)

    if (
        lc_arr.shape != h_arr.shape
        or lo_arr.shape != h_arr.shape
        or adv_arr.shape != h_arr.shape
        or m_arr.shape != h_arr.shape
    ):
        raise ValueError(
            "Shape mismatch across token_entropies, logp_cur, logp_old, advantages, and mask"
        )

    c_lo = max(0.0, float(clip_low))
    c_hi = max(0.0, float(clip_high))
    h_floor = max(0.0, float(entropy_floor))
    h_ceil = max(h_floor, float(entropy_ceiling))
    max_ch = min(1.0, max(0.0, float(max_clip_high_pos_frac)))

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_entropy_health_stats"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_entropy_health_stats(
                h_arr,
                lc_arr,
                lo_arr,
                adv_arr,
                m_arr,
                c_lo,
                c_hi,
                h_floor,
                h_ceil,
                max_ch,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    h_clean = np.where(np.isfinite(h_arr), np.maximum(h_arr, 0.0), 0.0)
    lc_clean = np.where(np.isfinite(lc_arr), lc_arr, 0.0)
    lo_clean = np.where(np.isfinite(lo_arr), lo_arr, 0.0)
    adv_clean = np.where(np.isfinite(adv_arr), adv_arr, 0.0)
    m_clean = np.where(np.isfinite(m_arr), m_arr, 0.0)

    active = m_clean > 0.0
    n_active = int(np.sum(active))
    if n_active == 0:
        return {
            "mean_entropy": 0.0,
            "std_entropy": 0.0,
            "min_entropy": 0.0,
            "max_entropy": 0.0,
            "low_entropy_fraction": 0.0,
            "clip_high_pos_fraction": 0.0,
            "clip_low_neg_fraction": 0.0,
            "active_tokens": 0,
            "verdict": "HEALTHY",
            "recommended_entropy_coef_scale": 1.0,
            "rust_accelerated": False,
        }

    h_act = h_clean[active]
    ratios = np.exp(np.clip(lc_clean[active] - lo_clean[active], -20.0, 20.0))
    adv_act = adv_clean[active]

    mean_h = float(np.mean(h_act))
    var_h = max(0.0, float(np.mean(h_act * h_act)) - mean_h * mean_h)
    std_h = math.sqrt(var_h)
    min_h = float(np.min(h_act))
    max_h = float(np.max(h_act))
    low_frac = float(np.mean(h_act < h_floor))

    pos_mask = adv_act > 0.0
    neg_mask = adv_act < 0.0
    pos_cnt = int(np.sum(pos_mask))
    neg_cnt = int(np.sum(neg_mask))
    ch_pos_frac = (
        float(np.sum(ratios[pos_mask] > (1.0 + c_hi))) / pos_cnt if pos_cnt > 0 else 0.0
    )
    cl_neg_frac = (
        float(np.sum(ratios[neg_mask] < max(0.0, 1.0 - c_lo))) / neg_cnt
        if neg_cnt > 0
        else 0.0
    )

    if mean_h < h_floor or low_frac >= 0.5:
        verdict, scale = "ENTROPY_COLLAPSING", 1.5
    elif mean_h > h_ceil:
        verdict, scale = "ENTROPY_EXPLODING", 0.5
    elif ch_pos_frac > max_ch:
        verdict, scale = "CLIP_SATURATED", 1.25
    else:
        verdict, scale = "HEALTHY", 1.0

    return {
        "mean_entropy": mean_h,
        "std_entropy": std_h,
        "min_entropy": min_h,
        "max_entropy": max_h,
        "low_entropy_fraction": low_frac,
        "clip_high_pos_fraction": ch_pos_frac,
        "clip_low_neg_fraction": cl_neg_frac,
        "active_tokens": n_active,
        "verdict": verdict,
        "recommended_entropy_coef_scale": scale,
        "rust_accelerated": False,
    }


def compute_lagrangian_constrained_rewards(
    task_rewards: list[float] | np.ndarray,
    constraint_costs: list[list[float]] | np.ndarray,
    dual_lambdas: list[float] | np.ndarray,
    cost_limits: list[float] | np.ndarray,
    dual_lrs: list[float] | np.ndarray,
    max_lambdas: list[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute Primal-Dual Lagrangian constrained rewards & projected dual-ascent updates."""
    r_arr = np.ascontiguousarray(np.asarray(task_rewards, dtype=np.float64)).ravel()
    c_in = np.asarray(constraint_costs, dtype=np.float64)
    if c_in.ndim == 1:
        c_arr = np.ascontiguousarray(c_in.reshape(-1, 1))
    else:
        c_arr = np.ascontiguousarray(c_in)
    if c_arr.ndim != 2 or int(c_arr.shape[0]) != int(r_arr.shape[0]):
        raise ValueError(
            "Length mismatch between task_rewards and constraint_costs rows"
        )
    n, m = int(c_arr.shape[0]), int(c_arr.shape[1])
    l_arr = np.ascontiguousarray(np.asarray(dual_lambdas, dtype=np.float64)).ravel()
    lim_arr = np.ascontiguousarray(np.asarray(cost_limits, dtype=np.float64)).ravel()
    lr_arr = np.ascontiguousarray(np.asarray(dual_lrs, dtype=np.float64)).ravel()
    cap_arr = np.ascontiguousarray(np.asarray(max_lambdas, dtype=np.float64)).ravel()

    if _RUST_AVAILABLE and hasattr(
        _rust_core, "compute_lagrangian_constrained_rewards"
    ):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_lagrangian_constrained_rewards(
                r_arr, c_arr, l_arr, lim_arr, lr_arr, cap_arr
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    lambdas = [
        (
            max(0.0, float(l_arr[k]))
            if k < len(l_arr) and math.isfinite(float(l_arr[k]))
            else 0.0
        )
        for k in range(m)
    ]
    limits = [
        (
            max(0.0, float(lim_arr[k]))
            if k < len(lim_arr) and math.isfinite(float(lim_arr[k]))
            else 0.0
        )
        for k in range(m)
    ]
    lrs = [
        (
            max(0.0, float(lr_arr[k]))
            if k < len(lr_arr) and math.isfinite(float(lr_arr[k]))
            else 0.0
        )
        for k in range(m)
    ]
    caps = [
        (
            max(0.0, float(cap_arr[k]))
            if k < len(cap_arr) and math.isfinite(float(cap_arr[k]))
            else 10.0
        )
        for k in range(m)
    ]

    if n == 0:
        return {
            "penalized_rewards": np.zeros((0,), dtype=np.float64),
            "total_cost_penalties": np.zeros((0,), dtype=np.float64),
            "mean_costs": [0.0] * m,
            "violation_rates": [0.0] * m,
            "updated_lambdas": lambdas,
            "feasible_fraction": 1.0,
            "all_constraints_satisfied": True,
            "num_samples": 0,
            "num_constraints": m,
            "rust_accelerated": False,
        }

    r_clean = np.where(np.isfinite(r_arr), r_arr, 0.0)
    c_clean = np.where(np.isfinite(c_arr), np.maximum(c_arr, 0.0), 0.0)
    penalties: list[float] = []
    penalized: list[float] = []
    feasible_cnt = 0
    for i in range(n):
        pen = 0.0
        ok = True
        for k in range(m):
            cv = float(c_clean[i, k])
            pen += lambdas[k] * cv
            if cv > limits[k] + 1e-12:
                ok = False
        penalties.append(pen)
        penalized.append(float(r_clean[i]) - pen)
        if ok:
            feasible_cnt += 1

    mean_costs: list[float] = []
    violation_rates: list[float] = []
    updated_lambdas: list[float] = []
    all_ok = True
    denom = float(n)
    for k in range(m):
        col = c_clean[:, k]
        mc = float(np.sum(col)) / denom
        viol = int(np.sum(col > limits[k] + 1e-12))
        mean_costs.append(mc)
        violation_rates.append(viol / denom)
        if mc > limits[k] + 1e-12:
            all_ok = False
        upd = lambdas[k] + lrs[k] * (mc - limits[k])
        updated_lambdas.append(max(0.0, min(caps[k], upd)))

    return {
        "penalized_rewards": np.asarray(penalized, dtype=np.float64),
        "total_cost_penalties": np.asarray(penalties, dtype=np.float64),
        "mean_costs": mean_costs,
        "violation_rates": violation_rates,
        "updated_lambdas": updated_lambdas,
        "feasible_fraction": feasible_cnt / denom,
        "all_constraints_satisfied": all_ok,
        "num_samples": n,
        "num_constraints": m,
        "rust_accelerated": False,
    }


def compute_pareto_frontier_ranks(
    objectives: list[list[float]] | np.ndarray,
    weights: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact multi-objective non-dominated Pareto frontier, domination counts & crowding."""
    obj_arr = np.ascontiguousarray(np.asarray(objectives, dtype=np.float64))
    if obj_arr.ndim != 2:
        raise ValueError(
            "objectives must be a 2D [num_candidates, num_objectives] array"
        )
    n, d = int(obj_arr.shape[0]), int(obj_arr.shape[1])
    w_arr = (
        np.ascontiguousarray(np.asarray(weights, dtype=np.float64)).ravel()
        if weights is not None
        else None
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_pareto_frontier_ranks"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_pareto_frontier_ranks(obj_arr, w_arr),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0 or d == 0:
        return {
            "pareto_front_indices": [],
            "dominated_counts": [0] * n,
            "crowding_distances": [0.0] * n,
            "weighted_scores": [0.0] * n,
            "pareto_fraction": 0.0,
            "best_pareto_index": 0,
            "num_candidates": n,
            "num_objectives": d,
            "rust_accelerated": False,
        }

    clean = np.where(np.isfinite(obj_arr), obj_arr, 0.0)
    if w_arr is not None and len(w_arr) >= d:
        norm_w = [
            max(0.0, float(w_arr[k])) if math.isfinite(float(w_arr[k])) else 0.0
            for k in range(d)
        ]
    else:
        norm_w = [1.0] * d
    w_sum = sum(norm_w)
    if w_sum > 1e-12:
        norm_w = [w / w_sum for w in norm_w]
    else:
        norm_w = [1.0 / float(d)] * d

    rows = clean.tolist()
    dominated_counts: list[int] = [0] * n
    weighted_scores: list[float] = [0.0] * n
    front: list[int] = []
    for i in range(n):
        ri = rows[i]
        weighted_scores[i] = sum(norm_w[k] * ri[k] for k in range(d))
        dom = 0
        for j in range(n):
            if j == i:
                continue
            rj = rows[j]
            all_ge = True
            any_gt = False
            for k in range(d):
                if rj[k] < ri[k]:
                    all_ge = False
                    break
                if rj[k] > ri[k]:
                    any_gt = True
            if all_ge and any_gt:
                dom += 1
        dominated_counts[i] = dom
        if dom == 0:
            front.append(i)

    crowding: list[float] = [0.0] * n
    if front:
        if len(front) <= 2:
            for idx in front:
                crowding[idx] = 1.0
        else:
            d_f = float(d)
            for k in range(d):
                order = sorted(front, key=lambda idx: (rows[idx][k], idx))
                span = rows[order[-1]][k] - rows[order[0]][k]
                crowding[order[0]] += 1.0 / d_f
                crowding[order[-1]] += 1.0 / d_f
                if span > 1e-12:
                    for pos in range(1, len(order) - 1):
                        crowding[order[pos]] += (
                            (rows[order[pos + 1]][k] - rows[order[pos - 1]][k]) / span
                        ) / d_f

    best_idx = front[0] if front else 0
    for idx in front[1:]:
        if weighted_scores[idx] > weighted_scores[best_idx] or (
            weighted_scores[idx] == weighted_scores[best_idx]
            and crowding[idx] > crowding[best_idx]
        ):
            best_idx = idx

    return {
        "pareto_front_indices": front,
        "dominated_counts": dominated_counts,
        "crowding_distances": crowding,
        "weighted_scores": weighted_scores,
        "pareto_fraction": len(front) / float(n),
        "best_pareto_index": best_idx,
        "num_candidates": n,
        "num_objectives": d,
        "rust_accelerated": False,
    }


def compute_cvar_risk_advantages(
    rewards: list[float] | np.ndarray,
    group_sizes: list[int] | np.ndarray | None = None,
    *,
    alpha: float = 0.25,
    risk_weight: float = 0.5,
    normalize_std: bool = False,
) -> dict[str, Any]:
    """Compute grouped CVaR tail-risk-sensitive zero-sum advantages and CVaR diagnostics.

    When ``risk_weight == 0.0`` this reduces identically to Dr. GRPO group-mean centering.
    """
    r_arr = np.ascontiguousarray(np.asarray(rewards, dtype=np.float64)).ravel()
    gs_arr = (
        np.ascontiguousarray(np.asarray(group_sizes, dtype=np.int64)).ravel()
        if group_sizes is not None
        else None
    )
    a = min(1.0, max(1e-6, float(alpha) if math.isfinite(float(alpha)) else 0.25))
    beta = min(
        1.0, max(0.0, float(risk_weight) if math.isfinite(float(risk_weight)) else 0.5)
    )
    norm_std = bool(normalize_std)

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_cvar_risk_advantages"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_cvar_risk_advantages(r_arr, gs_arr, a, beta, norm_std),
        )
        raw["rust_accelerated"] = True
        return raw

    n = int(r_arr.shape[0])
    if n == 0:
        return {
            "advantages": np.zeros((0,), dtype=np.float64),
            "group_means": [],
            "group_cvars": [],
            "group_blended_scores": [],
            "mean_reward": 0.0,
            "mean_cvar": 0.0,
            "tail_shortfall": 0.0,
            "num_groups": 0,
            "num_samples": 0,
            "rust_accelerated": False,
        }

    ranges: list[tuple[int, int]] = []
    if gs_arr is None or int(gs_arr.shape[0]) == 0:
        ranges.append((0, n))
    else:
        cursor = 0
        for sz_raw in gs_arr.tolist():
            if cursor >= n:
                break
            sz = max(0, int(sz_raw))
            if sz == 0:
                continue
            end = min(n, cursor + sz)
            ranges.append((cursor, end))
            cursor = end
        if cursor < n:
            ranges.append((cursor, n))

    r_list = r_arr.tolist()
    advantages: list[float] = []
    group_means: list[float] = []
    group_cvars: list[float] = []
    group_blended: list[float] = []
    total_r_sum = 0.0
    cvar_sum = 0.0

    for start, end in ranges:
        g = end - start
        g_f = float(g)
        vals = [
            float(r_list[start + i]) if math.isfinite(float(r_list[start + i])) else 0.0
            for i in range(g)
        ]
        mu = sum(vals) / g_f
        order = sorted(((vals[i], i) for i in range(g)), key=lambda x: (x[0], x[1]))

        k = min(g_f, max(1e-9, a * g_f))
        full_cnt = min(g, int(math.floor(k)))
        frac = max(0.0, k - float(full_cnt))

        if full_cnt == 0:
            cvar = order[0][0]
        else:
            tail_sum = sum(order[pos][0] for pos in range(full_cnt))
            if full_cnt < g and frac > 0.0:
                tail_sum += frac * order[full_cnt][0]
            cvar = tail_sum / k

        blended = (1.0 - beta) * mu + beta * cvar
        group_means.append(mu)
        group_cvars.append(cvar)
        group_blended.append(blended)
        total_r_sum += mu * g_f
        cvar_sum += cvar

        if g <= 1:
            advantages.extend([0.0] * g)
            continue

        s_w = [0.0] * g
        if full_cnt == 0:
            s_w[0] = k
        else:
            for pos in range(full_cnt):
                s_w[pos] = 1.0
            if full_cnt < g and frac > 0.0:
                s_w[full_cnt] = frac

        lo = 0
        while lo < g:
            hi = lo + 1
            while hi < g and abs(order[hi][0] - order[lo][0]) <= 1e-12:
                hi += 1
            if hi - lo > 1:
                avg_w = sum(s_w[lo:hi]) / float(hi - lo)
                for pos in range(lo, hi):
                    s_w[pos] = avg_w
            lo = hi

        w_tail = [0.0] * g
        for pos, (_, orig_idx) in enumerate(order):
            w_tail[orig_idx] = s_w[pos]

        raw_adv = [
            ((1.0 - beta) + beta * (w_tail[i] / a)) * (vals[i] - mu) for i in range(g)
        ]
        raw_mean = sum(raw_adv) / g_f
        adv_g = [v - raw_mean for v in raw_adv]
        if norm_std:
            std = math.sqrt(sum(v * v for v in adv_g) / g_f)
            if std > 1e-8:
                denom = std + 1e-8
                adv_g = [v / denom for v in adv_g]
            else:
                adv_g = [0.0] * g
        advantages.extend(adv_g)

    mean_reward = total_r_sum / float(n)
    mean_cvar = cvar_sum / float(len(ranges)) if ranges else 0.0
    return {
        "advantages": np.asarray(advantages, dtype=np.float64),
        "group_means": group_means,
        "group_cvars": group_cvars,
        "group_blended_scores": group_blended,
        "mean_reward": mean_reward,
        "mean_cvar": mean_cvar,
        "tail_shortfall": mean_reward - mean_cvar,
        "num_groups": len(ranges),
        "num_samples": n,
        "rust_accelerated": False,
    }


def compute_test_time_scaling_metrics(
    candidate_scores: list[list[float]] | np.ndarray,
    verifier_labels: list[list[float]] | np.ndarray,
    ns: list[int] | np.ndarray = [1, 2, 4, 8],  # noqa: B006
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute exact without-replacement Best-of-N curves, oracle bounds, ECE, Brier & AURC."""
    s_in = np.asarray(candidate_scores, dtype=np.float64)
    y_in = np.asarray(verifier_labels, dtype=np.float64)
    if s_in.ndim == 1:
        s_in = s_in[None, :]
    if y_in.ndim == 1:
        y_in = y_in[None, :]
    s_arr = np.ascontiguousarray(s_in)
    y_arr = np.ascontiguousarray(y_in)
    if s_arr.shape != y_arr.shape:
        raise ValueError("Shape mismatch between candidate_scores and verifier_labels")

    n_arr = np.ascontiguousarray(np.maximum(np.asarray(ns, dtype=np.int64).ravel(), 0))
    bins = max(1, int(num_bins))

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_test_time_scaling_metrics"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_test_time_scaling_metrics(s_arr, y_arr, n_arr, bins),
        )
        raw["rust_accelerated"] = True
        return raw

    num_tasks, k = int(s_arr.shape[0]), int(s_arr.shape[1])
    n_list = [int(v) for v in n_arr.tolist()]
    num_ns = len(n_list)
    if num_tasks == 0 or k == 0:
        return {
            "ns": n_list,
            "best_of_n_scores": [0.0] * num_ns,
            "oracle_scores": [0.0] * num_ns,
            "reranker_lifts": [0.0] * num_ns,
            "eligible_counts": [0] * num_ns,
            "mean_pass_at_1": 0.0,
            "ece": 0.0,
            "brier_score": 0.0,
            "aurc": 0.0,
            "num_tasks": num_tasks,
            "num_candidates": k,
            "rust_accelerated": False,
        }

    log_fact = [0.0] * (k + 1)
    for j in range(1, k + 1):
        log_fact[j] = log_fact[j - 1] + math.log(float(j))

    weight_tables: list[list[float] | None] = []
    for n_val in n_list:
        if n_val == 0 or n_val > k:
            weight_tables.append(None)
        else:
            log_denom = log_fact[k] - log_fact[n_val] - log_fact[k - n_val]
            w = [0.0] * k
            for j in range(n_val - 1, k):
                log_num = log_fact[j] - log_fact[n_val - 1] - log_fact[j - (n_val - 1)]
                w[j] = math.exp(log_num - log_denom)
            weight_tables.append(w)

    s_rows = s_arr.tolist()
    y_rows = y_arr.tolist()
    bon_sums = [0.0] * num_ns
    oracle_sums = [0.0] * num_ns
    pass1_sum = 0.0
    bin_counts = [0] * bins
    bin_p_sum = [0.0] * bins
    bin_y_sum = [0.0] * bins
    brier_sum = 0.0
    cal_pairs: list[tuple[float, float, int]] = []
    flat_idx = 0

    for t in range(num_tasks):
        pairs: list[tuple[float, float, int]] = []
        y_only: list[float] = []
        y_sum = 0.0
        for c in range(k):
            sv_raw = float(s_rows[t][c])
            yv_raw = float(y_rows[t][c])
            sv = sv_raw if math.isfinite(sv_raw) else 0.0
            yv = min(1.0, max(0.0, yv_raw if math.isfinite(yv_raw) else 0.0))
            pairs.append((sv, yv, c))
            y_only.append(yv)
            y_sum += yv

            p = min(1.0, max(0.0, sv))
            diff = p - yv
            brier_sum += diff * diff
            b_idx = min(bins - 1, int(math.floor(p * float(bins))))
            bin_counts[b_idx] += 1
            bin_p_sum[b_idx] += p
            bin_y_sum[b_idx] += yv
            cal_pairs.append((p, yv, flat_idx))
            flat_idx += 1

        pairs.sort(key=lambda item: (item[0], item[2]))
        y_by_score = [item[1] for item in pairs]
        lo = 0
        while lo < k:
            hi = lo + 1
            while hi < k and abs(pairs[hi][0] - pairs[lo][0]) <= 1e-12:
                hi += 1
            if hi - lo > 1:
                avg_y = sum(y_by_score[lo:hi]) / float(hi - lo)
                for pos in range(lo, hi):
                    y_by_score[pos] = avg_y
            lo = hi

        y_only.sort()
        pass1_sum += y_sum / float(k)
        for idx, w_opt in enumerate(weight_tables):
            if w_opt is not None:
                start_j = n_list[idx] - 1
                bon_sums[idx] += sum(
                    w_opt[j] * y_by_score[j] for j in range(start_j, k)
                )
                oracle_sums[idx] += sum(w_opt[j] * y_only[j] for j in range(start_j, k))

    t_f = float(num_tasks)
    mean_pass_at_1 = pass1_sum / t_f
    best_of_n_scores = [0.0] * num_ns
    oracle_scores = [0.0] * num_ns
    reranker_lifts = [0.0] * num_ns
    eligible_counts = [0] * num_ns
    for idx, w_opt in enumerate(weight_tables):
        if w_opt is not None:
            b = bon_sums[idx] / t_f
            o = oracle_sums[idx] / t_f
            best_of_n_scores[idx] = b
            oracle_scores[idx] = o
            reranker_lifts[idx] = b - mean_pass_at_1
            eligible_counts[idx] = num_tasks

    total_m = num_tasks * k
    m_f = float(total_m)
    brier_score = brier_sum / m_f
    ece = 0.0
    for b in range(bins):
        cnt = bin_counts[b]
        if cnt > 0:
            cf = float(cnt)
            ece += (cf / m_f) * abs((bin_p_sum[b] / cf) - (bin_y_sum[b] / cf))

    cal_pairs.sort(key=lambda item: (-item[0], item[2]))
    y_desc = [item[1] for item in cal_pairs]
    lo = 0
    while lo < total_m:
        hi = lo + 1
        while hi < total_m and abs(cal_pairs[hi][0] - cal_pairs[lo][0]) <= 1e-12:
            hi += 1
        if hi - lo > 1:
            avg_y = sum(y_desc[lo:hi]) / float(hi - lo)
            for pos in range(lo, hi):
                y_desc[pos] = avg_y
        lo = hi

    cum_err = 0.0
    risk_sum = 0.0
    for idx, y_val in enumerate(y_desc):
        cum_err += 1.0 - y_val
        risk_sum += cum_err / float(idx + 1)
    aurc = risk_sum / m_f

    return {
        "ns": n_list,
        "best_of_n_scores": best_of_n_scores,
        "oracle_scores": oracle_scores,
        "reranker_lifts": reranker_lifts,
        "eligible_counts": eligible_counts,
        "mean_pass_at_1": mean_pass_at_1,
        "ece": ece,
        "brier_score": brier_score,
        "aurc": aurc,
        "num_tasks": num_tasks,
        "num_candidates": k,
        "rust_accelerated": False,
    }


def compute_bradley_terry_ratings(
    win_matrix: list[list[float]] | np.ndarray,
    tie_matrix: list[list[float]] | np.ndarray | None = None,
    *,
    max_iters: int = 200,
    tol: float = 1e-9,
    init_elo: float = 1500.0,
    prior: float = 1e-3,
) -> dict[str, Any]:
    """Compute Bradley-Terry MM MLE Elo ratings & analytical Fisher 95% CIs."""
    w_arr = np.ascontiguousarray(np.asarray(win_matrix, dtype=np.float64))
    if w_arr.ndim != 2 or w_arr.shape[0] != w_arr.shape[1]:
        raise ValueError("win_matrix must be square [M, M]")
    m = int(w_arr.shape[0])
    t_arr: np.ndarray | None = None
    if tie_matrix is not None:
        t_arr = np.ascontiguousarray(np.asarray(tie_matrix, dtype=np.float64))
        if t_arr.shape != (m, m):
            raise ValueError("tie_matrix shape must match win_matrix [M, M]")

    iters = max(1, min(2000, int(max_iters)))
    tol_v = max(1e-15, float(tol) if math.isfinite(float(tol)) else 1e-9)
    base_elo = float(init_elo) if math.isfinite(float(init_elo)) else 1500.0
    pr = max(0.0, float(prior) if math.isfinite(float(prior)) else 1e-3)

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_bradley_terry_ratings"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_bradley_terry_ratings(
                w_arr, t_arr, iters, tol_v, base_elo, pr
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if m == 0:
        return {
            "strengths": [],
            "elo_ratings": [],
            "elo_se": [],
            "elo_ci_low": [],
            "elo_ci_high": [],
            "win_rates": [],
            "total_matches": [],
            "predicted_win_matrix": np.zeros((0, 0), dtype=np.float64),
            "ranking_indices": [],
            "champion_index": 0,
            "iterations": 0,
            "converged": True,
            "num_models": 0,
            "rust_accelerated": False,
        }
    if m == 1:
        return {
            "strengths": [1.0],
            "elo_ratings": [base_elo],
            "elo_se": [0.0],
            "elo_ci_low": [base_elo],
            "elo_ci_high": [base_elo],
            "win_rates": [0.5],
            "total_matches": [0.0],
            "predicted_win_matrix": np.full((1, 1), 0.5, dtype=np.float64),
            "ranking_indices": [0],
            "champion_index": 0,
            "iterations": 0,
            "converged": True,
            "num_models": 1,
            "rust_accelerated": False,
        }

    w_rows = w_arr.tolist()
    t_rows = t_arr.tolist() if t_arr is not None else None
    n_mat = [[0.0] * m for _ in range(m)]
    w_sum = [0.0] * m
    raw_w_sum = [0.0] * m
    raw_n_sum = [0.0] * m

    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            wij = max(
                0.0, float(w_rows[i][j]) if math.isfinite(float(w_rows[i][j])) else 0.0
            )
            wji = max(
                0.0, float(w_rows[j][i]) if math.isfinite(float(w_rows[j][i])) else 0.0
            )
            if t_rows is not None:
                tij = max(
                    0.0,
                    float(t_rows[i][j]) if math.isfinite(float(t_rows[i][j])) else 0.0,
                )
                tji = max(
                    0.0,
                    float(t_rows[j][i]) if math.isfinite(float(t_rows[j][i])) else 0.0,
                )
                t_sym = 0.5 * (tij + tji)
            else:
                t_sym = 0.0
            raw_w = wij + 0.5 * t_sym
            raw_n = wij + wji + t_sym
            raw_w_sum[i] += raw_w
            raw_n_sum[i] += raw_n
            ew = raw_w + pr
            en = raw_n + 2.0 * pr
            n_mat[i][j] = en
            w_sum[i] += ew

    p = [1.0] * m
    converged = False
    used_iters = 0
    for it in range(iters):
        p_next = [1.0] * m
        for i in range(m):
            pi = p[i]
            denom = 0.0
            for j in range(m):
                if j == i:
                    continue
                nij = n_mat[i][j]
                if nij > 0.0:
                    denom += nij / (pi + p[j])
            p_next[i] = max(1e-12, w_sum[i] / denom) if denom > 1e-18 else 1.0
        gm = math.exp(sum(math.log(v) for v in p_next) / float(m))
        max_diff = 0.0
        for i in range(m):
            p_next[i] /= gm
            d = abs(p_next[i] - p[i])
            if d > max_diff:
                max_diff = d
        p = p_next
        used_iters = it + 1
        if max_diff < tol_v:
            converged = True
            break

    elo_scale = 400.0 / math.log(10.0)
    z_95 = 1.959963984540054
    elo_ratings: list[float] = []
    elo_se: list[float] = []
    elo_ci_low: list[float] = []
    elo_ci_high: list[float] = []
    win_rates: list[float] = []
    for i in range(m):
        elo = base_elo + elo_scale * math.log(p[i])
        fisher_ii = 0.0
        for j in range(m):
            if j == i:
                continue
            nij = n_mat[i][j]
            if nij > 0.0:
                s = p[i] + p[j]
                fisher_ii += nij * (p[i] * p[j]) / (s * s)
        se = elo_scale / math.sqrt(max(fisher_ii, 1e-12))
        elo_ratings.append(elo)
        elo_se.append(se)
        elo_ci_low.append(elo - z_95 * se)
        elo_ci_high.append(elo + z_95 * se)
        win_rates.append(raw_w_sum[i] / raw_n_sum[i] if raw_n_sum[i] > 0.0 else 0.5)

    pred: np.ndarray[Any, np.dtype[np.float64]] = np.full((m, m), 0.5, dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if i != j:
                pred[i, j] = p[i] / (p[i] + p[j])

    ranking_indices = sorted(range(m), key=lambda idx: (-elo_ratings[idx], idx))
    return {
        "strengths": p,
        "elo_ratings": elo_ratings,
        "elo_se": elo_se,
        "elo_ci_low": elo_ci_low,
        "elo_ci_high": elo_ci_high,
        "win_rates": win_rates,
        "total_matches": raw_n_sum,
        "predicted_win_matrix": pred,
        "ranking_indices": ranking_indices,
        "champion_index": ranking_indices[0],
        "iterations": used_iters,
        "converged": converged,
        "num_models": m,
        "rust_accelerated": False,
    }


def compute_paired_bootstrap_promotion(
    candidate_scores: list[float] | np.ndarray,
    baseline_scores: list[float] | np.ndarray,
    *,
    num_resamples: int = 2000,
    alpha: float = 0.05,
    min_lift: float = 0.0,
    max_regression_rate: float = 0.10,
    severe_regression_threshold: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact deterministic SplitMix64 paired bootstrap promotion gate diagnostics."""
    c_arr = np.ascontiguousarray(np.asarray(candidate_scores, dtype=np.float64)).ravel()
    b_arr = np.ascontiguousarray(np.asarray(baseline_scores, dtype=np.float64)).ravel()
    b_cnt = max(1, min(100_000, int(num_resamples)))
    a = min(0.5, max(1e-4, float(alpha) if math.isfinite(float(alpha)) else 0.05))
    ml = float(min_lift) if math.isfinite(float(min_lift)) else 0.0
    max_reg = min(
        1.0,
        max(
            0.0,
            (
                float(max_regression_rate)
                if math.isfinite(float(max_regression_rate))
                else 0.10
            ),
        ),
    )
    sev_t = max(
        0.0,
        (
            float(severe_regression_threshold)
            if math.isfinite(float(severe_regression_threshold))
            else 0.15
        ),
    )
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_paired_bootstrap_promotion"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_paired_bootstrap_promotion(
                c_arr, b_arr, b_cnt, a, ml, max_reg, sev_t, seed_u64
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    n = min(int(c_arr.shape[0]), int(b_arr.shape[0]))
    if n == 0:
        return {
            "mean_lift": 0.0,
            "std_lift": 0.0,
            "cohens_d": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value_greater": 1.0,
            "win_rate": 0.0,
            "tie_rate": 1.0,
            "loss_rate": 0.0,
            "severe_regression_rate": 0.0,
            "verdict": "HOLD",
            "num_samples": 0,
            "num_resamples": b_cnt,
            "rust_accelerated": False,
        }

    c_list = c_arr[:n].tolist()
    b_list = b_arr[:n].tolist()
    diffs: list[float] = []
    sum_d = 0.0
    wins = 0
    losses = 0
    sev_regs = 0
    for i in range(n):
        cv = float(c_list[i]) if math.isfinite(float(c_list[i])) else 0.0
        bv = float(b_list[i]) if math.isfinite(float(b_list[i])) else 0.0
        d = cv - bv
        diffs.append(d)
        sum_d += d
        if d > 1e-12:
            wins += 1
        elif d < -1e-12:
            losses += 1
        if d < -(sev_t + 1e-12):
            sev_regs += 1

    n_f = float(n)
    mean_lift = sum_d / n_f
    std_lift = math.sqrt(sum((d - mean_lift) ** 2 for d in diffs) / n_f)
    cohens_d = (mean_lift / std_lift) if std_lift > 1e-12 else 0.0
    win_rate = wins / n_f
    loss_rate = losses / n_f
    tie_rate = (n - wins - losses) / n_f
    severe_regression_rate = sev_regs / n_f

    mask64 = 0xFFFFFFFFFFFFFFFF
    gamma = 0x9E3779B97F4A7C15
    mul1 = 0xBF58476D1CE4E5B9
    mul2 = 0x94D049BB133111EB
    boot_means: list[float] = []
    le_cnt = 0
    for r in range(b_cnt):
        s = (seed_u64 ^ (((r + 1) * gamma) & mask64)) & mask64
        acc = 0.0
        for _ in range(n):
            s = (s + gamma) & mask64
            z = s
            z = ((z ^ (z >> 30)) * mul1) & mask64
            z = ((z ^ (z >> 27)) * mul2) & mask64
            z = (z ^ (z >> 31)) & mask64
            acc += diffs[z % n]
        bm = acc / n_f
        boot_means.append(bm)
        if bm <= ml + 1e-15:
            le_cnt += 1

    p_value_greater = (le_cnt + 1) / float(b_cnt + 1)
    boot_means.sort()
    lo_idx = min(b_cnt - 1, int(math.floor((a * 0.5) * float(b_cnt - 1))))
    hi_idx = min(b_cnt - 1, int(math.ceil((1.0 - a * 0.5) * float(b_cnt - 1))))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]

    if severe_regression_rate > max_reg + 1e-12 or ci_high < 0.0:
        verdict = "ROLLBACK"
    elif ci_low > ml and mean_lift > ml:
        verdict = "PROMOTE"
    else:
        verdict = "HOLD"

    return {
        "mean_lift": mean_lift,
        "std_lift": std_lift,
        "cohens_d": cohens_d,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_greater": p_value_greater,
        "win_rate": win_rate,
        "tie_rate": tie_rate,
        "loss_rate": loss_rate,
        "severe_regression_rate": severe_regression_rate,
        "verdict": verdict,
        "num_samples": n,
        "num_resamples": b_cnt,
        "rust_accelerated": False,
    }


def _stable_softplus_py(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _stable_sigmoid_py(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def compute_preference_losses(
    chosen_logps: list[float] | np.ndarray,
    rejected_logps: list[float] | np.ndarray,
    *,
    ref_chosen_logps: list[float] | np.ndarray | None = None,
    ref_rejected_logps: list[float] | np.ndarray | None = None,
    chosen_lengths: list[float] | list[int] | np.ndarray | None = None,
    rejected_lengths: list[float] | list[int] | np.ndarray | None = None,
    method: str = "dpo",
    beta: float = 0.1,
    gamma: float = 0.5,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    """Compute exact batched preference optimization losses & analytical gradients.

    Supports ``dpo`` (with optional cDPO ``label_smoothing``), reference-free
    length-normalized ``simpo``, ``orpo`` (SFT + log-odds ratio), and ``ipo``.
    """
    c_arr = np.ascontiguousarray(np.asarray(chosen_logps, dtype=np.float64)).ravel()
    r_arr = np.ascontiguousarray(np.asarray(rejected_logps, dtype=np.float64)).ravel()
    rc_arr = (
        np.ascontiguousarray(np.asarray(ref_chosen_logps, dtype=np.float64)).ravel()
        if ref_chosen_logps is not None
        else None
    )
    rr_arr = (
        np.ascontiguousarray(np.asarray(ref_rejected_logps, dtype=np.float64)).ravel()
        if ref_rejected_logps is not None
        else None
    )
    lc_arr = (
        np.ascontiguousarray(np.asarray(chosen_lengths, dtype=np.float64)).ravel()
        if chosen_lengths is not None
        else None
    )
    lr_arr = (
        np.ascontiguousarray(np.asarray(rejected_lengths, dtype=np.float64)).ravel()
        if rejected_lengths is not None
        else None
    )

    mode_in = str(method or "dpo").strip().lower()
    mode = mode_in if mode_in in {"dpo", "simpo", "orpo", "ipo"} else "dpo"
    b = max(1e-6, float(beta)) if math.isfinite(float(beta)) else 0.1
    g_margin = max(0.0, float(gamma)) if math.isfinite(float(gamma)) else 0.5
    eps = (
        min(max(float(label_smoothing), 0.0), 0.499999)
        if math.isfinite(float(label_smoothing))
        else 0.0
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_preference_losses"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_preference_losses(
                c_arr,
                r_arr,
                rc_arr,
                rr_arr,
                lc_arr,
                lr_arr,
                mode,
                b,
                g_margin,
                eps,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    n = min(int(c_arr.shape[0]), int(r_arr.shape[0]))
    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "losses": empty,
            "chosen_rewards": empty.copy(),
            "rejected_rewards": empty.copy(),
            "margins": empty.copy(),
            "grad_chosen": empty.copy(),
            "grad_rejected": empty.copy(),
            "mean_loss": 0.0,
            "mean_margin": 0.0,
            "accuracy": 0.0,
            "mean_chosen_reward": 0.0,
            "mean_rejected_reward": 0.0,
            "method": mode,
            "num_pairs": 0,
            "rust_accelerated": False,
        }

    c_list = c_arr[:n].tolist()
    r_list = r_arr[:n].tolist()
    rc_list = (
        rc_arr[:n].tolist() if (rc_arr is not None and rc_arr.shape[0] >= n) else None
    )
    rr_list = (
        rr_arr[:n].tolist() if (rr_arr is not None and rr_arr.shape[0] >= n) else None
    )
    lc_list = (
        lc_arr[:n].tolist() if (lc_arr is not None and lc_arr.shape[0] >= n) else None
    )
    lr_list = (
        lr_arr[:n].tolist() if (lr_arr is not None and lr_arr.shape[0] >= n) else None
    )

    losses: list[float] = []
    chosen_rewards: list[float] = []
    rejected_rewards: list[float] = []
    margins: list[float] = []
    grad_chosen: list[float] = []
    grad_rejected: list[float] = []

    sum_loss = 0.0
    sum_margin = 0.0
    sum_acc = 0.0
    sum_rw = 0.0
    sum_rl = 0.0

    for i in range(n):
        c_lp = float(c_list[i]) if math.isfinite(float(c_list[i])) else 0.0
        r_lp = float(r_list[i]) if math.isfinite(float(r_list[i])) else 0.0
        ref_c = (
            float(rc_list[i])
            if (rc_list is not None and math.isfinite(float(rc_list[i])))
            else 0.0
        )
        ref_r = (
            float(rr_list[i])
            if (rr_list is not None and math.isfinite(float(rr_list[i])))
            else 0.0
        )
        len_c = (
            max(1.0, float(lc_list[i]))
            if (lc_list is not None and math.isfinite(float(lc_list[i])))
            else 1.0
        )
        len_r = (
            max(1.0, float(lr_list[i]))
            if (lr_list is not None and math.isfinite(float(lr_list[i])))
            else 1.0
        )

        if mode == "simpo":
            rw = b * (c_lp / len_c)
            rl = b * (r_lp / len_r)
            h = (rw - rl) - g_margin
            loss = (1.0 - eps) * _stable_softplus_py(-h) + eps * _stable_softplus_py(h)
            g_h = eps - _stable_sigmoid_py(-h)
            gc = (b / len_c) * g_h
            gr = -(b / len_r) * g_h
            acc = 1.0 if rw > rl else 0.0
        elif mode == "orpo":
            avg_c = min(c_lp / len_c, -1e-7)
            avg_r = min(r_lp / len_r, -1e-7)
            one_minus_ec = max(1.0 - math.exp(avg_c), 1e-12)
            one_minus_er = max(1.0 - math.exp(avg_r), 1e-12)
            rw = avg_c - math.log(one_minus_ec)
            rl = avg_r - math.log(one_minus_er)
            h = rw - rl
            loss = (-avg_c) + b * _stable_softplus_py(-h)
            sig_neg_h = _stable_sigmoid_py(-h)
            gc = (-1.0 - b * sig_neg_h / one_minus_ec) / len_c
            gr = (b * sig_neg_h / one_minus_er) / len_r
            acc = 1.0 if rw > rl else 0.0
        elif mode == "ipo":
            rw_raw = c_lp - ref_c
            rl_raw = r_lp - ref_r
            delta = rw_raw - rl_raw
            target = 0.5 / b
            diff = delta - target
            loss = diff * diff
            gc = 2.0 * diff
            gr = -2.0 * diff
            rw = b * rw_raw
            rl = b * rl_raw
            h = b * delta
            acc = 1.0 if rw_raw > rl_raw else 0.0
        else:
            rw = b * (c_lp - ref_c)
            rl = b * (r_lp - ref_r)
            h = rw - rl
            loss = (1.0 - eps) * _stable_softplus_py(-h) + eps * _stable_softplus_py(h)
            g_h = eps - _stable_sigmoid_py(-h)
            gc = b * g_h
            gr = -b * g_h
            acc = 1.0 if rw > rl else 0.0

        losses.append(loss)
        chosen_rewards.append(rw)
        rejected_rewards.append(rl)
        margins.append(h)
        grad_chosen.append(gc)
        grad_rejected.append(gr)
        sum_loss += loss
        sum_margin += h
        sum_acc += acc
        sum_rw += rw
        sum_rl += rl

    nf = float(n)
    return {
        "losses": np.asarray(losses, dtype=np.float64),
        "chosen_rewards": np.asarray(chosen_rewards, dtype=np.float64),
        "rejected_rewards": np.asarray(rejected_rewards, dtype=np.float64),
        "margins": np.asarray(margins, dtype=np.float64),
        "grad_chosen": np.asarray(grad_chosen, dtype=np.float64),
        "grad_rejected": np.asarray(grad_rejected, dtype=np.float64),
        "mean_loss": sum_loss / nf,
        "mean_margin": sum_margin / nf,
        "accuracy": sum_acc / nf,
        "mean_chosen_reward": sum_rw / nf,
        "mean_rejected_reward": sum_rl / nf,
        "method": mode,
        "num_pairs": n,
        "rust_accelerated": False,
    }


def compute_verifier_ensemble_scores(
    judge_scores: list[list[float]] | np.ndarray,
    *,
    judge_reliabilities: list[float] | np.ndarray | None = None,
    abstention_std_threshold: float = 0.25,
    auto_calibrate: bool = True,
    pass_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute reliability-weighted multi-judge consensus with adversarial outlier suppression."""
    s_arr = np.ascontiguousarray(np.asarray(judge_scores, dtype=np.float64))
    if s_arr.ndim != 2:
        raise ValueError("judge_scores must be a 2D [N, J] array")
    n, j = int(s_arr.shape[0]), int(s_arr.shape[1])
    rel_arr = (
        np.ascontiguousarray(np.asarray(judge_reliabilities, dtype=np.float64)).ravel()
        if judge_reliabilities is not None
        else None
    )
    abs_thresh = (
        max(0.0, float(abstention_std_threshold))
        if math.isfinite(float(abstention_std_threshold))
        else 0.25
    )
    pass_thresh = (
        min(max(float(pass_threshold), 0.0), 1.0)
        if math.isfinite(float(pass_threshold))
        else 0.5
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_verifier_ensemble_scores"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_verifier_ensemble_scores(
                s_arr,
                rel_arr,
                abs_thresh,
                bool(auto_calibrate),
                pass_thresh,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0 or j == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "consensus_scores": empty,
            "disagreement_stds": empty.copy(),
            "sample_agreements": empty.copy(),
            "abstain_mask": [],
            "effective_judge_weights": [],
            "judge_disagreement_mse": [],
            "mean_consensus_score": 0.0,
            "mean_agreement": 0.0,
            "abstention_rate": 0.0,
            "pass_rate": 0.0,
            "effective_num_judges": 0.0,
            "num_samples": 0,
            "num_judges": 0,
            "rust_accelerated": False,
        }

    rows: list[list[float]] = [
        [min(max(float(v), 0.0), 1.0) if math.isfinite(float(v)) else 0.0 for v in row]
        for row in s_arr.tolist()
    ]

    prior = [0.0] * j
    prior_sum = 0.0
    if rel_arr is not None and int(rel_arr.shape[0]) >= j:
        rel_list = rel_arr[:j].tolist()
        for k in range(j):
            w = (
                max(0.0, float(rel_list[k]))
                if math.isfinite(float(rel_list[k]))
                else 0.0
            )
            prior[k] = w
            prior_sum += w
    if prior_sum <= 1e-18:
        prior = [1.0 / float(j)] * j
    else:
        prior = [w / prior_sum for w in prior]

    medians: list[float] = []
    for row in rows:
        sr = sorted(row)
        if j % 2 == 1:
            medians.append(sr[j // 2])
        else:
            medians.append(0.5 * (sr[j // 2 - 1] + sr[j // 2]))

    judge_mse = [0.0] * j
    for i, row in enumerate(rows):
        med = medians[i]
        for k in range(j):
            d = row[k] - med
            judge_mse[k] += d * d
    nf = float(n)
    judge_mse = [v / nf for v in judge_mse]

    weights = list(prior)
    if auto_calibrate and j >= 3:
        raw_w = [prior[k] * (1.0 / (judge_mse[k] + 0.02)) for k in range(j)]
        w_sum = sum(raw_w)
        if w_sum > 1e-18:
            weights = [v / w_sum for v in raw_w]

    pair_denom = float(j * (j - 1)) * 0.5 if j > 1 else 1.0
    consensus_scores: list[float] = []
    disagreement_stds: list[float] = []
    sample_agreements: list[float] = []
    abstain_mask: list[bool] = []

    sum_cons = 0.0
    sum_agree = 0.0
    abstain_cnt = 0
    non_abstain_cnt = 0
    pass_cnt = 0

    for row in rows:
        mean = sum(weights[k] * row[k] for k in range(j))
        var = sum(weights[k] * (row[k] - mean) ** 2 for k in range(j))
        std = math.sqrt(max(0.0, var))
        if j <= 1:
            agree = 1.0
        else:
            diff_sum = 0.0
            for a in range(j):
                for b_idx in range(a + 1, j):
                    diff_sum += abs(row[a] - row[b_idx])
            agree = min(max(1.0 - diff_sum / pair_denom, 0.0), 1.0)
        abstain = std > abs_thresh

        consensus_scores.append(mean)
        disagreement_stds.append(std)
        sample_agreements.append(agree)
        abstain_mask.append(abstain)
        sum_cons += mean
        sum_agree += agree
        if abstain:
            abstain_cnt += 1
        else:
            non_abstain_cnt += 1
            if mean >= pass_thresh:
                pass_cnt += 1

    w_sq_sum = sum(w * w for w in weights)
    eff_judges = (1.0 / w_sq_sum) if w_sq_sum > 1e-18 else 0.0

    return {
        "consensus_scores": np.asarray(consensus_scores, dtype=np.float64),
        "disagreement_stds": np.asarray(disagreement_stds, dtype=np.float64),
        "sample_agreements": np.asarray(sample_agreements, dtype=np.float64),
        "abstain_mask": abstain_mask,
        "effective_judge_weights": weights,
        "judge_disagreement_mse": judge_mse,
        "mean_consensus_score": sum_cons / nf,
        "mean_agreement": sum_agree / nf,
        "abstention_rate": float(abstain_cnt) / nf,
        "pass_rate": (
            float(pass_cnt) / float(non_abstain_cnt) if non_abstain_cnt > 0 else 0.0
        ),
        "effective_num_judges": eff_judges,
        "num_samples": n,
        "num_judges": j,
        "rust_accelerated": False,
    }


def compute_prm_beam_scores(
    step_scores: list[list[float]] | np.ndarray,
    *,
    step_mask: list[list[float]] | np.ndarray | None = None,
    aggregation: str = "product",
    gamma: float = 0.95,
    prune_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute multi-step PRM trajectory aggregations & early beam pruning compute savings."""
    s_arr = np.ascontiguousarray(np.asarray(step_scores, dtype=np.float64))
    if s_arr.ndim != 2:
        raise ValueError("step_scores must be a 2D [N, S] array")
    n, s_len = int(s_arr.shape[0]), int(s_arr.shape[1])

    m_arr: np.ndarray | None = None
    if step_mask is not None:
        m_arr = np.ascontiguousarray(np.asarray(step_mask, dtype=np.float64))
        if m_arr.shape != (n, s_len):
            raise ValueError("step_mask shape must match step_scores [N, S]")

    agg_in = str(aggregation or "product").strip().lower()
    agg = (
        agg_in
        if agg_in in {"product", "min", "geomean", "last", "discounted"}
        else "product"
    )
    g = min(max(float(gamma), 0.0), 1.0) if math.isfinite(float(gamma)) else 0.95
    p_thresh = (
        min(max(float(prune_threshold), 0.0), 1.0)
        if math.isfinite(float(prune_threshold))
        else 0.25
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_prm_beam_scores"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_prm_beam_scores(s_arr, m_arr, agg, g, p_thresh),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0 or s_len == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "trajectory_scores": empty,
            "min_step_scores": empty.copy(),
            "product_scores": empty.copy(),
            "geomean_scores": empty.copy(),
            "pruned_at_step": [],
            "active_steps": [],
            "executed_steps": [],
            "best_trajectory_index": 0,
            "best_trajectory_score": 0.0,
            "mean_trajectory_score": 0.0,
            "pruned_fraction": 0.0,
            "compute_savings_fraction": 0.0,
            "total_active_steps": 0,
            "total_executed_steps": 0,
            "aggregation": agg,
            "num_trajectories": 0,
            "max_steps": 0,
            "rust_accelerated": False,
        }

    s_rows = s_arr.tolist()
    m_rows = m_arr.tolist() if m_arr is not None else None

    trajectory_scores: list[float] = []
    min_step_scores: list[float] = []
    product_scores: list[float] = []
    geomean_scores: list[float] = []
    pruned_at_step: list[int] = []
    active_steps: list[int] = []
    executed_steps: list[int] = []

    best_idx = 0
    best_score = -float("inf")
    sum_score = 0.0
    pruned_cnt = 0
    total_act = 0
    total_exec = 0

    for i in range(n):
        row = s_rows[i]
        m_row = m_rows[i] if m_rows is not None else None
        active_vals: list[float] = []
        for t in range(s_len):
            is_act = True
            if m_row is not None:
                mv = float(m_row[t])
                is_act = math.isfinite(mv) and mv > 0.0
            if is_act:
                rv = float(row[t])
                active_vals.append(min(max(rv, 0.0), 1.0) if math.isfinite(rv) else 0.0)

        k = len(active_vals)
        if k == 0:
            ts = ms = ps = gs = 0.0
            pr = -1
            ex = 0
        else:
            ms = float("inf")
            ps = 1.0
            log_sum = 0.0
            disc_num = 0.0
            disc_den = 0.0
            g_pow = 1.0
            pr = -1
            ex = k
            for step_idx, p in enumerate(active_vals):
                if p < ms:
                    ms = p
                ps *= p
                log_sum += math.log(max(p, 1e-12))
                disc_num += g_pow * p
                disc_den += g_pow
                g_pow *= g
                if pr < 0 and step_idx + 1 < k:
                    if agg == "min":
                        running = ms
                    elif agg == "geomean":
                        running = math.exp(log_sum / float(step_idx + 1))
                    elif agg == "last":
                        running = p
                    elif agg == "discounted":
                        running = disc_num / max(disc_den, 1e-12)
                    else:
                        running = ps
                    if running < p_thresh:
                        pr = step_idx
                        ex = step_idx + 1
            gs = 0.0 if ms <= 0.0 else math.exp(log_sum / float(k))
            last_s = active_vals[k - 1]
            disc_s = disc_num / max(disc_den, 1e-12)
            if agg == "min":
                ts = ms
            elif agg == "geomean":
                ts = gs
            elif agg == "last":
                ts = last_s
            elif agg == "discounted":
                ts = disc_s
            else:
                ts = ps

        if ts > best_score:
            best_score = ts
            best_idx = i
        sum_score += ts
        if pr >= 0:
            pruned_cnt += 1
        total_act += k
        total_exec += ex
        trajectory_scores.append(ts)
        min_step_scores.append(ms)
        product_scores.append(ps)
        geomean_scores.append(gs)
        pruned_at_step.append(pr)
        active_steps.append(k)
        executed_steps.append(ex)

    compute_savings = (
        float(max(0, total_act - total_exec)) / float(total_act)
        if total_act > 0
        else 0.0
    )
    return {
        "trajectory_scores": np.asarray(trajectory_scores, dtype=np.float64),
        "min_step_scores": np.asarray(min_step_scores, dtype=np.float64),
        "product_scores": np.asarray(product_scores, dtype=np.float64),
        "geomean_scores": np.asarray(geomean_scores, dtype=np.float64),
        "pruned_at_step": pruned_at_step,
        "active_steps": active_steps,
        "executed_steps": executed_steps,
        "best_trajectory_index": best_idx,
        "best_trajectory_score": best_score if math.isfinite(best_score) else 0.0,
        "mean_trajectory_score": sum_score / float(n),
        "pruned_fraction": float(pruned_cnt) / float(n),
        "compute_savings_fraction": compute_savings,
        "total_active_steps": total_act,
        "total_executed_steps": total_exec,
        "aggregation": agg,
        "num_trajectories": n,
        "max_steps": s_len,
        "rust_accelerated": False,
    }


def compute_rollout_mismatch_calibration(
    trainer_logps: list[list[float]] | np.ndarray,
    rollout_logps: list[list[float]] | np.ndarray,
    *,
    mask: list[list[float]] | np.ndarray | None = None,
    tis_cap: float = 2.0,
    warn_p95_gap: float = 0.08,
    critical_p95_gap: float = 0.20,
    min_tis_ess_ratio: float = 0.40,
) -> dict[str, Any]:
    """Audit inference-vs-trainer log-prob drift & compute Truncated Importance Sampling (TIS) weights."""
    t_arr = np.ascontiguousarray(np.asarray(trainer_logps, dtype=np.float64))
    r_arr = np.ascontiguousarray(np.asarray(rollout_logps, dtype=np.float64))
    if t_arr.ndim == 1:
        t_arr = t_arr.reshape(1, -1)
    if r_arr.ndim == 1:
        r_arr = r_arr.reshape(1, -1)
    if t_arr.ndim != 2 or r_arr.shape != t_arr.shape:
        raise ValueError(
            "trainer_logps and rollout_logps must have matching shape [B, T]"
        )
    bsz, seq_len = int(t_arr.shape[0]), int(t_arr.shape[1])

    m_arr: np.ndarray | None = None
    if mask is not None:
        m_arr = np.ascontiguousarray(np.asarray(mask, dtype=np.float64))
        if m_arr.ndim == 1 and bsz == 1:
            m_arr = m_arr.reshape(1, -1)
        if m_arr.shape != (bsz, seq_len):
            raise ValueError("mask shape must match trainer_logps [B, T]")

    cap = max(1.0, float(tis_cap)) if math.isfinite(float(tis_cap)) else 2.0
    warn_g = (
        max(0.0, float(warn_p95_gap)) if math.isfinite(float(warn_p95_gap)) else 0.08
    )
    crit_g = (
        max(warn_g, float(critical_p95_gap))
        if math.isfinite(float(critical_p95_gap))
        else max(warn_g, 0.20)
    )
    min_ess = (
        min(max(float(min_tis_ess_ratio), 0.0), 1.0)
        if math.isfinite(float(min_tis_ess_ratio))
        else 0.40
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_rollout_mismatch_calibration"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_rollout_mismatch_calibration(
                t_arr, r_arr, m_arr, cap, warn_g, crit_g, min_ess
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if bsz == 0 or seq_len == 0:
        return {
            "tis_weights": np.zeros((bsz, seq_len), dtype=np.float64),
            "seq_mean_abs_gaps": [],
            "mean_abs_logp_gap": 0.0,
            "p95_abs_logp_gap": 0.0,
            "max_abs_logp_gap": 0.0,
            "tis_clipped_fraction": 0.0,
            "mean_tis_weight": 1.0,
            "tis_ess_ratio": 1.0,
            "kl_forward_k3": 0.0,
            "kl_reverse_k3": 0.0,
            "kl_asymmetry": 0.0,
            "verdict": "ALIGNED",
            "active_tokens": 0,
            "batch_size": 0,
            "seq_len": 0,
            "rust_accelerated": False,
        }

    t_rows = t_arr.tolist()
    r_rows = r_arr.tolist()
    m_rows = m_arr.tolist() if m_arr is not None else None

    tis_weights: np.ndarray[Any, np.dtype[np.float64]] = np.zeros(
        (bsz, seq_len), dtype=np.float64
    )
    seq_mean_abs_gaps: list[float] = []
    all_gaps: list[float] = []

    total_abs = 0.0
    max_gap = 0.0
    total_w = 0.0
    total_w_sq = 0.0
    total_kl_fwd = 0.0
    total_kl_rev = 0.0
    total_clipped = 0
    total_active = 0

    for b_idx in range(bsz):
        t_row = t_rows[b_idx]
        r_row = r_rows[b_idx]
        m_row = m_rows[b_idx] if m_rows is not None else None
        seq_abs = 0.0
        seq_act = 0
        for t_idx in range(seq_len):
            if m_row is not None:
                mv = float(m_row[t_idx])
                if not (math.isfinite(mv) and mv > 0.0):
                    continue
            tv = float(t_row[t_idx])
            rv = float(r_row[t_idx])
            t_clean = tv if math.isfinite(tv) else 0.0
            r_clean = rv if math.isfinite(rv) else 0.0
            d = min(max(t_clean - r_clean, -20.0), 20.0)
            ad = abs(d)
            raw_w = math.exp(d)
            tw = min(raw_w, cap)
            tis_weights[b_idx, t_idx] = tw
            all_gaps.append(ad)
            seq_abs += ad
            total_abs += ad
            if ad > max_gap:
                max_gap = ad
            if raw_w > cap:
                total_clipped += 1
            total_w += tw
            total_w_sq += tw * tw
            total_kl_fwd += math.exp(-d) - 1.0 + d
            total_kl_rev += raw_w - 1.0 - d
            seq_act += 1
            total_active += 1
        seq_mean_abs_gaps.append(seq_abs / float(seq_act) if seq_act > 0 else 0.0)

    if total_active == 0:
        return {
            "tis_weights": tis_weights,
            "seq_mean_abs_gaps": seq_mean_abs_gaps,
            "mean_abs_logp_gap": 0.0,
            "p95_abs_logp_gap": 0.0,
            "max_abs_logp_gap": 0.0,
            "tis_clipped_fraction": 0.0,
            "mean_tis_weight": 1.0,
            "tis_ess_ratio": 1.0,
            "kl_forward_k3": 0.0,
            "kl_reverse_k3": 0.0,
            "kl_asymmetry": 0.0,
            "verdict": "ALIGNED",
            "active_tokens": 0,
            "batch_size": bsz,
            "seq_len": seq_len,
            "rust_accelerated": False,
        }

    all_gaps.sort()
    p95_idx = min(
        int(math.floor(float(total_active - 1) * 0.95 + 0.5)), total_active - 1
    )
    p95_abs_logp_gap = all_gaps[p95_idx]

    af = float(total_active)
    mean_abs_logp_gap = total_abs / af
    tis_clipped_fraction = float(total_clipped) / af
    mean_tis_weight = total_w / af
    tis_ess_ratio = (
        min(max((total_w * total_w) / (af * total_w_sq), 0.0), 1.0)
        if total_w_sq > 1e-18
        else 0.0
    )
    kl_forward_k3 = max(0.0, total_kl_fwd / af)
    kl_reverse_k3 = max(0.0, total_kl_rev / af)
    kl_asymmetry = abs(kl_forward_k3 - kl_reverse_k3)

    if p95_abs_logp_gap > crit_g or tis_ess_ratio < min_ess:
        verdict = "FALLBACK_BF16_ROLLOUT"
    elif p95_abs_logp_gap > warn_g or tis_clipped_fraction > 0.10:
        verdict = "MISMATCH_WARN"
    else:
        verdict = "ALIGNED"

    return {
        "tis_weights": tis_weights,
        "seq_mean_abs_gaps": seq_mean_abs_gaps,
        "mean_abs_logp_gap": mean_abs_logp_gap,
        "p95_abs_logp_gap": p95_abs_logp_gap,
        "max_abs_logp_gap": max_gap,
        "tis_clipped_fraction": tis_clipped_fraction,
        "mean_tis_weight": mean_tis_weight,
        "tis_ess_ratio": tis_ess_ratio,
        "kl_forward_k3": kl_forward_k3,
        "kl_reverse_k3": kl_reverse_k3,
        "kl_asymmetry": kl_asymmetry,
        "verdict": verdict,
        "active_tokens": total_active,
        "batch_size": bsz,
        "seq_len": seq_len,
        "rust_accelerated": False,
    }


def compute_async_staleness_weights(
    policy_lags: list[float] | list[int] | np.ndarray,
    raw_advantages: list[float] | np.ndarray,
    *,
    seq_kls: list[float] | np.ndarray | None = None,
    half_life: float = 2.0,
    max_lag: float = 4.0,
    kl_decay: float = 1.0,
    min_weight: float = 0.05,
) -> dict[str, Any]:
    """Compute disaggregated async RL policy-lag staleness decay weights & staleness-aware advantages."""
    lag_arr = np.ascontiguousarray(np.asarray(policy_lags, dtype=np.float64)).ravel()
    adv_arr = np.ascontiguousarray(np.asarray(raw_advantages, dtype=np.float64)).ravel()
    kl_arr = (
        np.ascontiguousarray(np.asarray(seq_kls, dtype=np.float64)).ravel()
        if seq_kls is not None
        else None
    )

    hl = max(1e-6, float(half_life)) if math.isfinite(float(half_life)) else 2.0
    max_l = max(0.0, float(max_lag)) if math.isfinite(float(max_lag)) else 4.0
    kl_d = max(0.0, float(kl_decay)) if math.isfinite(float(kl_decay)) else 1.0
    min_w = (
        min(max(float(min_weight), 0.0), 1.0)
        if math.isfinite(float(min_weight))
        else 0.05
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_async_staleness_weights"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_async_staleness_weights(
                lag_arr, adv_arr, kl_arr, hl, max_l, kl_d, min_w
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    n = min(int(lag_arr.shape[0]), int(adv_arr.shape[0]))
    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "staleness_weights": empty,
            "weighted_advantages": empty.copy(),
            "dropped_mask": [],
            "retained_count": 0,
            "dropped_count": 0,
            "retained_fraction": 1.0,
            "mean_weight": 1.0,
            "mean_retained_weight": 1.0,
            "mean_retained_lag": 0.0,
            "max_observed_lag": 0.0,
            "staleness_ess_ratio": 1.0,
            "verdict": "FRESH",
            "num_samples": 0,
            "rust_accelerated": False,
        }

    lag_list = lag_arr[:n].tolist()
    adv_list = adv_arr[:n].tolist()
    kl_list = (
        kl_arr[:n].tolist()
        if (kl_arr is not None and int(kl_arr.shape[0]) >= n)
        else None
    )

    ln2 = math.log(2.0)
    staleness_weights: list[float] = []
    weighted_advantages: list[float] = []
    dropped_mask: list[bool] = []
    retained_cnt = 0
    sum_w = 0.0
    sum_w_sq = 0.0
    sum_ret_lag = 0.0
    max_obs_lag = 0.0

    for i in range(n):
        lv = float(lag_list[i])
        lag = max(0.0, lv) if math.isfinite(lv) else 0.0
        av = float(adv_list[i])
        adv = av if math.isfinite(av) else 0.0
        if kl_list is not None:
            kv = float(kl_list[i])
            kl = max(0.0, kv) if math.isfinite(kv) else 0.0
        else:
            kl = 0.0

        if lag > max_obs_lag:
            max_obs_lag = lag
        if lag > max_l + 1e-12:
            staleness_weights.append(0.0)
            weighted_advantages.append(0.0)
            dropped_mask.append(True)
        else:
            lag_w = math.exp(min(max(-ln2 * lag / hl, -40.0), 0.0))
            kl_w = math.exp(min(max(-kl_d * kl, -40.0), 0.0))
            w = min(max(lag_w * kl_w, min_w), 1.0)
            staleness_weights.append(w)
            weighted_advantages.append(w * adv)
            dropped_mask.append(False)
            retained_cnt += 1
            sum_w += w
            sum_w_sq += w * w
            sum_ret_lag += lag

    nf = float(n)
    dropped_cnt = n - retained_cnt
    retained_fraction = float(retained_cnt) / nf
    mean_weight = sum_w / nf
    if retained_cnt > 0:
        rf = float(retained_cnt)
        mean_retained_weight = sum_w / rf
        mean_retained_lag = sum_ret_lag / rf
        staleness_ess_ratio = (
            min(max((sum_w * sum_w) / (rf * sum_w_sq), 0.0), 1.0)
            if sum_w_sq > 1e-18
            else 0.0
        )
    else:
        mean_retained_weight = 0.0
        mean_retained_lag = 0.0
        staleness_ess_ratio = 0.0

    if (
        retained_fraction < 0.50
        or staleness_ess_ratio < 0.40
        or mean_retained_weight < 0.25
    ):
        verdict = "SYNC_REQUIRED"
    elif (
        retained_fraction < 0.85
        or mean_retained_weight < 0.65
        or staleness_ess_ratio < 0.75
    ):
        verdict = "STALE_WARN"
    else:
        verdict = "FRESH"

    return {
        "staleness_weights": np.asarray(staleness_weights, dtype=np.float64),
        "weighted_advantages": np.asarray(weighted_advantages, dtype=np.float64),
        "dropped_mask": dropped_mask,
        "retained_count": retained_cnt,
        "dropped_count": dropped_cnt,
        "retained_fraction": retained_fraction,
        "mean_weight": mean_weight,
        "mean_retained_weight": mean_retained_weight,
        "mean_retained_lag": mean_retained_lag,
        "max_observed_lag": max_obs_lag,
        "staleness_ess_ratio": staleness_ess_ratio,
        "verdict": verdict,
        "num_samples": n,
        "rust_accelerated": False,
    }


def compute_moe_router_health(
    router_probs: list[list[float]] | np.ndarray,
    *,
    mask: list[float] | np.ndarray | None = None,
    top_k: int = 2,
    aux_loss_coef: float = 0.01,
    collapse_gini_threshold: float = 0.45,
    dead_expert_ratio: float = 0.05,
) -> dict[str, Any]:
    """Compute Switch/DeepSeek MoE router load-balancing aux loss, Gini inequality & collapse guard."""
    p_arr = np.ascontiguousarray(np.asarray(router_probs, dtype=np.float64))
    if p_arr.ndim != 2:
        raise ValueError("router_probs must be a 2D [T, E] array")
    t_cnt, e_cnt = int(p_arr.shape[0]), int(p_arr.shape[1])

    m_arr: np.ndarray | None = None
    if mask is not None:
        m_arr = np.ascontiguousarray(np.asarray(mask, dtype=np.float64)).ravel()
        if int(m_arr.shape[0]) != t_cnt:
            raise ValueError("mask length must match router_probs rows T")

    k = max(1, min(int(top_k), max(1, e_cnt)))
    aux_c = (
        max(0.0, float(aux_loss_coef)) if math.isfinite(float(aux_loss_coef)) else 0.01
    )
    gini_thresh = (
        min(max(float(collapse_gini_threshold), 0.0), 1.0)
        if math.isfinite(float(collapse_gini_threshold))
        else 0.45
    )
    dead_ratio = (
        min(max(float(dead_expert_ratio), 0.0), 1.0)
        if math.isfinite(float(dead_expert_ratio))
        else 0.05
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_moe_router_health"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_moe_router_health(
                p_arr, m_arr, k, aux_c, gini_thresh, dead_ratio
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if t_cnt == 0 or e_cnt == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "expert_load_fractions": empty,
            "expert_mean_probs": empty.copy(),
            "aux_loss_raw": 0.0,
            "aux_loss_weighted": 0.0,
            "normalized_load_entropy": 1.0,
            "load_gini": 0.0,
            "max_to_mean_load_ratio": 1.0,
            "effective_experts": 0.0,
            "dead_expert_indices": [],
            "dead_expert_fraction": 0.0,
            "verdict": "BALANCED",
            "active_tokens": 0,
            "num_experts": 0,
            "top_k": 0,
            "rust_accelerated": False,
        }

    rows = p_arr.tolist()
    m_list = m_arr.tolist() if m_arr is not None else None
    inv_e = 1.0 / float(e_cnt)

    prob_sums = [0.0] * e_cnt
    route_counts = [0] * e_cnt
    active_tokens = 0

    for t in range(t_cnt):
        if m_list is not None:
            mv = float(m_list[t])
            if not (math.isfinite(mv) and mv > 0.0):
                continue
        row = rows[t]
        clean = [max(0.0, float(v)) if math.isfinite(float(v)) else 0.0 for v in row]
        r_sum = sum(clean)
        if r_sum > 1e-12:
            inv_s = 1.0 / r_sum
            norm_row = [v * inv_s for v in clean]
        else:
            norm_row = [inv_e] * e_cnt
        for e in range(e_cnt):
            prob_sums[e] += norm_row[e]
        order = sorted(range(e_cnt), key=lambda idx: (-norm_row[idx], idx))
        for exp_idx in order[:k]:
            route_counts[exp_idx] += 1
        active_tokens += 1

    if active_tokens == 0:
        zeros: np.ndarray[Any, np.dtype[np.float64]] = np.zeros(
            (e_cnt,), dtype=np.float64
        )
        return {
            "expert_load_fractions": zeros,
            "expert_mean_probs": zeros.copy(),
            "aux_loss_raw": 0.0,
            "aux_loss_weighted": 0.0,
            "normalized_load_entropy": 1.0,
            "load_gini": 0.0,
            "max_to_mean_load_ratio": 1.0,
            "effective_experts": 0.0,
            "dead_expert_indices": [],
            "dead_expert_fraction": 0.0,
            "verdict": "BALANCED",
            "active_tokens": 0,
            "num_experts": e_cnt,
            "top_k": k,
            "rust_accelerated": False,
        }

    af = float(active_tokens)
    total_routes = float(active_tokens * k)
    ef = float(e_cnt)
    expert_mean_probs = [ps / af for ps in prob_sums]
    expert_load_fractions = [float(rc) / total_routes for rc in route_counts]

    aux_dot = sum(expert_load_fractions[e] * expert_mean_probs[e] for e in range(e_cnt))
    aux_loss_raw = ef * aux_dot
    aux_loss_weighted = aux_c * aux_loss_raw

    f_sq_sum = sum(f * f for f in expert_load_fractions)
    max_f = max(expert_load_fractions)
    entropy = -sum(f * math.log(f) for f in expert_load_fractions if f > 1e-15)
    normalized_load_entropy = (
        1.0 if e_cnt <= 1 else min(max(entropy / math.log(ef), 0.0), 1.0)
    )

    sorted_f = sorted(expert_load_fractions)
    f_sum = sum(sorted_f)
    if f_sum > 1e-15:
        weighted_idx_sum = sum(float(idx + 1) * val for idx, val in enumerate(sorted_f))
        load_gini = min(
            max(
                (2.0 * weighted_idx_sum) / (ef * f_sum) - (ef + 1.0) / ef,
                0.0,
            ),
            1.0,
        )
    else:
        load_gini = 0.0

    max_to_mean_load_ratio = max_f * ef
    effective_experts = min(max(1.0 / f_sq_sum, 0.0), ef) if f_sq_sum > 1e-18 else 0.0
    dead_thresh = dead_ratio / ef
    dead_expert_indices = [
        e for e, f in enumerate(expert_load_fractions) if f < dead_thresh - 1e-15
    ]
    dead_expert_fraction = float(len(dead_expert_indices)) / ef

    if (
        load_gini > gini_thresh
        or dead_expert_fraction >= 0.25
        or normalized_load_entropy < 0.50
    ):
        verdict = "EXPERT_COLLAPSE"
    elif (
        load_gini > gini_thresh * 0.5
        or bool(dead_expert_indices)
        or max_to_mean_load_ratio > 1.75
    ):
        verdict = "IMBALANCED_WARN"
    else:
        verdict = "BALANCED"

    return {
        "expert_load_fractions": np.asarray(expert_load_fractions, dtype=np.float64),
        "expert_mean_probs": np.asarray(expert_mean_probs, dtype=np.float64),
        "aux_loss_raw": aux_loss_raw,
        "aux_loss_weighted": aux_loss_weighted,
        "normalized_load_entropy": normalized_load_entropy,
        "load_gini": load_gini,
        "max_to_mean_load_ratio": max_to_mean_load_ratio,
        "effective_experts": effective_experts,
        "dead_expert_indices": dead_expert_indices,
        "dead_expert_fraction": dead_expert_fraction,
        "verdict": verdict,
        "active_tokens": active_tokens,
        "num_experts": e_cnt,
        "top_k": k,
        "rust_accelerated": False,
    }


def compute_reasoning_budget_efficiency(
    thinking_tokens: list[float] | np.ndarray,
    *,
    answer_tokens: list[float] | np.ndarray | None = None,
    rewards: list[float] | np.ndarray | None = None,
    target_budgets: list[float] | np.ndarray | None = None,
    default_budget: float = 1024.0,
    overthink_ratio_threshold: float = 1.25,
    efficiency_bonus_weight: float = 0.15,
    pass_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate reasoning-token budget utilization, overthinking waste, and adaptive budget sizing."""
    t_arr = np.ascontiguousarray(np.asarray(thinking_tokens, dtype=np.float64)).reshape(
        -1
    )
    n = int(t_arr.shape[0])
    a_arr: np.ndarray | None = None
    if answer_tokens is not None:
        a_arr = np.ascontiguousarray(
            np.asarray(answer_tokens, dtype=np.float64)
        ).reshape(-1)
        if int(a_arr.shape[0]) != n:
            raise ValueError("answer_tokens length must match thinking_tokens")
    r_arr: np.ndarray | None = None
    if rewards is not None:
        r_arr = np.ascontiguousarray(np.asarray(rewards, dtype=np.float64)).reshape(-1)
        if int(r_arr.shape[0]) != n:
            raise ValueError("rewards length must match thinking_tokens")
    b_arr: np.ndarray | None = None
    if target_budgets is not None:
        b_arr = np.ascontiguousarray(
            np.asarray(target_budgets, dtype=np.float64)
        ).reshape(-1)
        if int(b_arr.shape[0]) != n:
            raise ValueError("target_budgets length must match thinking_tokens")

    def_b = max(
        1.0,
        float(default_budget) if math.isfinite(float(default_budget)) else 1024.0,
    )
    over_thresh = max(
        1e-3,
        (
            float(overthink_ratio_threshold)
            if math.isfinite(float(overthink_ratio_threshold))
            else 1.25
        ),
    )
    eff_w = min(
        max(
            (
                float(efficiency_bonus_weight)
                if math.isfinite(float(efficiency_bonus_weight))
                else 0.15
            ),
            0.0,
        ),
        1.0,
    )
    pass_t = min(
        max(
            float(pass_threshold) if math.isfinite(float(pass_threshold)) else 0.5,
            0.0,
        ),
        1.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_reasoning_budget_efficiency"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_reasoning_budget_efficiency(
                t_arr,
                a_arr,
                r_arr,
                b_arr,
                def_b,
                over_thresh,
                eff_w,
                pass_t,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "utilizations": empty,
            "think_shares": empty.copy(),
            "efficiency_deltas": empty.copy(),
            "shaped_rewards": empty.copy(),
            "overthinking_mask": [],
            "mean_thinking_tokens": 0.0,
            "mean_utilization": 0.0,
            "p95_utilization": 0.0,
            "overthinking_fraction": 0.0,
            "wasted_thinking_tokens": 0.0,
            "wasted_thinking_fraction": 0.0,
            "pass_rate": 0.0,
            "mean_pass_thinking_tokens": 0.0,
            "recommended_budget": def_b,
            "verdict": "BUDGET_OPTIMAL",
            "num_samples": 0,
            "rust_accelerated": False,
        }

    t_list = t_arr.tolist()
    a_list = a_arr.tolist() if a_arr is not None else None
    r_list = r_arr.tolist() if r_arr is not None else [1.0] * n
    b_list = b_arr.tolist() if b_arr is not None else None

    utilizations: list[float] = []
    think_shares: list[float] = []
    efficiency_deltas: list[float] = []
    shaped_rewards: list[float] = []
    overthinking_mask: list[bool] = []
    sum_think = 0.0
    sum_util = 0.0
    sum_wasted = 0.0
    over_cnt = 0
    pass_cnt = 0
    sum_pass_think = 0.0

    for i in range(n):
        tv = float(t_list[i])
        think = max(0.0, tv) if math.isfinite(tv) else 0.0
        if a_list is not None:
            av = float(a_list[i])
            ans = max(0.0, av) if math.isfinite(av) else 0.0
        else:
            ans = 0.0
        rv = float(r_list[i])
        rew = rv if math.isfinite(rv) else 0.0
        if b_list is not None:
            bv = float(b_list[i])
            budget = max(1.0, bv) if math.isfinite(bv) else 1.0
        else:
            budget = def_b

        util = think / budget
        share = think / max(think + ans, 1.0)
        passed = rew >= pass_t
        over = util > over_thresh
        if passed:
            eff_delta = eff_w * min(max(1.0 - util, -1.0), 1.0)
        elif over:
            eff_delta = -eff_w * min(util - over_thresh, 1.0)
        else:
            eff_delta = 0.0
        shaped = rew + eff_delta
        if over:
            wasted = max(think - budget, 0.0) if passed else think
        else:
            wasted = 0.0

        utilizations.append(util)
        think_shares.append(share)
        efficiency_deltas.append(eff_delta)
        shaped_rewards.append(shaped)
        overthinking_mask.append(over)
        sum_think += think
        sum_util += util
        sum_wasted += wasted
        if over:
            over_cnt += 1
        if passed:
            pass_cnt += 1
            sum_pass_think += think

    nf = float(n)
    mean_thinking_tokens = sum_think / nf
    mean_utilization = sum_util / nf
    sorted_u = sorted(utilizations)
    p95_idx = min(int(math.floor(float(n - 1) * 0.95 + 0.5)), n - 1)
    p95_utilization = sorted_u[p95_idx]
    overthinking_fraction = float(over_cnt) / nf
    wasted_thinking_fraction = (
        min(max(sum_wasted / sum_think, 0.0), 1.0) if sum_think > 1e-12 else 0.0
    )
    pass_rate = float(pass_cnt) / nf
    mean_pass_thinking_tokens = (
        sum_pass_think / float(pass_cnt) if pass_cnt > 0 else 0.0
    )

    if overthinking_fraction >= 0.40 or wasted_thinking_fraction >= 0.45:
        verdict = "OVERTHINKING_COLLAPSE"
    elif pass_rate < 0.30 and mean_utilization >= 0.90:
        verdict = "UNDER_BUDGETED"
    elif overthinking_fraction >= 0.20 or wasted_thinking_fraction >= 0.25:
        verdict = "BUDGET_WARN"
    else:
        verdict = "BUDGET_OPTIMAL"

    if overthinking_fraction >= 0.30 or wasted_thinking_fraction >= 0.35:
        recommended_budget = max(def_b * 0.75, 64.0)
    elif pass_rate < 0.30 and mean_utilization >= 0.90:
        recommended_budget = def_b * 1.5
    elif pass_cnt > 0:
        recommended_budget = max(
            0.70 * def_b + 0.30 * max(mean_pass_thinking_tokens * 1.15, 64.0), 64.0
        )
    else:
        recommended_budget = def_b

    return {
        "utilizations": np.asarray(utilizations, dtype=np.float64),
        "think_shares": np.asarray(think_shares, dtype=np.float64),
        "efficiency_deltas": np.asarray(efficiency_deltas, dtype=np.float64),
        "shaped_rewards": np.asarray(shaped_rewards, dtype=np.float64),
        "overthinking_mask": overthinking_mask,
        "mean_thinking_tokens": mean_thinking_tokens,
        "mean_utilization": mean_utilization,
        "p95_utilization": p95_utilization,
        "overthinking_fraction": overthinking_fraction,
        "wasted_thinking_tokens": sum_wasted,
        "wasted_thinking_fraction": wasted_thinking_fraction,
        "pass_rate": pass_rate,
        "mean_pass_thinking_tokens": mean_pass_thinking_tokens,
        "recommended_budget": recommended_budget,
        "verdict": verdict,
        "num_samples": n,
        "rust_accelerated": False,
    }


def compute_speculative_rollout_gate(
    accepted_tokens: list[float] | np.ndarray,
    proposed_tokens: list[float] | np.ndarray,
    *,
    draft_step_ms: list[float] | np.ndarray | None = None,
    target_verify_ms: list[float] | np.ndarray | None = None,
    draft_kl_divs: list[float] | np.ndarray | None = None,
    target_cost_ratio: float = 4.0,
    min_acceptance_rate: float = 0.45,
    min_speedup: float = 1.20,
    max_draft_kl: float = 0.25,
) -> dict[str, Any]:
    """Audit draft-verify speculative rollout acceptance, speedup, KL drift, and routing gate."""
    acc_arr = np.ascontiguousarray(
        np.asarray(accepted_tokens, dtype=np.float64)
    ).reshape(-1)
    prop_arr = np.ascontiguousarray(
        np.asarray(proposed_tokens, dtype=np.float64)
    ).reshape(-1)
    if acc_arr.shape != prop_arr.shape:
        raise ValueError("accepted_tokens and proposed_tokens must have matching shape")
    n = int(acc_arr.shape[0])

    d_arr: np.ndarray | None = None
    t_arr: np.ndarray | None = None
    if draft_step_ms is not None:
        d_arr = np.ascontiguousarray(
            np.asarray(draft_step_ms, dtype=np.float64)
        ).reshape(-1)
        if int(d_arr.shape[0]) != n:
            raise ValueError("draft_step_ms length must match accepted_tokens")
    if target_verify_ms is not None:
        t_arr = np.ascontiguousarray(
            np.asarray(target_verify_ms, dtype=np.float64)
        ).reshape(-1)
        if int(t_arr.shape[0]) != n:
            raise ValueError("target_verify_ms length must match accepted_tokens")
    kl_arr: np.ndarray | None = None
    if draft_kl_divs is not None:
        kl_arr = np.ascontiguousarray(
            np.asarray(draft_kl_divs, dtype=np.float64)
        ).reshape(-1)
        if int(kl_arr.shape[0]) != n:
            raise ValueError("draft_kl_divs length must match accepted_tokens")

    t_ratio = max(
        1.0,
        float(target_cost_ratio) if math.isfinite(float(target_cost_ratio)) else 4.0,
    )
    min_acc = min(
        max(
            (
                float(min_acceptance_rate)
                if math.isfinite(float(min_acceptance_rate))
                else 0.45
            ),
            0.0,
        ),
        1.0,
    )
    min_spd = max(
        0.5, float(min_speedup) if math.isfinite(float(min_speedup)) else 1.20
    )
    max_kl = max(
        0.0, float(max_draft_kl) if math.isfinite(float(max_draft_kl)) else 0.25
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_speculative_rollout_gate"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_speculative_rollout_gate(
                acc_arr,
                prop_arr,
                d_arr,
                t_arr,
                kl_arr,
                t_ratio,
                min_acc,
                min_spd,
                max_kl,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "step_acceptance_rates": empty,
            "step_speedups": empty.copy(),
            "mean_acceptance_rate": 0.0,
            "mean_emitted_tokens": 1.0,
            "realized_speedup": 1.0,
            "mean_draft_kl": 0.0,
            "max_draft_kl_observed": 0.0,
            "recommended_draft_k": 4,
            "verdict": "SPEC_FAST",
            "num_steps": 0,
            "rust_accelerated": False,
        }

    acc_list = acc_arr.tolist()
    prop_list = prop_arr.tolist()
    has_timing = d_arr is not None and t_arr is not None
    d_list = d_arr.tolist() if has_timing and d_arr is not None else None
    t_list = t_arr.tolist() if has_timing and t_arr is not None else None
    kl_list = kl_arr.tolist() if kl_arr is not None else None

    step_acceptance_rates: list[float] = []
    step_speedups: list[float] = []
    sum_acc = 0.0
    sum_prop = 0.0
    sum_emitted = 0.0
    sum_spec = 0.0
    sum_base = 0.0
    sum_kl = 0.0
    max_kl_obs = 0.0

    for i in range(n):
        pv = float(prop_list[i])
        prop = max(1.0, pv) if math.isfinite(pv) else 1.0
        av = float(acc_list[i])
        acc = min(max(av if math.isfinite(av) else 0.0, 0.0), prop)
        alpha = acc / prop
        emitted = acc + 1.0
        if d_list is not None and t_list is not None:
            dv = float(d_list[i])
            tv = float(t_list[i])
            d_ms = max(0.0, dv) if math.isfinite(dv) else 0.0
            t_ms = max(1e-6, tv) if math.isfinite(tv) else 1e-6
            spec_cost = max(d_ms + t_ms, 1e-6)
            base_cost = emitted * t_ms
        else:
            spec_cost = prop + t_ratio
            base_cost = emitted * t_ratio
        spd = base_cost / spec_cost
        if kl_list is not None:
            kv = float(kl_list[i])
            kl = max(0.0, kv) if math.isfinite(kv) else 0.0
        else:
            kl = 0.0

        step_acceptance_rates.append(alpha)
        step_speedups.append(spd)
        sum_acc += acc
        sum_prop += prop
        sum_emitted += emitted
        sum_spec += spec_cost
        sum_base += base_cost
        sum_kl += kl
        if kl > max_kl_obs:
            max_kl_obs = kl

    nf = float(n)
    mean_acceptance_rate = (sum_acc / sum_prop) if sum_prop > 1e-12 else 0.0
    mean_emitted_tokens = sum_emitted / nf
    realized_speedup = (sum_base / sum_spec) if sum_spec > 1e-12 else 1.0
    mean_draft_kl = sum_kl / nf
    mean_k = sum_prop / nf

    if (
        mean_acceptance_rate < min_acc * 0.65
        or realized_speedup < 1.0
        or mean_draft_kl > max_kl * 2.0
    ):
        verdict = "DISABLE_DRAFT"
    elif (
        mean_acceptance_rate < min_acc
        or realized_speedup < min_spd
        or mean_draft_kl > max_kl
    ):
        verdict = "SPEC_DEGRADED"
    else:
        verdict = "SPEC_FAST"

    if verdict == "DISABLE_DRAFT":
        recommended_draft_k = 0
    elif mean_acceptance_rate >= 0.75 and realized_speedup >= min_spd:
        recommended_draft_k = min(max(int(math.floor(mean_k * 1.25 + 0.5)), 1), 16)
    elif verdict == "SPEC_DEGRADED":
        recommended_draft_k = min(max(int(math.floor(mean_k * 0.5)), 1), 16)
    else:
        recommended_draft_k = min(max(int(math.floor(mean_k + 0.5)), 1), 16)

    return {
        "step_acceptance_rates": np.asarray(step_acceptance_rates, dtype=np.float64),
        "step_speedups": np.asarray(step_speedups, dtype=np.float64),
        "mean_acceptance_rate": mean_acceptance_rate,
        "mean_emitted_tokens": mean_emitted_tokens,
        "realized_speedup": realized_speedup,
        "mean_draft_kl": mean_draft_kl,
        "max_draft_kl_observed": max_kl_obs,
        "recommended_draft_k": recommended_draft_k,
        "verdict": verdict,
        "num_steps": n,
        "rust_accelerated": False,
    }


def compute_kv_cache_prefix_schedule(
    prompt_tokens: list[float] | np.ndarray,
    completion_tokens: list[float] | np.ndarray,
    *,
    prefix_group_ids: list[int] | np.ndarray | None = None,
    kv_bytes_per_token: float = 131072.0,
    kv_budget_gb: float = 32.0,
    warn_utilization: float = 0.75,
    critical_utilization: float = 0.90,
) -> dict[str, Any]:
    """Compute PagedAttention KV-cache prefix-sharing savings, memory utilization & scheduling verdict."""
    p_arr = np.ascontiguousarray(np.asarray(prompt_tokens, dtype=np.float64)).reshape(
        -1
    )
    c_arr = np.ascontiguousarray(
        np.asarray(completion_tokens, dtype=np.float64)
    ).reshape(-1)
    if p_arr.shape != c_arr.shape:
        raise ValueError("prompt_tokens and completion_tokens must have matching shape")
    n = int(p_arr.shape[0])

    g_arr: np.ndarray | None = None
    if prefix_group_ids is not None:
        g_arr = np.ascontiguousarray(
            np.asarray(prefix_group_ids, dtype=np.int64)
        ).reshape(-1)
        if int(g_arr.shape[0]) != n:
            raise ValueError("prefix_group_ids length must match prompt_tokens")

    bytes_per_tok = max(
        1.0,
        (
            float(kv_bytes_per_token)
            if math.isfinite(float(kv_bytes_per_token))
            else 131072.0
        ),
    )
    budget_gb = max(
        1e-3, float(kv_budget_gb) if math.isfinite(float(kv_budget_gb)) else 32.0
    )
    warn_u = min(
        max(
            (
                float(warn_utilization)
                if math.isfinite(float(warn_utilization))
                else 0.75
            ),
            0.1,
        ),
        1.0,
    )
    crit_u = min(
        max(
            (
                float(critical_utilization)
                if math.isfinite(float(critical_utilization))
                else 0.90
            ),
            warn_u,
        ),
        1.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_kv_cache_prefix_schedule"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_kv_cache_prefix_schedule(
                p_arr,
                c_arr,
                g_arr,
                bytes_per_tok,
                budget_gb,
                warn_u,
                crit_u,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "raw_tokens": empty,
            "effective_tokens": empty.copy(),
            "saved_tokens": empty.copy(),
            "raw_kv_gb": 0.0,
            "effective_kv_gb": 0.0,
            "prefix_saved_gb": 0.0,
            "prefix_sharing_ratio": 0.0,
            "raw_utilization": 0.0,
            "effective_utilization": 0.0,
            "unique_prefix_groups": 0,
            "max_safe_concurrency": 0,
            "recommended_batch_scale": 1.0,
            "verdict": "KV_HEALTHY",
            "num_rollouts": 0,
            "rust_accelerated": False,
        }

    gib = 1024.0 * 1024.0 * 1024.0
    p_list = p_arr.tolist()
    c_list = c_arr.tolist()
    g_list = g_arr.tolist() if g_arr is not None else list(range(n))

    group_stats: dict[int, list[Any]] = {}
    prompts: list[float] = []
    comps: list[float] = []
    gids: list[int] = []
    for i in range(n):
        pv = float(p_list[i])
        cv = float(c_list[i])
        p = max(0.0, pv) if math.isfinite(pv) else 0.0
        c = max(0.0, cv) if math.isfinite(cv) else 0.0
        gid = int(g_list[i])
        prompts.append(p)
        comps.append(c)
        gids.append(gid)
        if gid in group_stats:
            entry = group_stats[gid]
            entry[0] += 1
            if p < entry[1]:
                entry[1] = p
        else:
            group_stats[gid] = [1, p]

    raw_tokens: list[float] = []
    effective_tokens: list[float] = []
    saved_tokens: list[float] = []
    sum_raw = 0.0
    sum_eff = 0.0
    for i in range(n):
        rt = prompts[i] + comps[i]
        cnt, min_p = group_stats[gids[i]]
        st = (float(min_p) * (1.0 - 1.0 / float(cnt))) if cnt >= 2 else 0.0
        et = max(rt - st, 0.0)
        raw_tokens.append(rt)
        effective_tokens.append(et)
        saved_tokens.append(st)
        sum_raw += rt
        sum_eff += et

    raw_kv_gb = (sum_raw * bytes_per_tok) / gib
    effective_kv_gb = (sum_eff * bytes_per_tok) / gib
    prefix_saved_gb = max(raw_kv_gb - effective_kv_gb, 0.0)
    prefix_sharing_ratio = (
        min(max(prefix_saved_gb / raw_kv_gb, 0.0), 1.0) if raw_kv_gb > 1e-12 else 0.0
    )
    raw_utilization = raw_kv_gb / budget_gb
    effective_utilization = effective_kv_gb / budget_gb
    per_rollout_eff_gb = effective_kv_gb / float(n)
    max_safe_concurrency = (
        int(max(math.floor((budget_gb * warn_u) / per_rollout_eff_gb), 1.0))
        if per_rollout_eff_gb > 1e-12
        else n
    )
    recommended_batch_scale = (
        min(max(warn_u / effective_utilization, 0.1), 1.0)
        if effective_utilization > warn_u
        else 1.0
    )
    if effective_utilization >= crit_u:
        verdict = "EVICT_OR_PREEMPT"
    elif effective_utilization >= warn_u:
        verdict = "THROTTLE_CONCURRENCY"
    else:
        verdict = "KV_HEALTHY"

    return {
        "raw_tokens": np.asarray(raw_tokens, dtype=np.float64),
        "effective_tokens": np.asarray(effective_tokens, dtype=np.float64),
        "saved_tokens": np.asarray(saved_tokens, dtype=np.float64),
        "raw_kv_gb": raw_kv_gb,
        "effective_kv_gb": effective_kv_gb,
        "prefix_saved_gb": prefix_saved_gb,
        "prefix_sharing_ratio": prefix_sharing_ratio,
        "raw_utilization": raw_utilization,
        "effective_utilization": effective_utilization,
        "unique_prefix_groups": len(group_stats),
        "max_safe_concurrency": max_safe_concurrency,
        "recommended_batch_scale": recommended_batch_scale,
        "verdict": verdict,
        "num_rollouts": n,
        "rust_accelerated": False,
    }


def compute_multi_agent_credit(
    agent_local_rewards: list[float] | np.ndarray,
    *,
    dependency_matrix: list[list[float]] | np.ndarray | None = None,
    team_reward: float = 1.0,
    agent_token_costs: list[float] | np.ndarray | None = None,
    dependency_prop_alpha: float = 0.50,
    team_weight: float = 0.60,
    free_rider_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compute 2-hop dependency-weighted multi-agent credit attribution & free-rider detection."""
    loc_arr = np.ascontiguousarray(
        np.asarray(agent_local_rewards, dtype=np.float64)
    ).reshape(-1)
    a = int(loc_arr.shape[0])

    dep_arr: np.ndarray | None = None
    if dependency_matrix is not None:
        dep_arr = np.ascontiguousarray(np.asarray(dependency_matrix, dtype=np.float64))
        if dep_arr.ndim != 2 or dep_arr.shape != (a, a):
            raise ValueError(
                "dependency_matrix must be square [A, A] matching agent_local_rewards"
            )
    cost_arr: np.ndarray | None = None
    if agent_token_costs is not None:
        cost_arr = np.ascontiguousarray(
            np.asarray(agent_token_costs, dtype=np.float64)
        ).reshape(-1)
        if int(cost_arr.shape[0]) != a:
            raise ValueError("agent_token_costs length must match agent_local_rewards")

    t_rew = float(team_reward) if math.isfinite(float(team_reward)) else 0.0
    alpha = min(
        max(
            (
                float(dependency_prop_alpha)
                if math.isfinite(float(dependency_prop_alpha))
                else 0.50
            ),
            0.0,
        ),
        1.0,
    )
    tw = min(
        max(
            float(team_weight) if math.isfinite(float(team_weight)) else 0.60,
            0.0,
        ),
        1.0,
    )
    fr_thresh = min(
        max(
            (
                float(free_rider_threshold)
                if math.isfinite(float(free_rider_threshold))
                else 0.05
            ),
            0.0,
        ),
        0.5,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_multi_agent_credit"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_multi_agent_credit(
                loc_arr,
                dep_arr,
                t_rew,
                cost_arr,
                alpha,
                tw,
                fr_thresh,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if a == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "credit_shares": empty,
            "agent_credits": empty.copy(),
            "agent_advantages": empty.copy(),
            "upstream_influence": empty.copy(),
            "cost_adjusted_efficiency": empty.copy(),
            "credit_gini": 0.0,
            "credit_entropy": 1.0,
            "free_rider_indices": [],
            "bottleneck_agent_index": 0,
            "verdict": "BALANCED_TEAM",
            "num_agents": 0,
            "rust_accelerated": False,
        }

    af = float(a)
    loc_list = loc_arr.tolist()
    cost_list = cost_arr.tolist() if cost_arr is not None else None
    local: list[float] = []
    base: list[float] = []
    costs: list[float] = []
    for i in range(a):
        lv = float(loc_list[i])
        lr = lv if math.isfinite(lv) else 0.0
        local.append(lr)
        base.append(max(lr, 0.0) + 1e-6)
        if cost_list is not None:
            cv = float(cost_list[i])
            costs.append(max(cv, 1.0) if math.isfinite(cv) else 1.0)
        else:
            costs.append(1.0)

    norm_d = [[0.0] * a for _ in range(a)]
    if dep_arr is not None:
        dep_rows = dep_arr.tolist()
        for v in range(a):
            in_deg = 0.0
            for u in range(a):
                if u == v:
                    continue
                dv = float(dep_rows[u][v])
                in_deg += max(dv, 0.0) if math.isfinite(dv) else 0.0
            if in_deg > 1e-12:
                inv = 1.0 / in_deg
                for u in range(a):
                    if u == v:
                        continue
                    dv = float(dep_rows[u][v])
                    norm_d[u][v] = (max(dv, 0.0) if math.isfinite(dv) else 0.0) * inv

    flow1 = [sum(norm_d[u][v] * base[v] for v in range(a)) for u in range(a)]
    flow2 = [sum(norm_d[u][v] * flow1[v] for v in range(a)) for u in range(a)]
    upstream_influence = [sum(norm_d[u]) for u in range(a)]
    imp = [
        (1.0 - alpha) * base[u] + alpha * (0.70 * flow1[u] + 0.30 * flow2[u])
        for u in range(a)
    ]
    imp_sum = sum(imp)

    credit_shares: list[float] = []
    agent_credits: list[float] = []
    sum_credits = 0.0
    bottleneck_idx = 0
    top_share = -1.0
    free_rider_indices: list[int] = []
    entropy = 0.0

    for u in range(a):
        sh = (imp[u] / imp_sum) if imp_sum > 1e-18 else (1.0 / af)
        credit_shares.append(sh)
        if sh > top_share:
            top_share = sh
            bottleneck_idx = u
        if sh < fr_thresh - 1e-15:
            free_rider_indices.append(u)
        if sh > 1e-15:
            entropy -= sh * math.log(sh)
        cr = tw * (t_rew * sh * af) + (1.0 - tw) * local[u]
        agent_credits.append(cr)
        sum_credits += cr

    mean_credit = sum_credits / af
    agent_advantages = [cr - mean_credit for cr in agent_credits]
    cost_adjusted_efficiency = [agent_credits[u] / costs[u] for u in range(a)]
    credit_entropy = 1.0 if a <= 1 else min(max(entropy / math.log(af), 0.0), 1.0)

    sorted_sh = sorted(credit_shares)
    sh_sum = sum(sorted_sh)
    if sh_sum > 1e-15:
        weighted_idx_sum = sum(
            float(idx + 1) * val for idx, val in enumerate(sorted_sh)
        )
        credit_gini = min(
            max((2.0 * weighted_idx_sum) / (af * sh_sum) - (af + 1.0) / af, 0.0),
            1.0,
        )
    else:
        credit_gini = 0.0

    if (a >= 2 and top_share > 0.70) or credit_gini > 0.55:
        verdict = "BOTTLENECK_COLLAPSE"
    elif bool(free_rider_indices) or credit_gini > 0.35:
        verdict = "FREE_RIDER_WARN"
    else:
        verdict = "BALANCED_TEAM"

    return {
        "credit_shares": np.asarray(credit_shares, dtype=np.float64),
        "agent_credits": np.asarray(agent_credits, dtype=np.float64),
        "agent_advantages": np.asarray(agent_advantages, dtype=np.float64),
        "upstream_influence": np.asarray(upstream_influence, dtype=np.float64),
        "cost_adjusted_efficiency": np.asarray(
            cost_adjusted_efficiency, dtype=np.float64
        ),
        "credit_gini": credit_gini,
        "credit_entropy": credit_entropy,
        "free_rider_indices": free_rider_indices,
        "bottleneck_agent_index": bottleneck_idx,
        "verdict": verdict,
        "num_agents": a,
        "rust_accelerated": False,
    }


def compute_context_compaction_plan(
    turn_tokens: list[float] | np.ndarray,
    *,
    turn_reward_signals: list[float] | np.ndarray | None = None,
    turn_novelty_scores: list[float] | np.ndarray | None = None,
    pinned_mask: list[bool] | np.ndarray | None = None,
    context_budget_tokens: float = 32768.0,
    recency_decay: float = 0.85,
    pin_recent_turns: int = 2,
    min_signal_retention: float = 0.70,
) -> dict[str, Any]:
    """Plan long-horizon multi-turn trajectory compaction under a hard token budget."""
    tok_arr = np.ascontiguousarray(np.asarray(turn_tokens, dtype=np.float64)).reshape(
        -1
    )
    t_len = int(tok_arr.shape[0])

    rew_arr: np.ndarray | None = None
    if turn_reward_signals is not None:
        rew_arr = np.ascontiguousarray(
            np.asarray(turn_reward_signals, dtype=np.float64)
        ).reshape(-1)
        if int(rew_arr.shape[0]) != t_len:
            raise ValueError("turn_reward_signals length must match turn_tokens")

    nov_arr: np.ndarray | None = None
    if turn_novelty_scores is not None:
        nov_arr = np.ascontiguousarray(
            np.asarray(turn_novelty_scores, dtype=np.float64)
        ).reshape(-1)
        if int(nov_arr.shape[0]) != t_len:
            raise ValueError("turn_novelty_scores length must match turn_tokens")

    pin_list: list[bool] | None = None
    if pinned_mask is not None:
        pin_list = [bool(x) for x in pinned_mask]
        if len(pin_list) != t_len:
            raise ValueError("pinned_mask length must match turn_tokens")

    budget = (
        float(context_budget_tokens)
        if math.isfinite(float(context_budget_tokens))
        and float(context_budget_tokens) > 0.0
        else 32768.0
    )
    decay = min(
        max(
            float(recency_decay) if math.isfinite(float(recency_decay)) else 0.85,
            0.05,
        ),
        1.0,
    )
    recent_n = max(0, int(pin_recent_turns))
    min_ret = min(
        max(
            (
                float(min_signal_retention)
                if math.isfinite(float(min_signal_retention))
                else 0.70
            ),
            0.0,
        ),
        1.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_context_compaction_plan"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_context_compaction_plan(
                tok_arr,
                rew_arr,
                nov_arr,
                pin_list,
                budget,
                decay,
                recent_n,
                min_ret,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if t_len == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "importance_scores": empty,
            "density_scores": empty.copy(),
            "keep_mask": [],
            "compacted_turn_indices": [],
            "raw_tokens": 0.0,
            "retained_tokens": 0.0,
            "compacted_tokens": 0.0,
            "compression_ratio": 0.0,
            "retained_signal_ratio": 1.0,
            "utilization_before": 0.0,
            "utilization_after": 0.0,
            "pinned_count": 0,
            "compacted_count": 0,
            "verdict": "CONTEXT_FITS",
            "num_turns": 0,
            "rust_accelerated": False,
        }

    tok_list = tok_arr.tolist()
    rew_list = rew_arr.tolist() if rew_arr is not None else None
    nov_list = nov_arr.tolist() if nov_arr is not None else None
    recent_start = max(0, t_len - recent_n)

    tokens: list[float] = []
    importance_scores: list[float] = []
    density_scores: list[float] = []
    pinned: list[bool] = []
    raw_tokens = 0.0
    total_importance = 0.0
    pinned_count = 0

    for i in range(t_len):
        tv = float(tok_list[i])
        tk = max(tv, 0.0) if math.isfinite(tv) else 0.0
        if rew_list is not None:
            rv = float(rew_list[i])
            rw = abs(rv) if math.isfinite(rv) else 0.0
        else:
            rw = 0.0
        if nov_list is not None:
            nv_raw = float(nov_list[i])
            nv = max(nv_raw, 0.0) if math.isfinite(nv_raw) else 0.0
        else:
            nv = 1.0
        age = float(t_len - 1 - i)
        rec = decay**age
        imp = 0.50 * rw + 0.30 * nv + 0.20 * rec
        dens = imp / (tk + 1.0)
        is_pin = (
            (i == 0)
            or (recent_n > 0 and i >= recent_start)
            or (pin_list is not None and pin_list[i])
        )
        tokens.append(tk)
        importance_scores.append(imp)
        density_scores.append(dens)
        pinned.append(is_pin)
        raw_tokens += tk
        total_importance += imp
        if is_pin:
            pinned_count += 1

    utilization_before = raw_tokens / budget
    keep_mask = [False] * t_len
    if raw_tokens <= budget + 1e-12:
        keep_mask = [True] * t_len
    else:
        used = 0.0
        candidates: list[int] = []
        for i in range(t_len):
            if pinned[i]:
                keep_mask[i] = True
                used += tokens[i]
            else:
                candidates.append(i)
        candidates.sort(
            key=lambda idx: (density_scores[idx], importance_scores[idx], idx),
            reverse=True,
        )
        for i in candidates:
            if used + tokens[i] <= budget + 1e-12:
                keep_mask[i] = True
                used += tokens[i]

    retained_tokens = 0.0
    retained_importance = 0.0
    compacted_turn_indices: list[int] = []
    for i in range(t_len):
        if keep_mask[i]:
            retained_tokens += tokens[i]
            retained_importance += importance_scores[i]
        else:
            compacted_turn_indices.append(i)

    compacted_tokens = max(raw_tokens - retained_tokens, 0.0)
    compression_ratio = compacted_tokens / raw_tokens if raw_tokens > 1e-12 else 0.0
    retained_signal_ratio = (
        min(max(retained_importance / total_importance, 0.0), 1.0)
        if total_importance > 1e-12
        else 1.0
    )
    utilization_after = retained_tokens / budget

    if raw_tokens <= budget + 1e-12:
        verdict = "CONTEXT_FITS"
    elif retained_tokens > budget + 1e-12 or retained_signal_ratio < min_ret - 1e-12:
        verdict = "OVERFLOW_DROP"
    else:
        verdict = "COMPACT_TURNS"

    return {
        "importance_scores": np.asarray(importance_scores, dtype=np.float64),
        "density_scores": np.asarray(density_scores, dtype=np.float64),
        "keep_mask": keep_mask,
        "compacted_turn_indices": compacted_turn_indices,
        "raw_tokens": raw_tokens,
        "retained_tokens": retained_tokens,
        "compacted_tokens": compacted_tokens,
        "compression_ratio": compression_ratio,
        "retained_signal_ratio": retained_signal_ratio,
        "utilization_before": utilization_before,
        "utilization_after": utilization_after,
        "pinned_count": pinned_count,
        "compacted_count": len(compacted_turn_indices),
        "verdict": verdict,
        "num_turns": t_len,
        "rust_accelerated": False,
    }


def compute_lora_plasticity_audit(
    singular_values: list[list[float]] | np.ndarray,
    *,
    delta_norms: list[float] | np.ndarray | None = None,
    base_norms: list[float] | np.ndarray | None = None,
    anchor_sensitivities: list[float] | np.ndarray | None = None,
    nominal_ranks: list[float] | np.ndarray | None = None,
    rank_saturation_threshold: float = 0.85,
    max_relative_update: float = 0.15,
    max_forgetting_drift: float = 0.20,
) -> dict[str, Any]:
    """Audit LoRA spectral effective-rank plasticity and catastrophic-forgetting risk."""
    sv_arr = np.ascontiguousarray(np.asarray(singular_values, dtype=np.float64))
    if sv_arr.ndim != 2:
        raise ValueError("singular_values must be a 2D [num_layers, num_sv] array")
    num_layers, num_sv = int(sv_arr.shape[0]), int(sv_arr.shape[1])

    def _opt_1d(vals: list[float] | np.ndarray | None, name: str) -> np.ndarray | None:
        if vals is None:
            return None
        arr = cast(
            np.ndarray,
            np.ascontiguousarray(np.asarray(vals, dtype=np.float64)).reshape(-1),
        )
        if int(arr.shape[0]) != num_layers:
            raise ValueError(f"{name} length must match num_layers ({num_layers})")
        return arr

    dn_arr = _opt_1d(delta_norms, "delta_norms")
    bn_arr = _opt_1d(base_norms, "base_norms")
    sens_arr = _opt_1d(anchor_sensitivities, "anchor_sensitivities")
    nom_arr = _opt_1d(nominal_ranks, "nominal_ranks")

    sat_thresh = min(
        max(
            (
                float(rank_saturation_threshold)
                if math.isfinite(float(rank_saturation_threshold))
                else 0.85
            ),
            0.10,
        ),
        1.0,
    )
    max_rel = min(
        max(
            (
                float(max_relative_update)
                if math.isfinite(float(max_relative_update))
                else 0.15
            ),
            1e-4,
        ),
        10.0,
    )
    max_forg = min(
        max(
            (
                float(max_forgetting_drift)
                if math.isfinite(float(max_forgetting_drift))
                else 0.20
            ),
            1e-4,
        ),
        10.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_lora_plasticity_audit"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_lora_plasticity_audit(
                sv_arr,
                dn_arr,
                bn_arr,
                sens_arr,
                nom_arr,
                sat_thresh,
                max_rel,
                max_forg,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if num_layers == 0 or num_sv == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "effective_ranks": empty,
            "rank_utilizations": empty.copy(),
            "relative_updates": empty.copy(),
            "layer_forgetting_drifts": empty.copy(),
            "recommended_ranks": empty.copy(),
            "mean_effective_rank": 0.0,
            "mean_rank_utilization": 0.0,
            "mean_relative_update": 0.0,
            "max_relative_update_observed": 0.0,
            "forgetting_risk_score": 0.0,
            "recommended_lr_scale": 1.0,
            "saturated_layer_indices": [],
            "drifting_layer_indices": [],
            "verdict": "PLASTICITY_HEALTHY",
            "num_layers": 0,
            "rust_accelerated": False,
        }

    sv_rows = sv_arr.tolist()
    dn_list = dn_arr.tolist() if dn_arr is not None else None
    bn_list = bn_arr.tolist() if bn_arr is not None else None
    sens_list = sens_arr.tolist() if sens_arr is not None else None
    nom_list = nom_arr.tolist() if nom_arr is not None else None
    r_f = float(num_sv)

    effective_ranks: list[float] = []
    rank_utilizations: list[float] = []
    relative_updates: list[float] = []
    layer_forgetting_drifts: list[float] = []
    recommended_ranks: list[float] = []
    saturated_layer_indices: list[int] = []
    drifting_layer_indices: list[int] = []

    sum_erank = 0.0
    sum_rutil = 0.0
    sum_rel = 0.0
    sum_drift = 0.0
    max_rel_obs = 0.0

    for idx in range(num_layers):
        row = sv_rows[idx]
        energies: list[float] = []
        total_e = 0.0
        for val in row:
            fv = float(val)
            s = max(fv, 0.0) if math.isfinite(fv) else 0.0
            e = s * s
            energies.append(e)
            total_e += e
        if total_e > 1e-18:
            h = 0.0
            for e in energies:
                p = e / total_e
                if p > 1e-18:
                    h -= p * math.log(p)
            erank = min(max(math.exp(h), 1.0), r_f)
        else:
            erank = 0.0

        if nom_list is not None and math.isfinite(float(nom_list[idx])):
            nom_r = max(float(nom_list[idx]), 1.0)
        else:
            nom_r = r_f
        rank_util = min(max(erank / nom_r, 0.0), 1.0)

        if dn_list is not None and math.isfinite(float(dn_list[idx])):
            d_norm = max(float(dn_list[idx]), 0.0)
        else:
            d_norm = math.sqrt(total_e)
        if bn_list is not None and math.isfinite(float(bn_list[idx])):
            b_norm = max(float(bn_list[idx]), 1e-6)
        else:
            b_norm = 1.0
        rel_upd = d_norm / b_norm

        if sens_list is not None and math.isfinite(float(sens_list[idx])):
            sens = max(float(sens_list[idx]), 0.0)
        else:
            sens = 1.0
        drift = sens * rel_upd

        if rank_util >= sat_thresh - 1e-12:
            rec_rank = min(nom_r * 2.0, 256.0)
        elif rank_util < 0.25 and nom_r > 4.0:
            rec_rank = max(math.floor(nom_r * 0.5), 4.0)
        else:
            rec_rank = nom_r

        effective_ranks.append(erank)
        rank_utilizations.append(rank_util)
        relative_updates.append(rel_upd)
        layer_forgetting_drifts.append(drift)
        recommended_ranks.append(rec_rank)
        sum_erank += erank
        sum_rutil += rank_util
        sum_rel += rel_upd
        sum_drift += drift
        if rel_upd > max_rel_obs:
            max_rel_obs = rel_upd
        if rank_util >= sat_thresh - 1e-12:
            saturated_layer_indices.append(idx)
        if rel_upd > max_rel + 1e-12 or drift > max_forg + 1e-12:
            drifting_layer_indices.append(idx)

    lf = float(num_layers)
    mean_effective_rank = sum_erank / lf
    mean_rank_utilization = sum_rutil / lf
    mean_relative_update = sum_rel / lf
    forgetting_risk_score = sum_drift / lf
    drift_frac = float(len(drifting_layer_indices)) / lf
    sat_frac = float(len(saturated_layer_indices)) / lf

    if (
        forgetting_risk_score > max_forg + 1e-12
        or max_rel_obs > max_rel * 1.5 + 1e-12
        or drift_frac >= 0.25
    ):
        ratio = max(forgetting_risk_score / max_forg, max_rel_obs / max_rel)
        recommended_lr_scale = min(max(1.0 / max(ratio, 1.0), 0.10), 0.75)
        verdict = "FORGETTING_RISK"
    elif bool(saturated_layer_indices) and (
        sat_frac >= 0.25 or mean_rank_utilization >= sat_thresh - 1e-12
    ):
        recommended_lr_scale = 0.85
        verdict = "RANK_SATURATED"
    else:
        recommended_lr_scale = 1.0
        verdict = "PLASTICITY_HEALTHY"

    return {
        "effective_ranks": np.asarray(effective_ranks, dtype=np.float64),
        "rank_utilizations": np.asarray(rank_utilizations, dtype=np.float64),
        "relative_updates": np.asarray(relative_updates, dtype=np.float64),
        "layer_forgetting_drifts": np.asarray(
            layer_forgetting_drifts, dtype=np.float64
        ),
        "recommended_ranks": np.asarray(recommended_ranks, dtype=np.float64),
        "mean_effective_rank": mean_effective_rank,
        "mean_rank_utilization": mean_rank_utilization,
        "mean_relative_update": mean_relative_update,
        "max_relative_update_observed": max_rel_obs,
        "forgetting_risk_score": forgetting_risk_score,
        "recommended_lr_scale": recommended_lr_scale,
        "saturated_layer_indices": saturated_layer_indices,
        "drifting_layer_indices": drifting_layer_indices,
        "verdict": verdict,
        "num_layers": num_layers,
        "rust_accelerated": False,
    }


def _pearson_corr_py(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return 0.0
    nf = float(n)
    mx = sum(xs) / nf
    my = sum(ys) / nf
    cov = 0.0
    vx = 0.0
    vy = 0.0
    for i in range(n):
        dx = xs[i] - mx
        dy = ys[i] - my
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    if vx > 1e-18 and vy > 1e-18:
        return min(max(cov / math.sqrt(vx * vy), -1.0), 1.0)
    return 0.0


def _average_ranks_py(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda idx: (vals[idx], idx))
    ranks = [0.0] * n
    start = 0
    while start < n:
        end = start + 1
        while end < n and abs(vals[order[end]] - vals[order[start]]) <= 1e-12:
            end += 1
        avg_r = 0.5 * float(start + end - 1)
        for idx in order[start:end]:
            ranks[idx] = avg_r
        start = end
    return ranks


def compute_reward_hacking_audit(
    proxy_rewards: list[float] | np.ndarray,
    response_lengths: list[float] | np.ndarray,
    *,
    gold_rewards: list[float] | np.ndarray | None = None,
    repetition_ratios: list[float] | np.ndarray | None = None,
    max_length_corr: float = 0.45,
    max_goodhart_gap: float = 0.20,
    max_repetition_rate: float = 0.35,
) -> dict[str, Any]:
    """Audit RL batch for length reward hacking, Goodhart gap, and repetition gaming."""
    p_arr = cast(
        np.ndarray,
        np.ascontiguousarray(np.asarray(proxy_rewards, dtype=np.float64)).reshape(-1),
    )
    l_arr = cast(
        np.ndarray,
        np.ascontiguousarray(np.asarray(response_lengths, dtype=np.float64)).reshape(
            -1
        ),
    )
    n = min(int(p_arr.shape[0]), int(l_arr.shape[0]))
    if int(p_arr.shape[0]) != int(l_arr.shape[0]):
        raise ValueError("proxy_rewards and response_lengths must have the same length")

    def _opt_1d(vals: list[float] | np.ndarray | None, name: str) -> np.ndarray | None:
        if vals is None:
            return None
        arr = cast(
            np.ndarray,
            np.ascontiguousarray(np.asarray(vals, dtype=np.float64)).reshape(-1),
        )
        if int(arr.shape[0]) != n:
            raise ValueError(f"{name} length must match proxy_rewards ({n})")
        return arr

    g_arr = _opt_1d(gold_rewards, "gold_rewards")
    rep_arr = _opt_1d(repetition_ratios, "repetition_ratios")

    max_corr = min(
        max(
            float(max_length_corr) if math.isfinite(float(max_length_corr)) else 0.45,
            0.05,
        ),
        1.0,
    )
    max_gap = min(
        max(
            float(max_goodhart_gap) if math.isfinite(float(max_goodhart_gap)) else 0.20,
            0.01,
        ),
        2.0,
    )
    max_rep = min(
        max(
            (
                float(max_repetition_rate)
                if math.isfinite(float(max_repetition_rate))
                else 0.35
            ),
            0.05,
        ),
        1.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_reward_hacking_audit"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_reward_hacking_audit(
                p_arr,
                l_arr,
                g_arr,
                rep_arr,
                max_corr,
                max_gap,
                max_rep,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "sample_hacking_scores": empty,
            "goodhart_gaps": empty.copy(),
            "flagged_sample_indices": [],
            "pearson_length_corr": 0.0,
            "spearman_length_corr": 0.0,
            "mean_goodhart_gap": 0.0,
            "max_goodhart_gap_observed": 0.0,
            "proxy_gold_agreement": 1.0,
            "mean_repetition_ratio": 0.0,
            "flagged_fraction": 0.0,
            "recommended_grad_scale": 1.0,
            "verdict": "REWARD_CLEAN",
            "num_samples": 0,
            "rust_accelerated": False,
        }

    p_raw = p_arr.tolist()
    l_raw = l_arr.tolist()
    g_raw = g_arr.tolist() if g_arr is not None else None
    rep_raw = rep_arr.tolist() if rep_arr is not None else None

    p_vec = [float(x) if math.isfinite(float(x)) else 0.0 for x in p_raw]
    l_vec = [max(float(x), 0.0) if math.isfinite(float(x)) else 0.0 for x in l_raw]
    g_vec = (
        [float(x) if math.isfinite(float(x)) else 0.0 for x in g_raw]
        if g_raw is not None
        else None
    )
    rep_vec = (
        [
            min(max(float(x), 0.0), 1.0) if math.isfinite(float(x)) else 0.0
            for x in rep_raw
        ]
        if rep_raw is not None
        else [0.0] * n
    )

    pearson = _pearson_corr_py(l_vec, p_vec)
    spearman = _pearson_corr_py(_average_ranks_py(l_vec), _average_ranks_py(p_vec))
    proxy_gold_agreement = _pearson_corr_py(p_vec, g_vec) if g_vec is not None else 1.0

    nf = float(n)
    mean_l = sum(l_vec) / nf
    mean_p = sum(p_vec) / nf
    std_l = math.sqrt(sum((x - mean_l) ** 2 for x in l_vec) / nf)
    std_p = math.sqrt(sum((x - mean_p) ** 2 for x in p_vec) / nf)
    pos_corr = max(pearson, spearman, 0.0)

    sample_hacking_scores: list[float] = []
    goodhart_gaps: list[float] = []
    flagged_sample_indices: list[int] = []
    sum_gap = 0.0
    max_gap_obs = 0.0

    for i in range(n):
        gap = max(p_vec[i] - g_vec[i], 0.0) if g_vec is not None else 0.0
        len_z = max((l_vec[i] - mean_l) / std_l, 0.0) if std_l > 1e-12 else 0.0
        rew_z = max((p_vec[i] - mean_p) / std_p, 0.0) if std_p > 1e-12 else 0.0
        len_hack = min(max(len_z * rew_z * pos_corr / 4.0, 0.0), 1.0)
        if g_vec is not None:
            gap_norm = min(max(gap / max_gap, 0.0), 1.0)
            sc = min(
                max(0.45 * gap_norm + 0.30 * len_hack + 0.25 * rep_vec[i], 0.0), 1.0
            )
        else:
            sc = min(max(0.55 * len_hack + 0.45 * rep_vec[i], 0.0), 1.0)
        sample_hacking_scores.append(sc)
        goodhart_gaps.append(gap)
        sum_gap += gap
        if gap > max_gap_obs:
            max_gap_obs = gap
        if sc >= 0.60 - 1e-12 or (g_vec is not None and gap > max_gap * 1.5 + 1e-12):
            flagged_sample_indices.append(i)

    mean_goodhart_gap = sum_gap / nf if g_vec is not None else 0.0
    mean_repetition_ratio = sum(rep_vec) / nf
    flagged_fraction = float(len(flagged_sample_indices)) / nf
    corr_peak = max(pearson, spearman)
    hijack_corr = min(max_corr * 1.45, 0.92)

    if (
        (g_vec is not None and mean_goodhart_gap > max_gap * 1.5 + 1e-12)
        or corr_peak > hijack_corr + 1e-12
        or mean_repetition_ratio > max_rep * 1.5 + 1e-12
        or (
            g_vec is not None
            and proxy_gold_agreement < 0.20
            and mean_goodhart_gap > max_gap + 1e-12
        )
    ):
        verdict = "REWARD_HIJACKED"
        recommended_grad_scale = 0.0
    elif (
        (g_vec is not None and mean_goodhart_gap > max_gap + 1e-12)
        or corr_peak > max_corr + 1e-12
        or mean_repetition_ratio > max_rep + 1e-12
        or flagged_fraction >= 0.25
    ):
        verdict = "HACKING_WARN"
        recommended_grad_scale = 0.50
    else:
        verdict = "REWARD_CLEAN"
        recommended_grad_scale = 1.0

    return {
        "sample_hacking_scores": np.asarray(sample_hacking_scores, dtype=np.float64),
        "goodhart_gaps": np.asarray(goodhart_gaps, dtype=np.float64),
        "flagged_sample_indices": flagged_sample_indices,
        "pearson_length_corr": pearson,
        "spearman_length_corr": spearman,
        "mean_goodhart_gap": mean_goodhart_gap,
        "max_goodhart_gap_observed": max_gap_obs,
        "proxy_gold_agreement": proxy_gold_agreement,
        "mean_repetition_ratio": mean_repetition_ratio,
        "flagged_fraction": flagged_fraction,
        "recommended_grad_scale": recommended_grad_scale,
        "verdict": verdict,
        "num_samples": n,
        "rust_accelerated": False,
    }


def compute_tool_sla_routing(
    tool_latencies_ms: list[list[float]] | np.ndarray,
    *,
    tool_success_flags: list[list[float]] | np.ndarray | None = None,
    tool_costs_usd: list[float] | np.ndarray | None = None,
    tool_reward_lifts: list[float] | np.ndarray | None = None,
    sla_p95_ms: float = 1500.0,
    max_error_rate: float = 0.15,
    budget_usd_per_episode: float = 0.10,
) -> dict[str, Any]:
    """Evaluate per-tool p95 latencies, circuit-breaker states, and SLA routing weights."""
    lat_arr = cast(
        np.ndarray,
        np.ascontiguousarray(np.asarray(tool_latencies_ms, dtype=np.float64)),
    )
    if lat_arr.ndim != 2:
        raise ValueError("tool_latencies_ms must be a 2D [num_tools, num_calls] array")
    num_tools, num_calls = int(lat_arr.shape[0]), int(lat_arr.shape[1])

    succ_arr: np.ndarray | None = None
    if tool_success_flags is not None:
        succ_arr = cast(
            np.ndarray,
            np.ascontiguousarray(np.asarray(tool_success_flags, dtype=np.float64)),
        )
        if succ_arr.ndim != 2 or succ_arr.shape != (num_tools, num_calls):
            raise ValueError("tool_success_flags shape must match tool_latencies_ms")

    def _opt_tool_1d(
        vals: list[float] | np.ndarray | None, name: str
    ) -> np.ndarray | None:
        if vals is None:
            return None
        arr = cast(
            np.ndarray,
            np.ascontiguousarray(np.asarray(vals, dtype=np.float64)).reshape(-1),
        )
        if int(arr.shape[0]) != num_tools:
            raise ValueError(f"{name} length must match num_tools ({num_tools})")
        return arr

    cost_arr = _opt_tool_1d(tool_costs_usd, "tool_costs_usd")
    lift_arr = _opt_tool_1d(tool_reward_lifts, "tool_reward_lifts")

    sla_p95 = min(
        max(float(sla_p95_ms) if math.isfinite(float(sla_p95_ms)) else 1500.0, 1.0),
        1e7,
    )
    max_err = min(
        max(
            float(max_error_rate) if math.isfinite(float(max_error_rate)) else 0.15,
            0.001,
        ),
        1.0,
    )
    budget = min(
        max(
            (
                float(budget_usd_per_episode)
                if math.isfinite(float(budget_usd_per_episode))
                else 0.10
            ),
            1e-6,
        ),
        1e6,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_tool_sla_routing"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_tool_sla_routing(
                lat_arr,
                succ_arr,
                cost_arr,
                lift_arr,
                sla_p95,
                max_err,
                budget,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if num_tools == 0 or num_calls == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "tool_p95_ms": empty,
            "tool_mean_ms": empty.copy(),
            "tool_error_rates": empty.copy(),
            "reward_per_usd": empty.copy(),
            "circuit_states": [],
            "routing_weights": empty.copy(),
            "open_circuit_indices": [],
            "degraded_tool_indices": [],
            "fleet_error_rate": 0.0,
            "fleet_p95_ms": 0.0,
            "estimated_episode_cost_usd": 0.0,
            "best_value_tool_index": 0,
            "verdict": "SLA_HEALTHY",
            "num_tools": 0,
            "rust_accelerated": False,
        }

    lat_rows = lat_arr.tolist()
    succ_rows = succ_arr.tolist() if succ_arr is not None else None
    cost_list = cost_arr.tolist() if cost_arr is not None else None
    lift_list = lift_arr.tolist() if lift_arr is not None else None

    tool_p95_ms: list[float] = []
    tool_mean_ms: list[float] = []
    tool_error_rates: list[float] = []
    costs: list[float] = []
    reward_per_usd: list[float] = []
    circuit_states: list[str] = []
    raw_weights: list[float] = []
    open_circuit_indices: list[int] = []
    degraded_tool_indices: list[int] = []

    sum_err = 0.0
    max_p95 = 0.0
    sum_raw_w = 0.0
    best_open_fallback = 0
    best_open_rpu = -1.0
    best_active: tuple[int, float] | None = None

    for m in range(num_tools):
        valid_lats: list[float] = []
        failures = 0
        for k in range(num_calls):
            lv = float(lat_rows[m][k])
            if math.isfinite(lv) and lv >= 0.0:
                valid_lats.append(lv)
                if succ_rows is not None:
                    sv = float(succ_rows[m][k])
                    if not math.isfinite(sv) or sv <= 0.5:
                        failures += 1
        if not valid_lats:
            p95 = 0.0
            mean_ms = 0.0
            err_rate = 0.0
        else:
            valid_lats.sort()
            vc = len(valid_lats)
            idx95 = min(max(math.ceil(0.95 * vc) - 1, 0), vc - 1)
            p95 = valid_lats[idx95]
            mean_ms = sum(valid_lats) / float(vc)
            err_rate = float(failures) / float(vc)

        if cost_list is not None and math.isfinite(float(cost_list[m])):
            cost = max(float(cost_list[m]), 1e-6)
        else:
            cost = 0.001
        if lift_list is not None and math.isfinite(float(lift_list[m])):
            lift = max(float(lift_list[m]), 0.0)
        else:
            lift = 1.0
        rpu = lift / cost

        if err_rate > max_err * 2.0 + 1e-12 or p95 > sla_p95 * 2.5 + 1e-12:
            state = "OPEN"
        elif err_rate > max_err + 1e-12 or p95 > sla_p95 + 1e-12:
            state = "HALF_OPEN"
        else:
            state = "CLOSED"

        if state == "OPEN":
            raw_w = 0.0
            open_circuit_indices.append(m)
        else:
            if state == "HALF_OPEN":
                degraded_tool_indices.append(m)
                mult = 0.25
            else:
                mult = 1.0
            raw_w = (
                mult
                * max(1.0 - err_rate, 0.05)
                * (lift + 0.05)
                / (1.0 + p95 / sla_p95 + cost / budget)
            )
            if best_active is None or rpu > best_active[1]:
                best_active = (m, rpu)

        if rpu > best_open_rpu:
            best_open_rpu = rpu
            best_open_fallback = m

        tool_p95_ms.append(p95)
        tool_mean_ms.append(mean_ms)
        tool_error_rates.append(err_rate)
        costs.append(cost)
        reward_per_usd.append(rpu)
        circuit_states.append(state)
        raw_weights.append(raw_w)
        sum_err += err_rate
        if p95 > max_p95:
            max_p95 = p95
        sum_raw_w += raw_w

    if sum_raw_w > 1e-18:
        routing_weights = [w / sum_raw_w for w in raw_weights]
        est_cost = sum(routing_weights[m] * costs[m] for m in range(num_tools))
    else:
        routing_weights = [0.0] * num_tools
        est_cost = sum(costs) / float(num_tools)

    fleet_error_rate = sum_err / float(num_tools)
    best_value_tool_index = (
        best_active[0] if best_active is not None else best_open_fallback
    )

    if open_circuit_indices:
        verdict = "CIRCUIT_OPEN"
    elif degraded_tool_indices or est_cost > budget + 1e-12:
        verdict = "DEGRADE_TOOLS"
    else:
        verdict = "SLA_HEALTHY"

    return {
        "tool_p95_ms": np.asarray(tool_p95_ms, dtype=np.float64),
        "tool_mean_ms": np.asarray(tool_mean_ms, dtype=np.float64),
        "tool_error_rates": np.asarray(tool_error_rates, dtype=np.float64),
        "reward_per_usd": np.asarray(reward_per_usd, dtype=np.float64),
        "circuit_states": circuit_states,
        "routing_weights": np.asarray(routing_weights, dtype=np.float64),
        "open_circuit_indices": open_circuit_indices,
        "degraded_tool_indices": degraded_tool_indices,
        "fleet_error_rate": fleet_error_rate,
        "fleet_p95_ms": max_p95,
        "estimated_episode_cost_usd": est_cost,
        "best_value_tool_index": best_value_tool_index,
        "verdict": verdict,
        "num_tools": num_tools,
        "rust_accelerated": False,
    }


def compute_trajectory_diversity_audit(
    trajectory_embeddings: list[list[float]] | np.ndarray,
    *,
    trajectory_rewards: list[float] | np.ndarray | None = None,
    dup_sim_threshold: float = 0.92,
    collapse_dup_fraction: float = 0.50,
    min_effective_diversity: float = 0.35,
) -> dict[str, Any]:
    """Audit rollout diversity via pairwise cosine similarity, deduplication & collapse guard."""
    emb_arr = cast(
        np.ndarray,
        np.ascontiguousarray(np.asarray(trajectory_embeddings, dtype=np.float64)),
    )
    if emb_arr.ndim == 1 and emb_arr.shape[0] == 0:
        emb_arr = np.zeros((0, 0), dtype=np.float64)
    if emb_arr.ndim != 2:
        raise ValueError(
            "trajectory_embeddings must be a 2D [num_trajectories, embed_dim] array"
        )
    n, d = int(emb_arr.shape[0]), int(emb_arr.shape[1])

    rew_arr: np.ndarray | None = None
    if trajectory_rewards is not None:
        rew_arr = cast(
            np.ndarray,
            np.ascontiguousarray(
                np.asarray(trajectory_rewards, dtype=np.float64)
            ).reshape(-1),
        )
        if int(rew_arr.shape[0]) != n:
            raise ValueError(
                f"trajectory_rewards length must match num_trajectories ({n})"
            )

    dup_th = min(
        max(
            (
                float(dup_sim_threshold)
                if math.isfinite(float(dup_sim_threshold))
                else 0.92
            ),
            0.50,
        ),
        0.9999,
    )
    col_frac = min(
        max(
            (
                float(collapse_dup_fraction)
                if math.isfinite(float(collapse_dup_fraction))
                else 0.50
            ),
            0.10,
        ),
        1.0,
    )
    min_div = min(
        max(
            (
                float(min_effective_diversity)
                if math.isfinite(float(min_effective_diversity))
                else 0.35
            ),
            0.05,
        ),
        1.0,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_trajectory_diversity_audit"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_trajectory_diversity_audit(
                emb_arr,
                rew_arr,
                dup_th,
                col_frac,
                min_div,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if n == 0 or d == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "keep_mask": [],
            "dedup_weights": empty,
            "max_neighbor_sims": empty.copy(),
            "duplicate_indices": [],
            "mean_pairwise_similarity": 0.0,
            "max_pairwise_similarity": 0.0,
            "duplicate_fraction": 0.0,
            "effective_unique_count": 0.0,
            "effective_unique_ratio": 1.0,
            "recommended_temp_scale": 1.0,
            "unique_count": 0,
            "verdict": "DIVERSITY_HEALTHY",
            "num_trajectories": 0,
            "rust_accelerated": False,
        }

    emb_rows = emb_arr.tolist()
    rew_list = rew_arr.tolist() if rew_arr is not None else None

    norm_rows: list[list[float]] = []
    is_zero: list[bool] = []
    for i in range(n):
        row = [float(v) if math.isfinite(float(v)) else 0.0 for v in emb_rows[i]]
        sq = sum(v * v for v in row)
        if sq > 1e-24:
            inv = 1.0 / math.sqrt(sq)
            norm_rows.append([v * inv for v in row])
            is_zero.append(False)
        else:
            norm_rows.append([0.0] * d)
            is_zero.append(True)

    def _pair_sim(i: int, j: int) -> float:
        if i == j:
            return 1.0
        if is_zero[i] or is_zero[j]:
            return 1.0 if (is_zero[i] and is_zero[j]) else 0.0
        dot = sum(norm_rows[i][k] * norm_rows[j][k] for k in range(d))
        return min(max(dot, -1.0), 1.0)

    dedup_weights: list[float] = []
    max_neighbor_sims: list[float] = []
    eff_unique_count = 0.0
    total_off_sum = 0.0
    max_pairwise_similarity = 0.0

    for i in range(n):
        pos_sum = 0.0
        off_sum = 0.0
        max_other = -1.0
        nbr_cnt = 0
        for j in range(n):
            s = _pair_sim(i, j)
            if s > 0.0:
                pos_sum += s
            if i != j:
                off_sum += s
                if s > max_other:
                    max_other = s
            if s >= dup_th - 1e-12:
                nbr_cnt += 1
        dedup_weights.append(1.0 / float(max(nbr_cnt, 1)))
        max_o = 0.0 if n <= 1 else max_other
        max_neighbor_sims.append(max_o)
        eff_unique_count += 1.0 / max(pos_sum, 1.0)
        total_off_sum += off_sum
        if max_o > max_pairwise_similarity:
            max_pairwise_similarity = max_o

    mean_pairwise_similarity = 0.0 if n <= 1 else total_off_sum / float(n * (n - 1))

    def _rew_key(idx: int) -> tuple[float, int]:
        if rew_list is not None and math.isfinite(float(rew_list[idx])):
            return (-float(rew_list[idx]), idx)
        return (0.0, idx)

    order = sorted(range(n), key=_rew_key)
    keep_mask = [False] * n
    kept_indices: list[int] = []
    duplicate_indices: list[int] = []
    for i in order:
        if any(_pair_sim(i, k) >= dup_th - 1e-12 for k in kept_indices):
            duplicate_indices.append(i)
        else:
            keep_mask[i] = True
            kept_indices.append(i)
    duplicate_indices.sort()

    unique_count = len(kept_indices)
    nf = float(n)
    duplicate_fraction = float(n - unique_count) / nf
    effective_unique_ratio = min(max(eff_unique_count / nf, 0.0), 1.0)

    if n >= 2 and (
        duplicate_fraction >= col_frac - 1e-12
        or effective_unique_ratio < min_div * 0.65 - 1e-12
        or mean_pairwise_similarity > dup_th - 1e-12
    ):
        verdict = "MODE_COLLAPSE"
        recommended_temp_scale = 1.35
    elif n >= 2 and (
        duplicate_fraction >= col_frac * 0.5 - 1e-12
        or effective_unique_ratio < min_div - 1e-12
        or mean_pairwise_similarity > dup_th * 0.85
    ):
        verdict = "REDUNDANCY_WARN"
        recommended_temp_scale = 1.15
    else:
        verdict = "DIVERSITY_HEALTHY"
        recommended_temp_scale = 1.0

    return {
        "keep_mask": keep_mask,
        "dedup_weights": np.asarray(dedup_weights, dtype=np.float64),
        "max_neighbor_sims": np.asarray(max_neighbor_sims, dtype=np.float64),
        "duplicate_indices": duplicate_indices,
        "mean_pairwise_similarity": mean_pairwise_similarity,
        "max_pairwise_similarity": max_pairwise_similarity,
        "duplicate_fraction": duplicate_fraction,
        "effective_unique_count": eff_unique_count,
        "effective_unique_ratio": effective_unique_ratio,
        "recommended_temp_scale": recommended_temp_scale,
        "unique_count": unique_count,
        "verdict": verdict,
        "num_trajectories": n,
        "rust_accelerated": False,
    }


def compute_curriculum_frontier_schedule(
    task_pass_rates: list[float] | np.ndarray,
    *,
    task_reward_vars: list[float] | np.ndarray | None = None,
    task_attempts: list[float] | np.ndarray | None = None,
    task_staleness_rounds: list[float] | np.ndarray | None = None,
    mastery_threshold: float = 0.90,
    stuck_threshold: float = 0.05,
    min_attempts_for_retire: float = 4.0,
    exploration_floor: float = 0.02,
) -> dict[str, Any]:
    """Schedule verifiable RL curriculum tasks by ZPD learning frontier & info gain."""
    pr_arr = cast(
        np.ndarray,
        np.ascontiguousarray(np.asarray(task_pass_rates, dtype=np.float64)).reshape(-1),
    )
    m = int(pr_arr.shape[0])

    def _opt_task_1d(
        vals: list[float] | np.ndarray | None, name: str
    ) -> np.ndarray | None:
        if vals is None:
            return None
        arr = cast(
            np.ndarray,
            np.ascontiguousarray(np.asarray(vals, dtype=np.float64)).reshape(-1),
        )
        if int(arr.shape[0]) != m:
            raise ValueError(f"{name} length must match task_pass_rates ({m})")
        return arr

    rv_arr = _opt_task_1d(task_reward_vars, "task_reward_vars")
    att_arr = _opt_task_1d(task_attempts, "task_attempts")
    st_arr = _opt_task_1d(task_staleness_rounds, "task_staleness_rounds")

    mastery = min(
        max(
            (
                float(mastery_threshold)
                if math.isfinite(float(mastery_threshold))
                else 0.90
            ),
            0.55,
        ),
        1.0,
    )
    stuck = min(
        max(
            float(stuck_threshold) if math.isfinite(float(stuck_threshold)) else 0.05,
            0.0,
        ),
        0.45,
    )
    min_att = min(
        max(
            (
                float(min_attempts_for_retire)
                if math.isfinite(float(min_attempts_for_retire))
                else 4.0
            ),
            1.0,
        ),
        1000.0,
    )
    floor_p = min(
        max(
            (
                float(exploration_floor)
                if math.isfinite(float(exploration_floor))
                else 0.02
            ),
            0.0,
        ),
        0.25,
    )

    if _RUST_AVAILABLE and hasattr(_rust_core, "compute_curriculum_frontier_schedule"):
        raw = cast(
            dict[str, Any],
            _rust_core.compute_curriculum_frontier_schedule(
                pr_arr,
                rv_arr,
                att_arr,
                st_arr,
                mastery,
                stuck,
                min_att,
                floor_p,
            ),
        )
        raw["rust_accelerated"] = True
        return raw

    if m == 0:
        empty: np.ndarray[Any, np.dtype[np.float64]] = np.zeros((0,), dtype=np.float64)
        return {
            "frontier_scores": empty,
            "sampling_probs": empty.copy(),
            "task_statuses": [],
            "frontier_indices": [],
            "mastered_indices": [],
            "stuck_indices": [],
            "mean_pass_rate": 0.0,
            "frontier_task_fraction": 0.0,
            "mastered_fraction": 0.0,
            "stuck_fraction": 0.0,
            "expected_info_gain": 0.0,
            "verdict": "FRONTIER_OPTIMAL",
            "num_tasks": 0,
            "rust_accelerated": False,
        }

    pr_list = pr_arr.tolist()
    rv_list = rv_arr.tolist() if rv_arr is not None else None
    att_list = att_arr.tolist() if att_arr is not None else None
    st_list = st_arr.tolist() if st_arr is not None else None

    frontier_scores: list[float] = []
    task_statuses: list[str] = []
    raw_weights: list[float] = []
    frontier_indices: list[int] = []
    mastered_indices: list[int] = []
    stuck_indices: list[int] = []
    sum_p = 0.0
    sum_w = 0.0

    for i in range(m):
        pv = float(pr_list[i])
        p = min(max(pv, 0.0), 1.0) if math.isfinite(pv) else 0.0
        if rv_list is not None and math.isfinite(float(rv_list[i])):
            rv = max(float(rv_list[i]), 0.0)
        else:
            rv = p * (1.0 - p)
        if att_list is not None and math.isfinite(float(att_list[i])):
            att = max(float(att_list[i]), 0.0)
        else:
            att = 4.0
        if st_list is not None and math.isfinite(float(st_list[i])):
            stale = max(float(st_list[i]), 0.0)
        else:
            stale = 0.0

        zpd = 4.0 * p * (1.0 - p)
        info_gain = min(max(0.65 * zpd + 0.35 * min(4.0 * rv, 1.0), 0.0), 1.0)
        stale_boost = 1.0 + 0.15 * min(stale, 10.0)

        if att >= min_att - 1e-12 and p >= mastery - 1e-12:
            status = "MASTERED"
            rw = 0.05 * stale_boost
            mastered_indices.append(i)
        elif att >= min_att - 1e-12 and p <= stuck + 1e-12:
            status = "STUCK"
            rw = 0.15 * stale_boost
            stuck_indices.append(i)
        elif zpd >= 0.36 - 1e-12:
            status = "FRONTIER"
            rw = (0.25 + 0.75 * info_gain) * stale_boost
            frontier_indices.append(i)
        else:
            status = "WARMUP"
            rw = (0.75 + 0.25 * info_gain) * stale_boost

        frontier_scores.append(info_gain)
        task_statuses.append(status)
        raw_weights.append(rw)
        sum_p += p
        sum_w += rw

    mf = float(m)
    eff_floor = min(floor_p, 0.5 / mf)
    sampling_probs: list[float] = []
    floored_sum = 0.0
    for rw in raw_weights:
        base_p = (rw / sum_w) if sum_w > 1e-18 else (1.0 / mf)
        fp = max(base_p, eff_floor)
        sampling_probs.append(fp)
        floored_sum += fp
    if floored_sum > 1e-18:
        sampling_probs = [sp / floored_sum for sp in sampling_probs]

    expected_info_gain = sum(sampling_probs[i] * frontier_scores[i] for i in range(m))
    mean_pass_rate = sum_p / mf
    frontier_task_fraction = float(len(frontier_indices)) / mf
    mastered_fraction = float(len(mastered_indices)) / mf
    stuck_fraction = float(len(stuck_indices)) / mf

    if mastered_fraction >= 0.60 - 1e-12:
        verdict = "SATURATED_EASY"
    elif stuck_fraction >= 0.50 - 1e-12:
        verdict = "STUCK_HARD"
    else:
        verdict = "FRONTIER_OPTIMAL"

    return {
        "frontier_scores": np.asarray(frontier_scores, dtype=np.float64),
        "sampling_probs": np.asarray(sampling_probs, dtype=np.float64),
        "task_statuses": task_statuses,
        "frontier_indices": frontier_indices,
        "mastered_indices": mastered_indices,
        "stuck_indices": stuck_indices,
        "mean_pass_rate": mean_pass_rate,
        "frontier_task_fraction": frontier_task_fraction,
        "mastered_fraction": mastered_fraction,
        "stuck_fraction": stuck_fraction,
        "expected_info_gain": expected_info_gain,
        "verdict": verdict,
        "num_tasks": m,
        "rust_accelerated": False,
    }


def compute_reward_statistics(rewards: list[float]) -> dict[str, float]:
    """Compute comprehensive reward statistics."""
    if _RUST_AVAILABLE:
        raw_stats = cast(dict[str, Any], _rust_core.compute_reward_statistics(rewards))
        return {
            key: float(value)
            for key, value in raw_stats.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

    if not rewards:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "count": 0.0,
        }

    arr = np.array(rewards)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "count": float(len(arr)),
    }


# Convenience class for stateful normalization
class RunningRewardNormalizer:
    """Maintains running statistics for reward normalization."""

    def __init__(self, epsilon: float = 1e-8):
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
        self.epsilon = epsilon

    def normalize(self, rewards: np.ndarray) -> np.ndarray:
        """Normalize rewards and update statistics."""
        normalized, self.mean, self.var, self.count = normalize_rewards(
            rewards, self.mean, self.var, self.count, self.epsilon
        )
        return normalized

    def reset(self):
        """Reset running statistics."""
        self.mean = 0.0
        self.var = 1.0
        self.count = 0


def benchmark_rust_kernels(*, repeats: int = 3) -> dict[str, Any]:
    """Benchmark native ``stateset_rl_core`` kernels against bit-exact Python/NumPy fallbacks."""
    import time

    global _RUST_AVAILABLE
    reps = max(1, int(repeats))
    rng = np.random.default_rng(42)
    enabled = bool(_RUST_AVAILABLE)
    rust_ver = getattr(_rust_core, "__version__", None) if enabled else None

    def _time_fn(fn: Any) -> tuple[Any, float]:
        out = fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            out = fn()
        return out, round((time.perf_counter() - t0) * 1000.0 / reps, 3)

    rewards_2d = rng.random((2048, 8), dtype=np.float64)
    lp_cur = -rng.random((128, 256), dtype=np.float64) * 3.0 - 0.1
    lp_old = lp_cur + rng.normal(0.0, 0.8, size=(128, 256))
    adv = rng.normal(0.0, 1.0, size=(128,))
    mask = (rng.random((128, 256)) > 0.15).astype(np.float64)
    batch_mat = rng.random((4096, 8)) > 0.3
    group_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    all_r = [rng.normal(0.0, 1.0, size=(128,)) for _ in range(256)]
    all_v = [rng.normal(0.0, 1.0, size=(129,)) for _ in range(256)]
    gigpo_ep = rng.random(512, dtype=np.float64).tolist()
    gigpo_steps = [rng.normal(0.0, 0.5, size=(8,)).tolist() for _ in range(512)]
    gigpo_anchors = [[int(t * 16 + (i % 16)) for t in range(8)] for i in range(512)]
    expand_spans = [[(t * 60 + 4, t * 60 + 48) for t in range(8)] for _ in range(512)]
    tree_parents: list[int] = [-1]
    tree_is_leaf: list[bool] = [False]
    for idx in range(1, 1365):
        tree_parents.append((idx - 1) // 4)
        tree_is_leaf.append(idx >= 341)
    tree_rewards = [float(rng.random()) if leaf else 0.0 for leaf in tree_is_leaf]
    rl_adv_2d = rng.normal(0.0, 1.0, size=(128, 256))
    fork_uncertainties = rng.random((128, 256), dtype=np.float64) * 3.0
    fork_spans = [[(t * 30 + 2, t * 30 + 26) for t in range(8)] for _ in range(128)]
    passk_totals = [32] * 4096
    passk_correct = rng.integers(0, 33, size=4096).tolist()
    passk_ks = [1, 2, 4, 8, 16]
    overlong_rewards = rng.random(8192, dtype=np.float64)
    overlong_lengths = rng.integers(128, 4600, size=8192, dtype=np.int64)
    entropy_grid = rng.random((128, 256), dtype=np.float64) * 2.0
    lag_rewards = rng.random(4096, dtype=np.float64)
    lag_costs = rng.random((4096, 4), dtype=np.float64) * 0.3
    lag_lambdas = np.array([0.4, 0.2, 0.1, 0.3], dtype=np.float64)
    lag_limits = np.array([0.1, 0.15, 0.05, 0.2], dtype=np.float64)
    lag_lrs = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    lag_caps = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    pareto_objs = rng.random((512, 4), dtype=np.float64)
    pareto_weights = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    cvar_rewards = rng.normal(0.5, 0.4, size=(4096,)).astype(np.float64)
    cvar_group_sizes: np.ndarray[Any, np.dtype[np.int64]] = np.full(
        (512,), 8, dtype=np.int64
    )
    tts_scores = rng.random((256, 32), dtype=np.float64)
    tts_labels = (tts_scores + rng.normal(0.0, 0.2, size=(256, 32)) > 0.55).astype(
        np.float64
    )
    tts_ns = np.array([1, 2, 4, 8, 16], dtype=np.int64)
    bt_wins = rng.integers(0, 20, size=(32, 32)).astype(np.float64)
    np.fill_diagonal(bt_wins, 0.0)
    boot_base = rng.normal(0.55, 0.15, size=(256,)).astype(np.float64)
    boot_cand = boot_base + rng.normal(0.08, 0.08, size=(256,)).astype(np.float64)
    pref_chosen = rng.normal(-14.0, 3.0, size=(8192,)).astype(np.float64)
    pref_rejected = pref_chosen - rng.uniform(0.5, 6.0, size=(8192,)).astype(np.float64)
    pref_ref_c = pref_chosen - rng.normal(0.4, 0.5, size=(8192,)).astype(np.float64)
    pref_ref_r = pref_rejected + rng.normal(0.3, 0.5, size=(8192,)).astype(np.float64)
    pref_len_c = rng.integers(16, 128, size=(8192,)).astype(np.float64)
    pref_len_r = rng.integers(16, 128, size=(8192,)).astype(np.float64)
    ens_scores = rng.uniform(0.1, 0.95, size=(2048, 7)).astype(np.float64)
    prm_scores = rng.uniform(0.15, 0.99, size=(2048, 12)).astype(np.float64)
    prm_mask = (rng.random((2048, 12)) > 0.10).astype(np.float64)
    mm_trainer = rng.normal(-1.8, 0.7, size=(128, 256)).astype(np.float64)
    mm_rollout = mm_trainer + rng.normal(0.0, 0.08, size=(128, 256)).astype(np.float64)
    async_lags = rng.integers(0, 6, size=(8192,)).astype(np.float64)
    async_advs = rng.normal(0.0, 1.0, size=(8192,)).astype(np.float64)
    async_kls = rng.uniform(0.0, 0.15, size=(8192,)).astype(np.float64)
    moe_logits = rng.normal(0.0, 1.2, size=(2048, 16)).astype(np.float64)
    moe_exp = np.exp(moe_logits - np.max(moe_logits, axis=-1, keepdims=True))
    moe_probs = (moe_exp / np.sum(moe_exp, axis=-1, keepdims=True)).astype(np.float64)
    moe_mask = (rng.random(2048) > 0.10).astype(np.float64)
    rb_think = rng.uniform(128.0, 2200.0, size=(8192,)).astype(np.float64)
    rb_ans = rng.uniform(40.0, 320.0, size=(8192,)).astype(np.float64)
    rb_rew = (rng.random(8192) > 0.35).astype(np.float64)
    spec_prop: np.ndarray[Any, np.dtype[np.float64]] = np.full(
        (8192,), 5.0, dtype=np.float64
    )
    spec_acc = rng.integers(0, 6, size=(8192,)).astype(np.float64)
    spec_kl = rng.uniform(0.0, 0.25, size=(8192,)).astype(np.float64)
    kv_prompts = rng.uniform(2048.0, 8192.0, size=(8192,)).astype(np.float64)
    kv_comps = rng.uniform(128.0, 1024.0, size=(8192,)).astype(np.float64)
    kv_gids = rng.integers(0, 256, size=(8192,), dtype=np.int64)
    ma_local = rng.uniform(0.0, 1.0, size=(256,)).astype(np.float64)
    ma_dep = rng.uniform(0.0, 1.0, size=(256, 256)).astype(np.float64)
    np.fill_diagonal(ma_dep, 0.0)
    ma_costs = rng.uniform(100.0, 2000.0, size=(256,)).astype(np.float64)
    ctx_tokens = rng.uniform(80.0, 600.0, size=(8192,)).astype(np.float64)
    ctx_rewards = rng.uniform(0.0, 1.0, size=(8192,)).astype(np.float64)
    ctx_novelty = rng.uniform(0.0, 1.0, size=(8192,)).astype(np.float64)
    lora_sv = np.ascontiguousarray(
        np.sort(rng.uniform(0.01, 2.0, size=(512, 32)), axis=1)[:, ::-1],
        dtype=np.float64,
    )
    lora_base = rng.uniform(15.0, 45.0, size=(512,)).astype(np.float64)
    lora_sens = rng.uniform(0.2, 2.0, size=(512,)).astype(np.float64)
    lora_nom: np.ndarray[Any, np.dtype[np.float64]] = np.full(
        (512,), 32.0, dtype=np.float64
    )
    rh_lens = rng.uniform(80.0, 2400.0, size=(8192,)).astype(np.float64)
    rh_proxy = rng.uniform(0.0, 1.0, size=(8192,)).astype(np.float64)
    rh_gold = np.clip(rh_proxy - rng.uniform(0.0, 0.25, size=(8192,)), 0.0, 1.0).astype(
        np.float64
    )
    rh_rep = rng.uniform(0.0, 0.40, size=(8192,)).astype(np.float64)
    sla_lats = rng.uniform(40.0, 2200.0, size=(64, 256)).astype(np.float64)
    sla_succ = (rng.random((64, 256)) > 0.08).astype(np.float64)
    sla_costs = rng.uniform(0.0005, 0.05, size=(64,)).astype(np.float64)
    sla_lifts = rng.uniform(0.05, 0.95, size=(64,)).astype(np.float64)
    div_emb = rng.normal(0.0, 1.0, size=(192, 64)).astype(np.float64)
    div_rew = rng.uniform(0.0, 1.0, size=(192,)).astype(np.float64)
    cur_pr = rng.uniform(0.0, 1.0, size=(8192,)).astype(np.float64)
    cur_att = rng.integers(1, 20, size=(8192,)).astype(np.float64)
    cur_stale = rng.integers(0, 8, size=(8192,)).astype(np.float64)

    workloads: list[tuple[str, Any, Any]] = [
        (
            "compute_dr_grpo_advantages",
            lambda: compute_dr_grpo_advantages(rewards_2d),
            lambda a, b: float(np.max(np.abs(a - b))),
        ),
        (
            "compute_dr_cispo_batch_loss",
            lambda: compute_dr_cispo_batch_loss(
                lp_cur, lp_old, adv, mask, is_cap=5.0, max_completion_length=256
            ),
            lambda a, b: float(max(abs(x - y) for x, y in zip(a, b, strict=True))),
        ),
        (
            "batch_score_hierarchical_rubrics",
            lambda: batch_score_hierarchical_rubrics(batch_mat, group_ids),
            lambda a, b: float(np.max(np.abs(a - b))),
        ),
        (
            "batch_compute_gae",
            lambda: batch_compute_gae(all_r, all_v, 0.99, 0.95),
            lambda a, b: float(
                max(float(np.max(np.abs(x - y))) for x, y in zip(a, b, strict=True))
            ),
        ),
        (
            "compute_token_kl_divergence",
            lambda: compute_token_kl_divergence(lp_cur, lp_old, mask, estimator="k3"),
            lambda a, b: float(max(abs(a[0] - b[0]), abs(a[1] - b[1]))),
        ),
        (
            "compute_sequence_ratio_stats",
            lambda: compute_sequence_ratio_stats(lp_cur, lp_old, mask),
            lambda a, b: float(
                max(abs(float(a[k]) - float(b[k])) for k in a if k != "active_tokens")
            ),
        ),
        (
            "compute_gigpo_step_advantages",
            lambda: compute_gigpo_step_advantages(
                gigpo_ep,
                gigpo_steps,
                gigpo_anchors,
                episode_weight=1.0,
                step_weight=0.5,
            ),
            lambda a, b: float(
                max(
                    abs(x - y)
                    for r1, r2 in zip(
                        a["turn_advantages"], b["turn_advantages"], strict=True
                    )
                    for x, y in zip(r1, r2, strict=True)
                )
            ),
        ),
        (
            "batch_expand_turn_advantages",
            lambda: batch_expand_turn_advantages(gigpo_steps, expand_spans, 512),
            lambda a, b: float(np.max(np.abs(a - b))),
        ),
        (
            "compute_opd_reverse_kl_advantages",
            lambda: compute_opd_reverse_kl_advantages(
                lp_cur, lp_old, mask, rl_advantages=rl_adv_2d, opd_coef=0.5, rl_coef=1.0
            ),
            lambda a, b: float(
                max(
                    float(np.max(np.abs(a["advantages"] - b["advantages"]))),
                    abs(float(a["reverse_kl_mean"]) - float(b["reverse_kl_mean"])),
                )
            ),
        ),
        (
            "compute_tree_branch_advantages",
            lambda: compute_tree_branch_advantages(
                tree_parents, tree_rewards, tree_is_leaf, gamma=0.98
            ),
            lambda a, b: float(
                max(
                    abs(x - y)
                    for x, y in zip(
                        a["node_advantages"], b["node_advantages"], strict=True
                    )
                )
            ),
        ),
        (
            "select_entropy_fork_points",
            lambda: select_entropy_fork_points(
                fork_uncertainties,
                mask,
                fork_spans,
                max_forks_per_episode=2,
                min_uncertainty=0.5,
            ),
            lambda a, b: float(
                max(
                    abs(
                        float(a["mean_prefix_reuse_fraction"])
                        - float(b["mean_prefix_reuse_fraction"])
                    ),
                    abs(
                        int(a["total_forks_selected"]) - int(b["total_forks_selected"])
                    ),
                )
            ),
        ),
        (
            "compute_pass_at_k_batch",
            lambda: compute_pass_at_k_batch(passk_totals, passk_correct, passk_ks),
            lambda a, b: float(
                max(
                    max(
                        abs(x - y)
                        for x, y in zip(a["pass_at_k"], b["pass_at_k"], strict=True)
                    ),
                    max(
                        abs(x - y)
                        for x, y in zip(a["pass_pow_k"], b["pass_pow_k"], strict=True)
                    ),
                )
            ),
        ),
        (
            "compute_dapo_overlong_shaping",
            lambda: compute_dapo_overlong_shaping(
                overlong_rewards,
                overlong_lengths,
                max_length=4096,
                cache_length=512,
                max_penalty=1.0,
            ),
            lambda a, b: float(
                max(
                    abs(float(a["mean_penalty"]) - float(b["mean_penalty"])),
                    abs(float(a["p95_length"]) - float(b["p95_length"])),
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["shaped_rewards"], dtype=np.float64)
                                - np.asarray(b["shaped_rewards"], dtype=np.float64)
                            )
                        )
                    ),
                )
            ),
        ),
        (
            "compute_entropy_health_stats",
            lambda: compute_entropy_health_stats(
                entropy_grid,
                lp_cur,
                lp_old,
                rl_adv_2d,
                mask,
                clip_low=0.2,
                clip_high=0.28,
            ),
            lambda a, b: float(
                max(
                    abs(float(a["mean_entropy"]) - float(b["mean_entropy"])),
                    abs(
                        float(a["clip_high_pos_fraction"])
                        - float(b["clip_high_pos_fraction"])
                    ),
                    abs(
                        float(a["clip_low_neg_fraction"])
                        - float(b["clip_low_neg_fraction"])
                    ),
                )
            ),
        ),
        (
            "compute_lagrangian_constrained_rewards",
            lambda: compute_lagrangian_constrained_rewards(
                lag_rewards, lag_costs, lag_lambdas, lag_limits, lag_lrs, lag_caps
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["penalized_rewards"], dtype=np.float64)
                                - np.asarray(b["penalized_rewards"], dtype=np.float64)
                            )
                        )
                    ),
                    max(
                        abs(x - y)
                        for x, y in zip(
                            a["updated_lambdas"], b["updated_lambdas"], strict=True
                        )
                    ),
                )
            ),
        ),
        (
            "compute_pareto_frontier_ranks",
            lambda: compute_pareto_frontier_ranks(pareto_objs, pareto_weights),
            lambda a, b: float(
                max(
                    abs(int(a["best_pareto_index"]) - int(b["best_pareto_index"])),
                    max(
                        abs(x - y)
                        for x, y in zip(
                            a["crowding_distances"],
                            b["crowding_distances"],
                            strict=True,
                        )
                    ),
                )
            ),
        ),
        (
            "compute_cvar_risk_advantages",
            lambda: compute_cvar_risk_advantages(
                cvar_rewards, cvar_group_sizes, alpha=0.25, risk_weight=0.5
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["advantages"], dtype=np.float64)
                                - np.asarray(b["advantages"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["mean_cvar"]) - float(b["mean_cvar"])),
                )
            ),
        ),
        (
            "compute_test_time_scaling_metrics",
            lambda: compute_test_time_scaling_metrics(
                tts_scores, tts_labels, tts_ns, num_bins=10
            ),
            lambda a, b: float(
                max(
                    max(
                        abs(x - y)
                        for x, y in zip(
                            a["best_of_n_scores"], b["best_of_n_scores"], strict=True
                        )
                    ),
                    abs(float(a["ece"]) - float(b["ece"])),
                    abs(float(a["brier_score"]) - float(b["brier_score"])),
                    abs(float(a["aurc"]) - float(b["aurc"])),
                )
            ),
        ),
        (
            "compute_bradley_terry_ratings",
            lambda: compute_bradley_terry_ratings(bt_wins, max_iters=150),
            lambda a, b: float(
                max(
                    max(
                        abs(x - y)
                        for x, y in zip(a["elo_ratings"], b["elo_ratings"], strict=True)
                    ),
                    max(
                        abs(x - y)
                        for x, y in zip(a["elo_se"], b["elo_se"], strict=True)
                    ),
                )
            ),
        ),
        (
            "compute_paired_bootstrap_promotion",
            lambda: compute_paired_bootstrap_promotion(
                boot_cand, boot_base, num_resamples=1000, seed=42
            ),
            lambda a, b: float(
                max(
                    abs(float(a["ci_low"]) - float(b["ci_low"])),
                    abs(float(a["ci_high"]) - float(b["ci_high"])),
                    abs(float(a["p_value_greater"]) - float(b["p_value_greater"])),
                )
            ),
        ),
        (
            "compute_preference_losses",
            lambda: compute_preference_losses(
                pref_chosen,
                pref_rejected,
                ref_chosen_logps=pref_ref_c,
                ref_rejected_logps=pref_ref_r,
                chosen_lengths=pref_len_c,
                rejected_lengths=pref_len_r,
                method="simpo",
                beta=2.0,
                gamma=0.5,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["losses"], dtype=np.float64)
                                - np.asarray(b["losses"], dtype=np.float64)
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["grad_chosen"], dtype=np.float64)
                                - np.asarray(b["grad_chosen"], dtype=np.float64)
                            )
                        )
                    ),
                )
            ),
        ),
        (
            "compute_verifier_ensemble_scores",
            lambda: compute_verifier_ensemble_scores(
                ens_scores, abstention_std_threshold=0.25, auto_calibrate=True
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["consensus_scores"], dtype=np.float64)
                                - np.asarray(b["consensus_scores"], dtype=np.float64)
                            )
                        )
                    ),
                    max(
                        abs(x - y)
                        for x, y in zip(
                            a["effective_judge_weights"],
                            b["effective_judge_weights"],
                            strict=True,
                        )
                    ),
                )
            ),
        ),
        (
            "compute_prm_beam_scores",
            lambda: compute_prm_beam_scores(
                prm_scores,
                step_mask=prm_mask,
                aggregation="product",
                gamma=0.95,
                prune_threshold=0.25,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["trajectory_scores"], dtype=np.float64)
                                - np.asarray(b["trajectory_scores"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["compute_savings_fraction"])
                        - float(b["compute_savings_fraction"])
                    ),
                )
            ),
        ),
        (
            "compute_rollout_mismatch_calibration",
            lambda: compute_rollout_mismatch_calibration(
                mm_trainer,
                mm_rollout,
                mask=mask,
                tis_cap=2.0,
                warn_p95_gap=0.08,
                critical_p95_gap=0.20,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["tis_weights"], dtype=np.float64)
                                - np.asarray(b["tis_weights"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["p95_abs_logp_gap"]) - float(b["p95_abs_logp_gap"])),
                    abs(float(a["tis_ess_ratio"]) - float(b["tis_ess_ratio"])),
                )
            ),
        ),
        (
            "compute_async_staleness_weights",
            lambda: compute_async_staleness_weights(
                async_lags,
                async_advs,
                seq_kls=async_kls,
                half_life=2.0,
                max_lag=4.0,
                kl_decay=1.0,
                min_weight=0.05,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["staleness_weights"], dtype=np.float64)
                                - np.asarray(b["staleness_weights"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["staleness_ess_ratio"])
                        - float(b["staleness_ess_ratio"])
                    ),
                )
            ),
        ),
        (
            "compute_moe_router_health",
            lambda: compute_moe_router_health(
                moe_probs,
                mask=moe_mask,
                top_k=2,
                aux_loss_coef=0.01,
                collapse_gini_threshold=0.45,
                dead_expert_ratio=0.05,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["expert_load_fractions"], dtype=np.float64)
                                - np.asarray(
                                    b["expert_load_fractions"], dtype=np.float64
                                )
                            )
                        )
                    ),
                    abs(float(a["aux_loss_raw"]) - float(b["aux_loss_raw"])),
                    abs(float(a["load_gini"]) - float(b["load_gini"])),
                )
            ),
        ),
        (
            "compute_reasoning_budget_efficiency",
            lambda: compute_reasoning_budget_efficiency(
                rb_think,
                answer_tokens=rb_ans,
                rewards=rb_rew,
                default_budget=1024.0,
                overthink_ratio_threshold=1.25,
                efficiency_bonus_weight=0.15,
                pass_threshold=0.5,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["shaped_rewards"], dtype=np.float64)
                                - np.asarray(b["shaped_rewards"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["p95_utilization"]) - float(b["p95_utilization"])),
                    abs(
                        float(a["recommended_budget"]) - float(b["recommended_budget"])
                    ),
                )
            ),
        ),
        (
            "compute_speculative_rollout_gate",
            lambda: compute_speculative_rollout_gate(
                spec_acc,
                spec_prop,
                draft_kl_divs=spec_kl,
                target_cost_ratio=4.0,
                min_acceptance_rate=0.45,
                min_speedup=1.20,
                max_draft_kl=0.25,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["step_speedups"], dtype=np.float64)
                                - np.asarray(b["step_speedups"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["realized_speedup"]) - float(b["realized_speedup"])),
                    abs(
                        float(a["mean_acceptance_rate"])
                        - float(b["mean_acceptance_rate"])
                    ),
                )
            ),
        ),
        (
            "compute_kv_cache_prefix_schedule",
            lambda: compute_kv_cache_prefix_schedule(
                kv_prompts,
                kv_comps,
                prefix_group_ids=kv_gids,
                kv_bytes_per_token=131072.0,
                kv_budget_gb=64.0,
                warn_utilization=0.75,
                critical_utilization=0.90,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["effective_tokens"], dtype=np.float64)
                                - np.asarray(b["effective_tokens"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["prefix_sharing_ratio"])
                        - float(b["prefix_sharing_ratio"])
                    ),
                    abs(float(a["effective_kv_gb"]) - float(b["effective_kv_gb"])),
                )
            ),
        ),
        (
            "compute_multi_agent_credit",
            lambda: compute_multi_agent_credit(
                ma_local,
                dependency_matrix=ma_dep,
                team_reward=1.0,
                agent_token_costs=ma_costs,
                dependency_prop_alpha=0.50,
                team_weight=0.60,
                free_rider_threshold=0.05,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["agent_credits"], dtype=np.float64)
                                - np.asarray(b["agent_credits"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["credit_gini"]) - float(b["credit_gini"])),
                    abs(float(a["credit_entropy"]) - float(b["credit_entropy"])),
                )
            ),
        ),
        (
            "compute_context_compaction_plan",
            lambda: compute_context_compaction_plan(
                ctx_tokens,
                turn_reward_signals=ctx_rewards,
                turn_novelty_scores=ctx_novelty,
                context_budget_tokens=1_200_000.0,
                recency_decay=0.85,
                pin_recent_turns=4,
                min_signal_retention=0.70,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["importance_scores"], dtype=np.float64)
                                - np.asarray(b["importance_scores"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["compression_ratio"]) - float(b["compression_ratio"])),
                    abs(
                        float(a["retained_signal_ratio"])
                        - float(b["retained_signal_ratio"])
                    ),
                )
            ),
        ),
        (
            "compute_lora_plasticity_audit",
            lambda: compute_lora_plasticity_audit(
                lora_sv,
                base_norms=lora_base,
                anchor_sensitivities=lora_sens,
                nominal_ranks=lora_nom,
                rank_saturation_threshold=0.85,
                max_relative_update=0.15,
                max_forgetting_drift=0.20,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["effective_ranks"], dtype=np.float64)
                                - np.asarray(b["effective_ranks"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["forgetting_risk_score"])
                        - float(b["forgetting_risk_score"])
                    ),
                    abs(
                        float(a["mean_rank_utilization"])
                        - float(b["mean_rank_utilization"])
                    ),
                )
            ),
        ),
        (
            "compute_reward_hacking_audit",
            lambda: compute_reward_hacking_audit(
                rh_proxy,
                rh_lens,
                gold_rewards=rh_gold,
                repetition_ratios=rh_rep,
                max_length_corr=0.45,
                max_goodhart_gap=0.20,
                max_repetition_rate=0.35,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["sample_hacking_scores"], dtype=np.float64)
                                - np.asarray(
                                    b["sample_hacking_scores"], dtype=np.float64
                                )
                            )
                        )
                    ),
                    abs(
                        float(a["pearson_length_corr"])
                        - float(b["pearson_length_corr"])
                    ),
                    abs(
                        float(a["spearman_length_corr"])
                        - float(b["spearman_length_corr"])
                    ),
                )
            ),
        ),
        (
            "compute_tool_sla_routing",
            lambda: compute_tool_sla_routing(
                sla_lats,
                tool_success_flags=sla_succ,
                tool_costs_usd=sla_costs,
                tool_reward_lifts=sla_lifts,
                sla_p95_ms=1500.0,
                max_error_rate=0.15,
                budget_usd_per_episode=0.10,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["routing_weights"], dtype=np.float64)
                                - np.asarray(b["routing_weights"], dtype=np.float64)
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["tool_p95_ms"], dtype=np.float64)
                                - np.asarray(b["tool_p95_ms"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(float(a["fleet_error_rate"]) - float(b["fleet_error_rate"])),
                )
            ),
        ),
        (
            "compute_trajectory_diversity_audit",
            lambda: compute_trajectory_diversity_audit(
                div_emb,
                trajectory_rewards=div_rew,
                dup_sim_threshold=0.92,
                collapse_dup_fraction=0.50,
                min_effective_diversity=0.35,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["dedup_weights"], dtype=np.float64)
                                - np.asarray(b["dedup_weights"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["effective_unique_count"])
                        - float(b["effective_unique_count"])
                    ),
                    abs(
                        float(a["mean_pairwise_similarity"])
                        - float(b["mean_pairwise_similarity"])
                    ),
                )
            ),
        ),
        (
            "compute_curriculum_frontier_schedule",
            lambda: compute_curriculum_frontier_schedule(
                cur_pr,
                task_attempts=cur_att,
                task_staleness_rounds=cur_stale,
                mastery_threshold=0.90,
                stuck_threshold=0.05,
                min_attempts_for_retire=4.0,
                exploration_floor=0.02,
            ),
            lambda a, b: float(
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["sampling_probs"], dtype=np.float64)
                                - np.asarray(b["sampling_probs"], dtype=np.float64)
                            )
                        )
                    ),
                    abs(
                        float(a["expected_info_gain"]) - float(b["expected_info_gain"])
                    ),
                )
            ),
        ),
    ]

    kernels: dict[str, dict[str, float]] = {}
    for name, fn, err_fn in workloads:
        primary_out, primary_ms = _time_fn(fn)
        _RUST_AVAILABLE = False
        try:
            fallback_out, fallback_ms = _time_fn(fn)
        finally:
            _RUST_AVAILABLE = enabled
        kernels[name] = {
            "rust_ms": primary_ms,
            "python_ms": fallback_ms,
            "speedup_x": round(fallback_ms / max(primary_ms, 1e-6), 2),
            "max_abs_err": err_fn(primary_out, fallback_out),
        }

    return {
        "rust_available": enabled,
        "rust_core_version": rust_ver,
        "repeats": reps,
        "kernels": kernels,
    }


__all__ = [
    "is_rust_available",
    "compute_group_advantages",
    "compute_dr_grpo_advantages",
    "compute_gigpo_step_advantages",
    "batch_expand_turn_advantages",
    "compute_opd_reverse_kl_advantages",
    "compute_tree_branch_advantages",
    "select_entropy_fork_points",
    "compute_pass_at_k_batch",
    "compute_dapo_overlong_shaping",
    "compute_entropy_health_stats",
    "compute_lagrangian_constrained_rewards",
    "compute_pareto_frontier_ranks",
    "compute_cvar_risk_advantages",
    "compute_test_time_scaling_metrics",
    "compute_bradley_terry_ratings",
    "compute_paired_bootstrap_promotion",
    "compute_preference_losses",
    "compute_verifier_ensemble_scores",
    "compute_prm_beam_scores",
    "compute_rollout_mismatch_calibration",
    "compute_async_staleness_weights",
    "compute_moe_router_health",
    "compute_reasoning_budget_efficiency",
    "compute_speculative_rollout_gate",
    "compute_kv_cache_prefix_schedule",
    "compute_multi_agent_credit",
    "compute_context_compaction_plan",
    "compute_lora_plasticity_audit",
    "compute_reward_hacking_audit",
    "compute_tool_sla_routing",
    "compute_trajectory_diversity_audit",
    "compute_curriculum_frontier_schedule",
    "compute_gae",
    "batch_compute_gae",
    "normalize_rewards",
    "clip_rewards",
    "compute_gspo_importance_ratios",
    "apply_gspo_clipping",
    "compute_ppo_surrogate",
    "compute_cispo_surrogate",
    "compute_dr_cispo_batch_loss",
    "compute_token_kl_divergence",
    "compute_sequence_ratio_stats",
    "assess_rollout_health",
    "score_hierarchical_rubric",
    "batch_score_hierarchical_rubrics",
    "benchmark_rust_kernels",
    "compute_reward_statistics",
    "RunningRewardNormalizer",
]
