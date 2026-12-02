"""DAPO dynamic sampling, verified positive replay, soft overlong shaping & entropy watchdog.

All public helpers avoid eager ``torch`` imports and delegate batch kernels to
``stateset_agents.core.rust_accelerator`` (``stateset_rl_core`` v0.6.0) with
bit-exact Python/NumPy fallbacks.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OverlongShapingConfig:
    """Configuration for DAPO Soft Overlong Punishment (Yu et al., 2025).

    Disabled by default (``max_length=0`` or ``max_penalty=0.0``) so rubric
    grading invariants (``length_penalty == 0.0``) remain completely unchanged
    unless explicitly enabled for long-horizon RLVR/DAPO length budgeting.
    """

    max_length: int = 0
    cache_length: int = 0
    max_penalty: float = 0.0

    def __post_init__(self) -> None:
        if int(self.max_length) < 0:
            raise ValueError("max_length must be >= 0")
        if int(self.cache_length) < 0:
            raise ValueError("cache_length must be >= 0")
        if int(self.max_length) > 0 and int(self.cache_length) > int(self.max_length):
            raise ValueError("cache_length must be <= max_length when max_length > 0")
        if float(self.max_penalty) < 0.0 or not math.isfinite(float(self.max_penalty)):
            raise ValueError("max_penalty must be finite and >= 0.0")

    @property
    def enabled(self) -> bool:
        return int(self.max_length) > 0 and float(self.max_penalty) > 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_dapo_overlong_shaping(
    base_rewards: Sequence[float] | np.ndarray,
    response_lengths: Sequence[int] | np.ndarray,
    *,
    max_length: int,
    cache_length: int,
    max_penalty: float = 1.0,
) -> dict[str, Any]:
    """Apply DAPO soft overlong shaping via Rust ``v0.6.0`` (or NumPy fallback)."""
    from stateset_agents.core import rust_accelerator

    cfg = OverlongShapingConfig(
        max_length=int(max_length),
        cache_length=int(cache_length),
        max_penalty=float(max_penalty),
    )
    rew_list = (
        base_rewards.tolist()
        if isinstance(base_rewards, np.ndarray)
        else [float(r) for r in base_rewards]
    )
    len_list = (
        response_lengths.tolist()
        if isinstance(response_lengths, np.ndarray)
        else [int(v) for v in response_lengths]
    )
    res = rust_accelerator.compute_dapo_overlong_shaping(
        rew_list,
        len_list,
        max_length=cfg.max_length,
        cache_length=cfg.cache_length,
        max_penalty=cfg.max_penalty,
    )
    if isinstance(res.get("shaped_rewards"), np.ndarray):
        res["shaped_rewards"] = [float(x) for x in res["shaped_rewards"].tolist()]
    if isinstance(res.get("penalties"), np.ndarray):
        res["penalties"] = [float(x) for x in res["penalties"].tolist()]
    return res


@dataclass(frozen=True)
class DynamicSamplingConfig:
    """Configuration for DAPO dynamic oversampling & verified positive replay rescue."""

    enable_dynamic_sampling: bool = False
    max_extra_resamples: int = 4
    min_reward_spread: float = 1e-6
    enable_verified_replay: bool = False
    replay_min_reward: float = 0.75
    replay_max_staleness: int = 4
    replay_capacity_per_task: int = 16
    max_replay_injections_per_group: int = 1

    def __post_init__(self) -> None:
        if int(self.max_extra_resamples) < 0:
            raise ValueError("max_extra_resamples must be >= 0")
        if float(self.min_reward_spread) < 0.0 or not math.isfinite(
            float(self.min_reward_spread)
        ):
            raise ValueError("min_reward_spread must be finite and >= 0.0")
        if not math.isfinite(float(self.replay_min_reward)):
            raise ValueError("replay_min_reward must be finite")
        if int(self.replay_max_staleness) < 0:
            raise ValueError("replay_max_staleness must be >= 0")
        if int(self.replay_capacity_per_task) < 1:
            raise ValueError("replay_capacity_per_task must be >= 1")
        if int(self.max_replay_injections_per_group) < 1:
            raise ValueError("max_replay_injections_per_group must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_fingerprint(sample: Any) -> str:
    """Compute a deterministic content fingerprint for rollout deduplication."""
    raw_ids = getattr(sample, "input_ids", None)
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)):
        payload = ",".join(str(int(tok)) for tok in raw_ids).encode("utf-8")
    else:
        payload = repr(sample).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class VerifiedReplayEntry:
    """Immutable verified positive rollout record stored in :class:`VerifiedReplayBuffer`."""

    task_id: str
    sample: Any
    reward: float
    policy_version: int
    criteria_pass_rate: float = 1.0
    issue_group_pass_rate: float = 1.0
    all_passed: bool = True
    fingerprint: str = ""


class VerifiedReplayBuffer:
    """Per-task bounded ring buffer of verified high-reward rollouts for off-policy rescue.

    Entries carry their original ``policy_version`` and ``old_logprobs`` so
    CISPO importance clipping and :func:`assess_rollout_health` bound off-policy
    drift when an exemplar rescues a zero-variance all-failure rollout group.
    """

    def __init__(
        self,
        *,
        min_reward: float = 0.75,
        max_staleness: int = 4,
        capacity_per_task: int = 16,
    ) -> None:
        if int(capacity_per_task) < 1:
            raise ValueError("capacity_per_task must be >= 1")
        if int(max_staleness) < 0:
            raise ValueError("max_staleness must be >= 0")
        self.min_reward = float(min_reward)
        self.max_staleness = int(max_staleness)
        self.capacity_per_task = int(capacity_per_task)
        self._entries: dict[str, list[VerifiedReplayEntry]] = {}
        self._total_added = 0
        self._total_sampled = 0
        self._total_pruned = 0

    def add(
        self,
        task_id: str,
        sample: Any,
        reward: float,
        *,
        policy_version: int,
        criteria_pass_rate: float = 1.0,
        issue_group_pass_rate: float = 1.0,
        all_passed: bool = True,
    ) -> bool:
        """Record a verified rollout if ``reward >= min_reward``. Returns True if stored."""
        r = float(reward)
        if not math.isfinite(r) or r < self.min_reward:
            return False
        fp = _sample_fingerprint(sample)
        bucket = self._entries.setdefault(str(task_id), [])
        entry = VerifiedReplayEntry(
            task_id=str(task_id),
            sample=sample,
            reward=r,
            policy_version=int(policy_version),
            criteria_pass_rate=float(criteria_pass_rate),
            issue_group_pass_rate=float(issue_group_pass_rate),
            all_passed=bool(all_passed),
            fingerprint=fp,
        )
        for idx, existing in enumerate(bucket):
            if existing.fingerprint == fp:
                if (entry.policy_version, entry.reward) >= (
                    existing.policy_version,
                    existing.reward,
                ):
                    bucket[idx] = entry
                    self._total_added += 1
                    return True
                return False

        bucket.append(entry)
        # Keep highest-reward & freshest entries bounded by capacity_per_task
        bucket.sort(key=lambda e: (e.reward, e.policy_version), reverse=True)
        if len(bucket) > self.capacity_per_task:
            del bucket[self.capacity_per_task :]
        self._total_added += 1
        return True

    def prune_stale(self, current_round: int) -> int:
        """Remove entries older than ``max_staleness`` rounds relative to ``current_round``."""
        removed = 0
        cur = int(current_round)
        for task_id in list(self._entries.keys()):
            before = self._entries[task_id]
            kept = [e for e in before if (cur - e.policy_version) <= self.max_staleness]
            removed += len(before) - len(kept)
            if kept:
                self._entries[task_id] = kept
            else:
                del self._entries[task_id]
        self._total_pruned += removed
        return removed

    def sample_for_task(
        self,
        task_id: str,
        *,
        current_round: int,
        count: int = 1,
        exclude_fingerprints: set[str] | None = None,
        rng: random.Random | None = None,
    ) -> list[VerifiedReplayEntry]:
        """Select up to ``count`` fresh verified positive exemplars for ``task_id``."""
        if int(count) < 1:
            return []
        cur = int(current_round)
        excluded = exclude_fingerprints or set()
        candidates = [
            e
            for e in self._entries.get(str(task_id), ())
            if (cur - e.policy_version) <= self.max_staleness
            and e.fingerprint not in excluded
        ]
        if not candidates:
            return []
        # Deterministic priority order: freshest within top-reward band
        candidates.sort(key=lambda e: (e.reward, e.policy_version), reverse=True)
        if rng is not None and len(candidates) > int(count):
            # Sample deterministically from top 2*count candidates for diversity
            pool = candidates[: max(int(count) * 2, int(count))]
            chosen = rng.sample(pool, int(count))
        else:
            chosen = candidates[: int(count)]
        self._total_sampled += len(chosen)
        return chosen

    def size(self, task_id: str | None = None) -> int:
        if task_id is not None:
            return len(self._entries.get(str(task_id), ()))
        return sum(len(v) for v in self._entries.values())

    def stats(self) -> dict[str, Any]:
        return {
            "total_entries": self.size(),
            "task_count": len(self._entries),
            "total_added": self._total_added,
            "total_sampled": self._total_sampled,
            "total_pruned": self._total_pruned,
            "min_reward": self.min_reward,
            "max_staleness": self.max_staleness,
            "capacity_per_task": self.capacity_per_task,
        }


def has_reward_variance(rewards: Sequence[float], *, min_spread: float = 1e-6) -> bool:
    """Return True when ``rewards`` has at least 2 finite items with spread >= ``min_spread``."""
    finite = [float(r) for r in rewards if math.isfinite(float(r))]
    if len(finite) < 2:
        return False
    return (max(finite) - min(finite)) >= max(0.0, float(min_spread))


@dataclass(frozen=True)
class GroupRescueResult:
    """Outcome of attempting zero-variance rescue on a rollout group."""

    samples: list[Any]
    rewards: list[float]
    rescue_mode: str  # "none" | "dynamic_resample" | "verified_replay" | "unrescued"
    extra_episodes_sampled: int
    replay_injected_count: int
    has_variance: bool


def rescue_zero_variance_group(
    task_id: str,
    samples: Sequence[Any],
    rewards: Sequence[float],
    *,
    config: DynamicSamplingConfig,
    current_round: int,
    resample_fn: Callable[[int], tuple[Any, float]] | None = None,
    replay_buffer: VerifiedReplayBuffer | None = None,
    rng: random.Random | None = None,
) -> GroupRescueResult:
    """Attempt DAPO dynamic oversampling and/or verified replay injection on a flat group.

    1. If ``rewards`` already exhibits contrast (``spread >= min_reward_spread``),
       returns immediately with ``rescue_mode="none"``.
    2. If ``config.enable_dynamic_sampling`` and ``resample_fn`` is provided,
       draws up to ``config.max_extra_resamples`` fresh episodes; as soon as a
       contrasting reward arrives, swaps it into the group and stops early.
    3. If still flat and ``config.enable_verified_replay`` with a non-empty
       ``replay_buffer``, injects up to ``config.max_replay_injections_per_group``
       fresh verified exemplars whose reward contrasts with the flat group.
    """
    out_samples = list(samples)
    out_rewards = [float(r) for r in rewards]
    if has_reward_variance(out_rewards, min_spread=config.min_reward_spread):
        return GroupRescueResult(
            samples=out_samples,
            rewards=out_rewards,
            rescue_mode="none",
            extra_episodes_sampled=0,
            replay_injected_count=0,
            has_variance=True,
        )

    extra_sampled = 0
    if (
        config.enable_dynamic_sampling
        and config.max_extra_resamples > 0
        and resample_fn is not None
        and len(out_samples) >= 2
    ):
        base_reward = out_rewards[0]
        for attempt in range(config.max_extra_resamples):
            cand_sample, cand_reward = resample_fn(attempt)
            extra_sampled += 1
            c_rew = float(cand_reward)
            if abs(c_rew - base_reward) >= config.min_reward_spread:
                out_samples[-1] = cand_sample
                out_rewards[-1] = c_rew
                return GroupRescueResult(
                    samples=out_samples,
                    rewards=out_rewards,
                    rescue_mode="dynamic_resample",
                    extra_episodes_sampled=extra_sampled,
                    replay_injected_count=0,
                    has_variance=True,
                )

    injected = 0
    if (
        config.enable_verified_replay
        and replay_buffer is not None
        and len(out_samples) >= 2
    ):
        existing_fps = {_sample_fingerprint(s) for s in out_samples}
        max_inj = min(config.max_replay_injections_per_group, len(out_samples) - 1)
        exemplars = replay_buffer.sample_for_task(
            task_id,
            current_round=current_round,
            count=max_inj,
            exclude_fingerprints=existing_fps,
            rng=rng,
        )
        if exemplars:
            for offset, entry in enumerate(exemplars):
                slot = len(out_samples) - 1 - offset
                out_samples[slot] = entry.sample
                out_rewards[slot] = float(entry.reward)
                injected += 1
            if has_reward_variance(out_rewards, min_spread=config.min_reward_spread):
                return GroupRescueResult(
                    samples=out_samples,
                    rewards=out_rewards,
                    rescue_mode="verified_replay",
                    extra_episodes_sampled=extra_sampled,
                    replay_injected_count=injected,
                    has_variance=True,
                )

    return GroupRescueResult(
        samples=out_samples,
        rewards=out_rewards,
        rescue_mode="unrescued",
        extra_episodes_sampled=extra_sampled,
        replay_injected_count=injected,
        has_variance=False,
    )


class EntropyCollapseWatchdog:
    """Monitors token-level policy entropy & clip asymmetry via Rust ``v0.6.0``.

    Automatically adapts ``current_entropy_coef`` upward on ``ENTROPY_COLLAPSING``
    and downward on ``ENTROPY_EXPLODING`` within ``[min_entropy_coef, max_entropy_coef]``.
    """

    def __init__(
        self,
        *,
        entropy_floor: float = 0.08,
        entropy_ceiling: float = 2.5,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        max_clip_high_pos_frac: float = 0.25,
        base_entropy_coef: float = 0.01,
        min_entropy_coef: float = 0.0,
        max_entropy_coef: float = 0.1,
    ) -> None:
        if float(entropy_floor) < 0.0:
            raise ValueError("entropy_floor must be >= 0.0")
        if float(entropy_ceiling) < float(entropy_floor):
            raise ValueError("entropy_ceiling must be >= entropy_floor")
        if float(min_entropy_coef) < 0.0 or float(max_entropy_coef) < float(
            min_entropy_coef
        ):
            raise ValueError("entropy coef bounds must satisfy 0 <= min <= max")
        self.entropy_floor = float(entropy_floor)
        self.entropy_ceiling = float(entropy_ceiling)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.max_clip_high_pos_frac = float(max_clip_high_pos_frac)
        self.current_entropy_coef = max(
            float(min_entropy_coef),
            min(float(max_entropy_coef), float(base_entropy_coef)),
        )
        self.min_entropy_coef = float(min_entropy_coef)
        self.max_entropy_coef = float(max_entropy_coef)
        self.history: list[dict[str, Any]] = []

    def assess(
        self,
        token_entropies: np.ndarray,
        logp_cur: np.ndarray,
        logp_old: np.ndarray,
        advantages: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate one RL step's entropy health and update ``current_entropy_coef``."""
        from stateset_agents.core import rust_accelerator

        stats = rust_accelerator.compute_entropy_health_stats(
            token_entropies,
            logp_cur,
            logp_old,
            advantages,
            mask,
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            entropy_floor=self.entropy_floor,
            entropy_ceiling=self.entropy_ceiling,
            max_clip_high_pos_frac=self.max_clip_high_pos_frac,
        )
        scale = float(stats["recommended_entropy_coef_scale"])
        if scale != 1.0:
            base = (
                self.current_entropy_coef
                if self.current_entropy_coef > 0.0
                else max(self.min_entropy_coef, 0.005)
            )
            self.current_entropy_coef = max(
                self.min_entropy_coef,
                min(self.max_entropy_coef, base * scale),
            )
        record = dict(stats)
        record["updated_entropy_coef"] = round(self.current_entropy_coef, 6)
        self.history.append(record)
        return record

    def summary(self) -> dict[str, Any]:
        if not self.history:
            return {
                "steps": 0,
                "mean_entropy": 0.0,
                "collapse_events": 0,
                "explode_events": 0,
                "clip_saturated_events": 0,
                "current_entropy_coef": self.current_entropy_coef,
                "last_verdict": "HEALTHY",
            }
        return {
            "steps": len(self.history),
            "mean_entropy": float(
                np.mean([float(r["mean_entropy"]) for r in self.history])
            ),
            "collapse_events": sum(
                1 for r in self.history if r["verdict"] == "ENTROPY_COLLAPSING"
            ),
            "explode_events": sum(
                1 for r in self.history if r["verdict"] == "ENTROPY_EXPLODING"
            ),
            "clip_saturated_events": sum(
                1 for r in self.history if r["verdict"] == "CLIP_SATURATED"
            ),
            "current_entropy_coef": self.current_entropy_coef,
            "last_verdict": str(self.history[-1]["verdict"]),
        }


__all__ = [
    "DynamicSamplingConfig",
    "EntropyCollapseWatchdog",
    "GroupRescueResult",
    "OverlongShapingConfig",
    "VerifiedReplayBuffer",
    "VerifiedReplayEntry",
    "apply_dapo_overlong_shaping",
    "has_reward_variance",
    "rescue_zero_variance_group",
]
