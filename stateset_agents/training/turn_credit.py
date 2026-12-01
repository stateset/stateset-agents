"""Turn-Level Process Reward Credit Assignment for Multi-Turn Agentic RL.

In multi-turn tool-calling and coding episodes (3-12 turns), smearing a single
terminal scalar reward uniformly across every token forces early correct tool
calls to receive the same gradient sign as a late broken tool call.

This module computes **discounted turn-level returns** blending step-level
Process Reward Model (PRM) / tool-execution signals with terminal verifiable
rewards, performs group-relative advantage normalization across prompt groups,
and expands per-turn advantages cleanly onto token-level ``[B, T]`` masks.

Zero eager ``torch`` imports (works on pure Python lists and optional PyTorch tensors).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TurnCreditResult:
    """Computed per-turn returns and group-normalized advantages for one episode."""

    episode_index: int
    turn_returns: tuple[float, ...]
    turn_advantages: tuple[float, ...]
    terminal_reward: float
    mean_advantage: float


@dataclass(frozen=True)
class GigpoCreditBatchResult:
    """Batch-level GiGPO macro + micro anchor-state credit attribution."""

    episodes: tuple[TurnCreditResult, ...]
    episode_advantages: tuple[float, ...]
    step_advantages: tuple[tuple[float, ...], ...]
    anchor_group_count: int
    shared_step_fraction: float
    rust_accelerated: bool


def hash_anchor_state(state_repr: str | int) -> int:
    """Return a deterministic unsigned 64-bit anchor state ID for GiGPO grouping."""
    if isinstance(state_repr, int) and not isinstance(state_repr, bool):
        return int(state_repr) & 0xFFFFFFFFFFFFFFFF
    digest = hashlib.blake2b(str(state_repr).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def compute_discounted_turn_returns(
    turn_process_rewards: list[float],
    terminal_reward: float,
    *,
    gamma: float = 0.98,
    prm_weight: float = 0.35,
) -> list[float]:
    """Blend per-turn PRM scores with discounted terminal verifiable reward.

    For turn ``t`` in ``0 .. T-1``:
        ``G_t = prm_weight * prm_t + (1 - prm_weight) * (gamma ** (T - 1 - t)) * R_terminal``
    """
    n = len(turn_process_rewards)
    if n == 0:
        return []
    w = max(0.0, min(1.0, float(prm_weight)))
    g = max(0.0, min(1.0, float(gamma)))
    term = float(terminal_reward)
    returns: list[float] = []
    for idx, prm in enumerate(turn_process_rewards):
        steps_to_end = (n - 1) - idx
        blended = w * float(prm) + (1.0 - w) * (g**steps_to_end) * term
        returns.append(round(blended, 6))
    return returns


def compute_turn_level_advantages(
    episodes: list[dict[str, Any]],
    *,
    gamma: float = 0.98,
    prm_weight: float = 0.35,
    min_std: float = 1e-4,
) -> list[TurnCreditResult]:
    """Compute group-relative turn-level advantages across a prompt group of episodes.

    Each episode dict expects:
    - ``turn_process_rewards``: ``list[float]`` (one per assistant turn)
    - ``terminal_reward``: ``float`` (verifiable final outcome reward)
    """
    raw_returns: list[list[float]] = []
    flat_values: list[float] = []
    for ep in episodes:
        prms = [float(x) for x in (ep.get("turn_process_rewards") or [])]
        term = float(ep.get("terminal_reward", 0.0))
        if not prms:
            prms = [term]
        ret = compute_discounted_turn_returns(
            prms, term, gamma=gamma, prm_weight=prm_weight
        )
        raw_returns.append(ret)
        flat_values.extend(ret)

    if not flat_values:
        return []

    mean = sum(flat_values) / len(flat_values)
    var = sum((v - mean) ** 2 for v in flat_values) / len(flat_values)
    std = math.sqrt(var)

    results: list[TurnCreditResult] = []
    for idx, (ep, ret) in enumerate(zip(episodes, raw_returns, strict=True)):
        if std < min_std:
            advs = [0.0 for _ in ret]
        else:
            advs = [round((v - mean) / std, 6) for v in ret]
        mean_adv = round(sum(advs) / len(advs), 6) if advs else 0.0
        results.append(
            TurnCreditResult(
                episode_index=idx,
                turn_returns=tuple(ret),
                turn_advantages=tuple(advs),
                terminal_reward=float(ep.get("terminal_reward", 0.0)),
                mean_advantage=mean_adv,
            )
        )
    return results


def compute_gigpo_turn_advantages(
    episodes: list[dict[str, Any]],
    *,
    episode_weight: float = 1.0,
    step_weight: float = 0.5,
    gamma: float = 0.98,
    normalize_std: bool = False,
) -> GigpoCreditBatchResult:
    """Compute GiGPO (Group-in-Group Policy Optimization) macro + anchor-state step credit.

    Each episode dict expects:
    - ``terminal_reward``: ``float`` (episode-level verifiable outcome reward)
    - ``turn_process_rewards``: ``list[float]`` (per-turn step/PRM signal)
    - ``turn_state_hashes`` (optional): ``list[int | str]`` (canonical anchor state per turn;
      defaults to turn index ``0 .. T-1`` so trajectories align by turn position if unset)

    Auto-dispatches to Rust ``stateset_rl_core.compute_gigpo_step_advantages`` when installed.
    """
    from stateset_agents.core import rust_accelerator

    if not episodes:
        return GigpoCreditBatchResult(
            episodes=(),
            episode_advantages=(),
            step_advantages=(),
            anchor_group_count=0,
            shared_step_fraction=0.0,
            rust_accelerated=rust_accelerator.is_rust_available(),
        )

    ep_rewards: list[float] = []
    step_rewards: list[list[float]] = []
    anchor_ids: list[list[int]] = []

    for ep in episodes:
        term = float(ep.get("terminal_reward", 0.0))
        prms = [float(x) for x in (ep.get("turn_process_rewards") or [])]
        if not prms:
            prms = [term]
        raw_anchors = ep.get("turn_state_hashes")
        if raw_anchors and len(raw_anchors) >= len(prms):
            anchors = [hash_anchor_state(a) for a in raw_anchors[: len(prms)]]
        else:
            anchors = [hash_anchor_state(f"turn:{t}") for t in range(len(prms))]
        ep_rewards.append(term)
        step_rewards.append(prms)
        anchor_ids.append(anchors)

    raw = rust_accelerator.compute_gigpo_step_advantages(
        ep_rewards,
        step_rewards,
        anchor_ids,
        episode_weight=episode_weight,
        step_weight=step_weight,
        gamma=gamma,
        normalize_std=normalize_std,
    )

    turn_results: list[TurnCreditResult] = []
    for idx, (rets, advs, term) in enumerate(
        zip(
            raw["step_returns"],
            raw["turn_advantages"],
            ep_rewards,
            strict=True,
        )
    ):
        rounded_rets = tuple(round(float(v), 6) for v in rets)
        rounded_advs = tuple(round(float(v), 6) for v in advs)
        mean_adv = (
            round(sum(rounded_advs) / len(rounded_advs), 6) if rounded_advs else 0.0
        )
        turn_results.append(
            TurnCreditResult(
                episode_index=idx,
                turn_returns=rounded_rets,
                turn_advantages=rounded_advs,
                terminal_reward=term,
                mean_advantage=mean_adv,
            )
        )

    return GigpoCreditBatchResult(
        episodes=tuple(turn_results),
        episode_advantages=tuple(round(float(v), 6) for v in raw["episode_advantages"]),
        step_advantages=tuple(
            tuple(round(float(v), 6) for v in row) for row in raw["step_advantages"]
        ),
        anchor_group_count=int(raw["anchor_group_count"]),
        shared_step_fraction=round(float(raw["shared_step_fraction"]), 6),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


def expand_turn_advantages_to_tokens(
    turn_advantages: list[tuple[float, ...]] | list[list[float]],
    turn_token_spans: list[list[tuple[int, int]]],
    seq_len: int,
    *,
    as_torch: bool = False,
) -> Any:
    """Map per-turn advantages onto a ``[B, seq_len]`` token-level advantage matrix.

    ``turn_token_spans[b][t] = (start_idx, end_idx)`` gives the half-open
    response token span for assistant turn ``t`` in batch row ``b``.
    Auto-dispatches onto Rust ``stateset_rl_core.batch_expand_turn_advantages``
    when available for Rayon-parallel expansion.
    """
    from stateset_agents.core import rust_accelerator

    arr = rust_accelerator.batch_expand_turn_advantages(
        turn_advantages, turn_token_spans, int(seq_len)
    )
    if as_torch:
        from .trainer_utils import get_torch, require_torch

        torch = get_torch() or require_torch()
        return torch.tensor(arr, dtype=torch.float32)
    return arr.tolist()


__all__ = [
    "GigpoCreditBatchResult",
    "TurnCreditResult",
    "compute_discounted_turn_returns",
    "compute_gigpo_turn_advantages",
    "compute_turn_level_advantages",
    "expand_turn_advantages_to_tokens",
    "hash_anchor_state",
]
