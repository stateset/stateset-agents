"""Tree-Structured Multi-Turn Rollouts with Shared Prefix Caching & Sibling Credit.

Instead of sampling ``G`` completely independent multi-turn episodes from turn 0
(which redundantly re-generates shared early turns and injects prefix noise into
turn-level credit assignment), :class:`TreeRolloutEngine`:

1. Executes a shared **prefix trunk** for ``branch_at_turn`` assistant turns.
2. Forks ``G = branch_factor`` isolated sibling environments from that exact
   prefix state (replaying prefix tool calls deterministically so even SQLite /
   stateful sandboxes remain strictly isolated across branches).
3. Computes a deterministic ``prefix_hash`` for vLLM automatic prefix caching
   and tracks exact prefix-KV token savings vs. naive independent rollouts.
4. Assigns low-variance sibling-contrast turn advantages via
   :func:`~stateset_agents.training.turn_credit.compute_turn_level_advantages`
   (supporting both ``"zscore"`` and Dr. GRPO ``"group_mean"``).

Zero eager ``torch`` imports.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any

from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.training.turn_credit import compute_turn_level_advantages

TreePolicyFn = Callable[[str, dict[str, Any], int], Awaitable[ConversationTurn]]


def _estimate_tokens(text: str | None) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, int(round(len(stripped.split()) * 1.3)))


@dataclass(frozen=True)
class TreeRolloutConfig:
    """Configuration for prefix-branched multi-turn tree rollouts."""

    branch_factor: int = 4
    branch_at_turn: int = 1
    max_turns: int = 6
    max_concurrency: int = 8
    gamma: float = 0.98
    prm_weight: float = 0.35
    advantage_mode: str = "zscore"

    def __post_init__(self) -> None:
        if self.branch_factor < 1:
            raise ValueError("branch_factor must be >= 1")
        if self.branch_at_turn < 0:
            raise ValueError("branch_at_turn must be >= 0")
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if self.advantage_mode.strip().lower() not in {"zscore", "group_mean"}:
            raise ValueError(
                f"Unsupported advantage_mode {self.advantage_mode!r}; expected 'zscore' or 'group_mean'."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TreeBranchOutcome:
    """Single sibling branch trajectory forked from a shared prefix trunk."""

    branch_id: str
    branch_index: int
    parent_prefix_hash: str
    shared_prefix_turns: int
    total_turns: int
    shared_prefix_tokens: int
    branch_tokens: int
    turn_process_rewards: tuple[float, ...]
    terminal_reward: float
    verified: bool
    turn_advantages: tuple[float, ...]
    mean_advantage: float
    verification: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TreeRolloutResult:
    """Aggregated prefix-branched tree rollout batch with KV-cache savings metrics."""

    episode_id: str
    domain: str
    prefix_hash: str
    branch_factor: int
    shared_prefix_turns: int
    shared_prefix_tokens: int
    total_tokens_generated: int
    naive_tokens_without_prefix_cache: int
    prefix_cache_savings_pct: float
    mean_reward: float
    verified_pass_rate: float
    branches: tuple[TreeBranchOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "branches": [b.to_dict() for b in self.branches],
        }


class TreeRolloutEngine:
    """Async multi-turn tree rollout engine with prefix caching & sibling credit."""

    def __init__(self, config: TreeRolloutConfig | None = None) -> None:
        self.config = config or TreeRolloutConfig()

    async def run_tree_episode(
        self,
        *,
        env_factory: Callable[[], Any],
        scenario: dict[str, Any],
        policy_fn: TreePolicyFn,
        episode_id: str = "tree-ep-0",
        domain: str = "general",
    ) -> TreeRolloutResult:
        """Execute shared prefix trunk, fork ``G`` sibling branches, and score credit."""
        cfg = self.config
        trunk_env = env_factory()
        state = await trunk_env.reset(scenario)
        obs = str(state.context.get("prompt") or "")

        prefix_actions: list[ConversationTurn] = []
        prefix_rewards: list[float] = []
        prefix_tokens = _estimate_tokens(obs)
        trunk_done = False
        trunk_final_reward = 0.0
        trunk_verification: dict[str, Any] = {}

        prefix_limit = min(cfg.branch_at_turn, cfg.max_turns)
        for turn_idx in range(prefix_limit):
            meta = {
                "domain": domain,
                "scenario": scenario,
                "phase": "prefix",
                "branch_index": -1,
                "episode_id": episode_id,
            }
            action = await policy_fn(obs, meta, turn_idx)
            prefix_actions.append(action)
            prefix_tokens += _estimate_tokens(action.content)
            state, reward, done, info = await trunk_env.step(state, action)
            prefix_rewards.append(float(info.get("step_process_reward", 0.0)))
            obs = str(info.get("observation") or "")
            prefix_tokens += _estimate_tokens(obs)
            if done:
                trunk_done = True
                trunk_final_reward = float(reward)
                trunk_verification = dict(info.get("verification") or {})
                break

        prefix_payload = {
            "episode_id": episode_id,
            "domain": domain,
            "scenario": scenario,
            "prefix_actions": [a.content for a in prefix_actions],
        }
        prefix_hash = hashlib.sha256(
            json.dumps(prefix_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

        if trunk_done or len(prefix_actions) >= cfg.max_turns:
            credits = compute_turn_level_advantages(
                [
                    {
                        "turn_process_rewards": prefix_rewards or [trunk_final_reward],
                        "terminal_reward": trunk_final_reward,
                    }
                ],
                gamma=cfg.gamma,
                prm_weight=cfg.prm_weight,
                advantage_mode=cfg.advantage_mode,
            )
            c0 = credits[0]
            branch = TreeBranchOutcome(
                branch_id=f"{episode_id}-b0",
                branch_index=0,
                parent_prefix_hash=prefix_hash,
                shared_prefix_turns=len(prefix_actions),
                total_turns=len(prefix_actions),
                shared_prefix_tokens=prefix_tokens,
                branch_tokens=0,
                turn_process_rewards=tuple(prefix_rewards),
                terminal_reward=round(trunk_final_reward, 4),
                verified=bool(trunk_verification.get("verified", False)),
                turn_advantages=c0.turn_advantages,
                mean_advantage=c0.mean_advantage,
                verification=trunk_verification,
            )
            return TreeRolloutResult(
                episode_id=episode_id,
                domain=domain,
                prefix_hash=prefix_hash,
                branch_factor=1,
                shared_prefix_turns=len(prefix_actions),
                shared_prefix_tokens=prefix_tokens,
                total_tokens_generated=prefix_tokens,
                naive_tokens_without_prefix_cache=prefix_tokens,
                prefix_cache_savings_pct=0.0,
                mean_reward=branch.terminal_reward,
                verified_pass_rate=1.0 if branch.verified else 0.0,
                branches=(branch,),
            )

        sem = asyncio.Semaphore(cfg.max_concurrency)

        async def _run_branch(branch_idx: int) -> dict[str, Any]:
            async with sem:
                b_env = env_factory()
                b_state = await b_env.reset(scenario)
                b_obs = str(b_state.context.get("prompt") or "")
                b_rewards: list[float] = []
                # Deterministic replay of shared prefix into isolated sibling state
                for p_action in prefix_actions:
                    b_state, _r, _d, b_info = await b_env.step(b_state, p_action)
                    b_rewards.append(float(b_info.get("step_process_reward", 0.0)))
                    b_obs = str(b_info.get("observation") or "")

                branch_tokens = 0
                final_reward = 0.0
                verification: dict[str, Any] = {}
                for turn_idx in range(len(prefix_actions), cfg.max_turns):
                    meta = {
                        "domain": domain,
                        "scenario": scenario,
                        "phase": "branch",
                        "branch_index": branch_idx,
                        "prefix_hash": prefix_hash,
                        "episode_id": episode_id,
                    }
                    action = await policy_fn(b_obs, meta, turn_idx)
                    branch_tokens += _estimate_tokens(action.content)
                    b_state, reward, done, b_info = await b_env.step(b_state, action)
                    b_rewards.append(float(b_info.get("step_process_reward", 0.0)))
                    b_obs = str(b_info.get("observation") or "")
                    branch_tokens += _estimate_tokens(b_obs)
                    if done:
                        final_reward = float(reward)
                        verification = dict(b_info.get("verification") or {})
                        break

                return {
                    "branch_index": branch_idx,
                    "total_turns": len(b_rewards),
                    "branch_tokens": branch_tokens,
                    "turn_process_rewards": b_rewards,
                    "terminal_reward": final_reward,
                    "verified": bool(verification.get("verified", False)),
                    "verification": verification,
                }

        raw_branches = list(
            await asyncio.gather(*(_run_branch(i) for i in range(cfg.branch_factor)))
        )

        credit_inputs = [
            {
                "turn_process_rewards": row["turn_process_rewards"]
                or [row["terminal_reward"]],
                "terminal_reward": row["terminal_reward"],
            }
            for row in raw_branches
        ]
        credits = compute_turn_level_advantages(
            credit_inputs,
            gamma=cfg.gamma,
            prm_weight=cfg.prm_weight,
            advantage_mode=cfg.advantage_mode,
        )

        outcomes: list[TreeBranchOutcome] = []
        for row, cr in zip(raw_branches, credits, strict=True):
            idx = int(row["branch_index"])
            outcomes.append(
                TreeBranchOutcome(
                    branch_id=f"{episode_id}-b{idx}",
                    branch_index=idx,
                    parent_prefix_hash=prefix_hash,
                    shared_prefix_turns=len(prefix_actions),
                    total_turns=int(row["total_turns"]),
                    shared_prefix_tokens=prefix_tokens,
                    branch_tokens=int(row["branch_tokens"]),
                    turn_process_rewards=tuple(
                        float(x) for x in row["turn_process_rewards"]
                    ),
                    terminal_reward=round(float(row["terminal_reward"]), 4),
                    verified=bool(row["verified"]),
                    turn_advantages=cr.turn_advantages,
                    mean_advantage=cr.mean_advantage,
                    verification=dict(row["verification"]),
                )
            )

        branch_tok_sum = sum(o.branch_tokens for o in outcomes)
        total_with_cache = prefix_tokens + branch_tok_sum
        naive_without_cache = (cfg.branch_factor * prefix_tokens) + branch_tok_sum
        saved_tokens = max(0, naive_without_cache - total_with_cache)
        savings_pct = (
            round((saved_tokens / naive_without_cache) * 100.0, 2)
            if naive_without_cache > 0
            else 0.0
        )
        mean_rew = round(
            sum(o.terminal_reward for o in outcomes) / max(1, len(outcomes)), 4
        )
        pass_rate = round(
            sum(1 for o in outcomes if o.verified) / max(1, len(outcomes)), 4
        )

        return TreeRolloutResult(
            episode_id=episode_id,
            domain=domain,
            prefix_hash=prefix_hash,
            branch_factor=cfg.branch_factor,
            shared_prefix_turns=len(prefix_actions),
            shared_prefix_tokens=prefix_tokens,
            total_tokens_generated=total_with_cache,
            naive_tokens_without_prefix_cache=naive_without_cache,
            prefix_cache_savings_pct=savings_pct,
            mean_reward=mean_rew,
            verified_pass_rate=pass_rate,
            branches=tuple(outcomes),
        )


__all__ = [
    "TreeBranchOutcome",
    "TreePolicyFn",
    "TreeRolloutConfig",
    "TreeRolloutEngine",
    "TreeRolloutResult",
]
