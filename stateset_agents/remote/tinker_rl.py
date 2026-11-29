"""Online Remote-Autograd RL Loop for Thinking Machines Tinker (Inkling 2 Small).

Drives rank-64 LoRA **CISPO + Dr. GRPO** reinforcement learning against
**StateSet Sandboxes** (including :class:`ClientMatterSandbox` +
:class:`HierarchicalRubricReward`) over the Tinker SDK:

1. Creates a remote LoRA training client (``create_lora_training_client(rank=64)``).
2. Each round, publishes updated sampler weights and samples a group of
   ``rollout_group_size`` multi-turn trajectories per task.
3. Grades deliverables via :class:`HierarchicalRubricReward` (binary pass/fail
   criteria + full issue-group fraction + all-pass bonus, zero length penalty).
4. Computes Dr. GRPO unscaled group-mean advantages (``r_i - mean(r_group)``) and
   constant-length loss normalization (zero length bias), skipping zero-variance
   groups.
5. Sends aligned Tinker ``Datum`` batches to ``forward_backward(..., loss_fn="cispo")``
   and ``optim_step(AdamParams(learning_rate=...))``, writing an atomic
   ``tinker_checkpoint.json`` pointer on completion.

Zero eager ``torch`` or ``tinker`` imports.
"""

from __future__ import annotations

import inspect
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    ClientMatterTask,
    default_client_matter_tasks,
)
from stateset_agents.core.mcp_rl_env import parse_tool_calls
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.remote.executor import RemoteExecutionError
from stateset_agents.remote.river_rl import atomic_json, normalize_datums
from stateset_agents.remote.tinker import (
    INKLING_2_SMALL,
    TINKER_API_KEY_ENV,
    TINKER_POINTER,
    TinkerExecutor,
    _path,
    _result,
)
from stateset_agents.rewards.rubric_reward import (
    DeterministicRubricJudge,
    RubricJudge,
    RubricRewardConfig,
)


@dataclass(frozen=True)
class TinkerRLConfig:
    """Validated online Tinker RL configuration (rank-64 LoRA + CISPO + Dr. GRPO)."""

    base_model: str = INKLING_2_SMALL
    lora_rank: int = 64
    learning_rate: float = 1e-4
    rollout_group_size: int = 8
    rounds: int = 4
    max_tokens: int = 1024
    max_steps: int = 12
    temperature: float = 1.0
    top_p: float = 1.0
    loss_fn: str = "cispo"
    advantage_normalization: str = "dr_grpo"  # "dr_grpo" (r - mean) | "group_norm"
    loss_normalization: str = "dr_grpo"  # "dr_grpo" | "token" | "sequence" | "sum"
    clip_low: float = 0.2
    clip_high: float = 0.2
    async_is_clip_max: float = 6.0
    microbatch_size: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.base_model.strip():
            raise ValueError("base_model must be non-empty")
        for fname in (
            "lora_rank",
            "rounds",
            "max_tokens",
            "max_steps",
            "microbatch_size",
        ):
            val = getattr(self, fname)
            if type(val) is not int or val < 1:
                raise ValueError(f"{fname} must be a positive integer")
        if type(self.rollout_group_size) is not int or self.rollout_group_size < 2:
            raise ValueError("rollout_group_size must be an integer >= 2")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.loss_fn not in {"cispo", "importance_sampling", "ppo"}:
            raise ValueError(
                f"loss_fn must be cispo, importance_sampling, or ppo; got {self.loss_fn!r}"
            )
        if self.advantage_normalization not in {"dr_grpo", "group_norm"}:
            raise ValueError(
                "advantage_normalization must be 'dr_grpo' or 'group_norm'"
            )
        if self.loss_normalization not in {"dr_grpo", "token", "sequence", "sum"}:
            raise ValueError(
                "loss_normalization must be dr_grpo, token, sequence, or sum"
            )
        for fname in ("clip_low", "clip_high"):
            val = float(getattr(self, fname))
            if not math.isfinite(val) or not 0.0 < val < 1.0:
                raise ValueError(f"{fname} must be in (0, 1)")
        if not math.isfinite(self.async_is_clip_max) or self.async_is_clip_max <= 0.0:
            raise ValueError("async_is_clip_max must be finite and > 0")

    def loss_fn_config(self) -> dict[str, float]:
        """Return Tinker ``loss_fn_config`` matching the configured RL objective."""
        if self.loss_fn == "cispo":
            return {
                "clip_low_threshold": round(1.0 - self.clip_low, 6),
                "clip_high_threshold": round(1.0 + self.clip_high, 6),
                "eps_max": float(self.async_is_clip_max),
            }
        if self.loss_fn == "ppo":
            return {
                "clip_low_threshold": round(1.0 - self.clip_low, 6),
                "clip_high_threshold": round(1.0 + self.clip_high, 6),
            }
        return {}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SampledTurn:
    """One sampled assistant generation returned by a Tinker sampling client."""

    prompt_tokens: list[int]
    completion_tokens: list[int]
    logprobs: list[float]
    text: str


@dataclass
class TinkerRLRoundSummary:
    """Telemetry captured for one online Tinker RL round."""

    round_index: int
    episodes: int
    retained_groups: int
    skipped_constant_groups: int
    mean_reward: float
    all_pass_rate: float
    trained_datums: int
    trained_tokens: int
    loss_fn: str
    sampler_uri: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TinkerRLResult:
    """Final artifact pointers and round-by-round telemetry from :class:`TinkerRLRunner`."""

    base_model: str
    lora_rank: int
    loss_fn: str
    advantage_normalization: str
    loss_normalization: str
    sampler_uri: str
    state_uri: str
    pointer_path: str
    rounds: list[TinkerRLRoundSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "lora_rank": self.lora_rank,
            "loss_fn": self.loss_fn,
            "advantage_normalization": self.advantage_normalization,
            "loss_normalization": self.loss_normalization,
            "sampler_uri": self.sampler_uri,
            "state_uri": self.state_uri,
            "pointer_path": self.pointer_path,
            "rounds": [r.to_dict() for r in self.rounds],
        }


def compute_group_advantages(
    rewards: Sequence[float], mode: str = "dr_grpo"
) -> list[float]:
    """Compute rollout-group advantages using Dr. GRPO (unscaled) or z-score."""
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean_r = sum(vals) / len(vals)
    centered = [r - mean_r for r in vals]
    if mode == "dr_grpo":
        return centered
    var = sum(c * c for c in centered) / len(centered)
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0 for _ in centered]
    return [c / std for c in centered]


def _extract_sampled_turn(
    raw_sample: Any, prompt_tokens: list[int], tokenizer: Any
) -> SampledTurn:
    """Normalize a Tinker sampling response sequence into a :class:`SampledTurn`."""
    seq = raw_sample
    if hasattr(raw_sample, "sequences") and raw_sample.sequences:
        seq = raw_sample.sequences[0]
    elif isinstance(raw_sample, dict) and raw_sample.get("sequences"):
        seq = raw_sample["sequences"][0]

    tokens = list(
        seq["tokens"] if isinstance(seq, dict) else getattr(seq, "tokens", [])
    )
    logprobs = list(
        seq["logprobs"] if isinstance(seq, dict) else getattr(seq, "logprobs", [])
    )
    if len(tokens) != len(logprobs) or not tokens:
        raise ValueError(
            "Tinker sampler must return aligned non-empty tokens and logprobs"
        )
    text = (
        str(seq.get("text", ""))
        if isinstance(seq, dict)
        else str(getattr(seq, "text", ""))
    )
    if not text and tokenizer is not None and hasattr(tokenizer, "decode"):
        text = str(tokenizer.decode(tokens))
    return SampledTurn(
        prompt_tokens=list(prompt_tokens),
        completion_tokens=[int(t) for t in tokens],
        logprobs=[float(lp) for lp in logprobs],
        text=text,
    )


def _encode_messages(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if isinstance(ids, dict) and "input_ids" in ids:
            return [int(x) for x in ids["input_ids"]]
        return [int(x) for x in ids]
    joined = (
        "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
    )
    return [int(x) for x in tokenizer.encode(joined)]


def _build_turn_datum(turn: SampledTurn, advantage: float) -> dict[str, Any]:
    """Shift prompt+completion tokens once into a Tinker RL datum."""
    full_ids = list(turn.prompt_tokens) + list(turn.completion_tokens)
    if len(full_ids) < 2:
        raise ValueError("Sampled turn must contain at least 2 total tokens")
    prompt_pad = max(0, len(turn.prompt_tokens) - 1)
    target_len = len(full_ids) - 1
    logprobs = [0.0] * prompt_pad + list(turn.logprobs)
    advantages = [0.0] * prompt_pad + [float(advantage)] * len(turn.completion_tokens)
    # Trim/align if prompt_tokens was empty
    logprobs = logprobs[-target_len:]
    advantages = advantages[-target_len:]
    return {
        "input_ids": full_ids[:-1],
        "target_tokens": full_ids[1:],
        "logprobs": logprobs,
        "advantages": advantages,
    }


def _invoke_forward_backward(
    training: Any,
    batch: list[Any],
    *,
    loss_fn: str,
    loss_fn_config: dict[str, float],
) -> Any:
    """Call ``training.forward_backward`` passing ``loss_fn_config`` if accepted."""
    if loss_fn_config:
        try:
            sig = inspect.signature(training.forward_backward)
            accepts_cfg = "loss_fn_config" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_cfg = True
        if accepts_cfg:
            return _result(
                training.forward_backward(
                    batch, loss_fn=loss_fn, loss_fn_config=loss_fn_config
                )
            )
    return _result(training.forward_backward(batch, loss_fn=loss_fn))


class TinkerRLRunner:
    """Online Tinker RL driver pairing Inkling 2 Small (r=64) with StateSet Sandboxes."""

    def __init__(
        self,
        config: TinkerRLConfig | None = None,
        *,
        reward_config: RubricRewardConfig | None = None,
        judge: RubricJudge | None = None,
        service_client: Any | None = None,
        tinker_module: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config or TinkerRLConfig()
        self.reward_config = reward_config or RubricRewardConfig()
        self.judge: RubricJudge = judge or DeterministicRubricJudge()
        self._service_client = service_client
        self._tinker = tinker_module
        self._tokenizer = tokenizer

    def _sdk(self) -> tuple[Any, Any]:
        import os

        module = self._tinker
        if module is None:
            try:
                import tinker as imported_tinker
            except ImportError as exc:
                raise RemoteExecutionError.wrap(
                    exc,
                    "TinkerRLRunner requires the Tinker SDK; install 'stateset-agents[tinker]'",
                    provider="tinker",
                ) from exc
            module = imported_tinker
            self._tinker = module
        service = self._service_client
        if service is None:
            if not os.environ.get(TINKER_API_KEY_ENV):
                raise RemoteExecutionError(
                    f"set {TINKER_API_KEY_ENV} before running TinkerRLRunner",
                    provider="tinker",
                )
            service = module.ServiceClient()
            self._service_client = service
        return module, service

    @staticmethod
    def _sampling_client(
        service: Any, training: Any, label: str
    ) -> tuple[Any, str | None]:
        direct = getattr(training, "save_weights_and_get_sampling_client", None)
        if callable(direct):
            client = _result(direct(name=label))
            return client, getattr(client, "model_path", None)
        saved = _path(_result(training.save_weights_for_sampler(label)))
        client = service.create_sampling_client(model_path=saved)
        return client, saved

    @staticmethod
    def _sample_one(
        module: Any,
        sampler: Any,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Any:
        model_input = module.ModelInput.from_ints(prompt_tokens)
        sampling_params_cls = getattr(module, "SamplingParams", None)
        if sampling_params_cls is None and hasattr(module, "types"):
            sampling_params_cls = getattr(module.types, "SamplingParams", None)
        if sampling_params_cls is not None:
            try:
                params = sampling_params_cls(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
            except TypeError:
                params = sampling_params_cls(
                    max_tokens=max_tokens, temperature=temperature
                )
            return _result(
                sampler.sample(
                    prompt=model_input, num_samples=1, sampling_params=params
                )
            )
        return _result(
            sampler.sample(
                prompt=model_input,
                num_samples=1,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )

    def _run_matter_episode(
        self,
        module: Any,
        sampler: Any,
        tokenizer: Any,
        task: ClientMatterTask,
        *,
        seed: int,
        scorer_fn: Callable[[ClientMatterSandbox, str], tuple[float, bool]] | None,
    ) -> tuple[list[SampledTurn], float, bool]:
        sandbox = ClientMatterSandbox(
            task=task, reward_config=self.reward_config, judge=self.judge
        )
        tool_list = ", ".join(t["name"] for t in sandbox.list_tools())
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are operating in a closed-universe client matter workspace. "
                    f"Available tools: {tool_list}. Emit <tool_call>{{...}}</tool_call> "
                    "to inspect files, draft your work product, and call signal_complete."
                ),
            },
            {"role": "user", "content": task.instruction},
        ]
        turns: list[SampledTurn] = []
        max_steps = min(self.config.max_steps, task.max_steps)

        for step_idx in range(max_steps):
            prompt_tokens = _encode_messages(tokenizer, messages)
            raw = self._sample_one(
                module,
                sampler,
                prompt_tokens,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                seed=seed + step_idx,
            )
            turn = _extract_sampled_turn(raw, prompt_tokens, tokenizer)
            turns.append(turn)
            messages.append({"role": "assistant", "content": turn.text})

            calls = parse_tool_calls(
                ConversationTurn(role="assistant", content=turn.text)
            )
            if not calls:
                break
            results = [sandbox.call_tool(c["name"], c["arguments"]) for c in calls]
            if sandbox.is_done or any(bool(r.get("done")) for r in results):
                break
            messages.append({"role": "user", "content": json.dumps(results)})

        final_text = turns[-1].text if turns else ""
        if scorer_fn is not None:
            reward, all_passed = scorer_fn(sandbox, final_text)
        else:
            reward, details = sandbox.verify(None, [{"assistant_content": final_text}])
            all_passed = bool(details.get("all_criteria_passed", False))
        return turns, float(reward), bool(all_passed)

    def train_client_matters(
        self,
        *,
        output_dir: Path,
        tasks: Sequence[ClientMatterTask] | None = None,
        scorer_fn: (
            Callable[[ClientMatterSandbox, str], tuple[float, bool]] | None
        ) = None,
    ) -> TinkerRLResult:
        """Run online rank-64 CISPO + Dr. GRPO RL on closed-universe Client Matters."""
        module, service = self._sdk()
        active_tasks = (
            list(tasks) if tasks is not None else default_client_matter_tasks()
        )
        if not active_tasks:
            raise ValueError("tasks must be non-empty")

        training = service.create_lora_training_client(
            base_model=self.config.base_model,
            rank=self.config.lora_rank,
        )
        tokenizer = self._tokenizer or training.get_tokenizer()
        loss_cfg = self.config.loss_fn_config()
        adam_cls = getattr(module, "AdamParams", None) or module.types.AdamParams

        round_summaries: list[TinkerRLRoundSummary] = []
        last_sampler_uri: str | None = None

        for round_idx in range(self.config.rounds):
            sampler, sampler_uri = self._sampling_client(
                service, training, f"stateset-rl-r{round_idx}"
            )
            last_sampler_uri = sampler_uri
            raw_datums: list[dict[str, Any]] = []
            round_rewards: list[float] = []
            round_passes = 0
            retained_groups = 0
            skipped_groups = 0

            for task_idx, task in enumerate(active_tasks):
                group_episodes: list[tuple[list[SampledTurn], float, bool]] = []
                for g_idx in range(self.config.rollout_group_size):
                    ep_seed = (
                        self.config.seed + round_idx * 10000 + task_idx * 100 + g_idx
                    )
                    group_episodes.append(
                        self._run_matter_episode(
                            module,
                            sampler,
                            tokenizer,
                            task,
                            seed=ep_seed,
                            scorer_fn=scorer_fn,
                        )
                    )
                rewards = [ep[1] for ep in group_episodes]
                round_rewards.extend(rewards)
                round_passes += sum(1 for ep in group_episodes if ep[2])
                advantages = compute_group_advantages(
                    rewards, mode=self.config.advantage_normalization
                )
                if all(abs(a) < 1e-12 for a in advantages):
                    skipped_groups += 1
                    continue
                retained_groups += 1
                for (turns, _rew, _passed), adv in zip(
                    group_episodes, advantages, strict=True
                ):
                    if abs(adv) < 1e-12:
                        continue
                    for turn in turns:
                        raw_datums.append(_build_turn_datum(turn, adv))

            norm_datums, trained_tokens = normalize_datums(
                raw_datums,
                self.config.loss_normalization,
                constant_length=self.config.max_tokens,
            )
            if norm_datums:
                for offset in range(0, len(norm_datums), self.config.microbatch_size):
                    chunk = norm_datums[offset : offset + self.config.microbatch_size]
                    tinker_batch = [
                        TinkerExecutor._datum(module, item) for item in chunk
                    ]
                    _invoke_forward_backward(
                        training,
                        tinker_batch,
                        loss_fn=self.config.loss_fn,
                        loss_fn_config=loss_cfg,
                    )
                _result(
                    training.optim_step(
                        adam_cls(learning_rate=self.config.learning_rate)
                    )
                )

            ep_count = len(round_rewards)
            round_summaries.append(
                TinkerRLRoundSummary(
                    round_index=round_idx,
                    episodes=ep_count,
                    retained_groups=retained_groups,
                    skipped_constant_groups=skipped_groups,
                    mean_reward=round(sum(round_rewards) / max(1, ep_count), 6),
                    all_pass_rate=round(round_passes / max(1, ep_count), 6),
                    trained_datums=len(norm_datums),
                    trained_tokens=trained_tokens,
                    loss_fn=self.config.loss_fn,
                    sampler_uri=sampler_uri,
                )
            )

        final_sampler = _path(
            _result(training.save_weights_for_sampler("stateset-rl-final-sampler"))
        )
        final_state = _path(_result(training.save_state("stateset-rl-final-state")))
        output_dir.mkdir(parents=True, exist_ok=True)
        pointer_path = output_dir / TINKER_POINTER
        atomic_json(
            pointer_path,
            {
                "provider": "tinker",
                "base_model": self.config.base_model,
                "lora_rank": self.config.lora_rank,
                "loss_fn": self.config.loss_fn,
                "advantage_normalization": self.config.advantage_normalization,
                "loss_normalization": self.config.loss_normalization,
                "sampler_uri": final_sampler or last_sampler_uri,
                "state_uri": final_state,
                "created_at": int(time.time()),
                "rounds": [r.to_dict() for r in round_summaries],
            },
        )
        return TinkerRLResult(
            base_model=self.config.base_model,
            lora_rank=self.config.lora_rank,
            loss_fn=self.config.loss_fn,
            advantage_normalization=self.config.advantage_normalization,
            loss_normalization=self.config.loss_normalization,
            sampler_uri=final_sampler,
            state_uri=final_state,
            pointer_path=str(pointer_path),
            rounds=round_summaries,
        )


__all__ = [
    "SampledTurn",
    "TinkerRLConfig",
    "TinkerRLResult",
    "TinkerRLRoundSummary",
    "TinkerRLRunner",
    "compute_group_advantages",
]
