"""On-Policy Reverse-KL Policy Distillation (OPD) & TreeRPO Branching Credit.

Implements two complementary dense-credit post-training primitives for AI agents:

1. **On-Policy Policy Distillation (OPD) & Hybrid RL+OPD:**
   Samples trajectories *on-policy* from the student inside verifiable sandboxes
   (eliminating SFT exposure bias), scores teacher log-probabilities on the
   student's exact tokens (via a local chunked teacher model or an SSRF-guarded
   vLLM/OpenAI echo-logprob teacher server), and forms dense per-token reverse-KL
   advantages optionally blended with verifiable RL/GiGPO advantages via Rust
   ``stateset_rl_core.compute_opd_reverse_kl_advantages``.

2. **Tree-Structured Branching Credit (TreeRPO / TreePO):**
   Propagates empirical expected returns bottom-up across prefix-sharing rollout
   trees and assigns exact zero-sum sibling-relative branch advantages at every
   decision fork via Rust ``stateset_rl_core.compute_tree_branch_advantages``.

Zero eager ``torch`` imports at module import time.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np


@dataclass(frozen=True)
class OPDConfig:
    """Configuration for On-Policy Reverse-KL Policy Distillation & Hybrid RL+OPD."""

    opd_coef: float = 1.0
    rl_coef: float = 1.0
    adv_clip: float = 5.0
    center_per_token: bool = False
    teacher_model: str | None = None
    teacher_base_url: str | None = None
    chunk_size: int = 256

    def __post_init__(self) -> None:
        if float(self.opd_coef) < 0.0:
            raise ValueError("opd_coef must be >= 0.0")
        if float(self.rl_coef) < 0.0:
            raise ValueError("rl_coef must be >= 0.0")
        if float(self.adv_clip) <= 0.0:
            raise ValueError("adv_clip must be > 0.0")
        if int(self.chunk_size) < 1:
            raise ValueError("chunk_size must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TreeRolloutNode:
    """Single node in a prefix-sharing agentic rollout tree (TreeRPO)."""

    node_id: int
    parent_id: int  # -1 for root node(s)
    reward: float = 0.0
    is_leaf: bool = False
    token_span: tuple[int, int] | None = None
    label: str = ""


@dataclass(frozen=True)
class TreeRPOCreditResult:
    """Structured TreeRPO bottom-up values, sibling advantages, and sharing stats."""

    node_values: tuple[float, ...]
    node_advantages: tuple[float, ...]
    branch_point_count: int
    leaf_count: int
    max_depth: int
    prefix_sharing_savings: float
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_values": [round(v, 6) for v in self.node_values],
            "node_advantages": [round(a, 6) for a in self.node_advantages],
            "branch_point_count": self.branch_point_count,
            "leaf_count": self.leaf_count,
            "max_depth": self.max_depth,
            "prefix_sharing_savings": round(self.prefix_sharing_savings, 6),
            "rust_accelerated": self.rust_accelerated,
        }


def compute_hybrid_opd_advantages(
    student_logprobs: np.ndarray | list[list[float]],
    teacher_logprobs: np.ndarray | list[list[float]],
    mask: np.ndarray | list[list[float]] | None = None,
    *,
    rl_advantages: np.ndarray | list[list[float]] | list[float] | None = None,
    config: OPDConfig | None = None,
    opd_coef: float | None = None,
    rl_coef: float | None = None,
    adv_clip: float | None = None,
    center_per_token: bool | None = None,
) -> dict[str, Any]:
    """Compute dense per-token OPD reverse-KL advantages (+ optional verifiable RL blend)."""
    from stateset_agents.core import rust_accelerator

    cfg = config or OPDConfig()
    eff_opd = float(cfg.opd_coef if opd_coef is None else opd_coef)
    eff_rl = float(cfg.rl_coef if rl_coef is None else rl_coef)
    eff_clip = float(cfg.adv_clip if adv_clip is None else adv_clip)
    eff_center = bool(
        cfg.center_per_token if center_per_token is None else center_per_token
    )
    rl_in = (
        np.asarray(rl_advantages, dtype=np.float64)
        if rl_advantages is not None
        else None
    )
    mask_in = np.asarray(mask, dtype=np.float64) if mask is not None else None
    return rust_accelerator.compute_opd_reverse_kl_advantages(
        np.asarray(student_logprobs, dtype=np.float64),
        np.asarray(teacher_logprobs, dtype=np.float64),
        mask_in,
        rl_advantages=rl_in,
        opd_coef=eff_opd,
        rl_coef=eff_rl,
        adv_clip=eff_clip,
        center_per_token=eff_center,
    )


def compute_teacher_logprobs_local(
    teacher_model: Any,
    input_ids: Any,
    response_mask: Any,
    *,
    chunk_size: int = 256,
) -> Any:
    """Score per-token teacher log-probs ``[B, T-1]`` without gradients or full logit OOM.

    Automatically uses memory-efficient chunked LM-head projection when the teacher
    exposes ``lm_head`` + backbone, and falls back cleanly to standard ``gather_token_logprobs``.
    """
    import torch

    from stateset_agents.training.chunked_rl_loss import (
        chunked_gather_token_logprobs,
        extract_lm_head_and_backbone,
    )
    from stateset_agents.training.rl_losses import gather_token_logprobs

    was_training = bool(getattr(teacher_model, "training", False))
    teacher_model.eval()
    try:
        try:
            t_device = next(teacher_model.parameters()).device
        except StopIteration:
            t_device = input_ids.device

        ids = input_ids.to(t_device)
        mask = response_mask.to(t_device)
        with torch.no_grad():
            parts = extract_lm_head_and_backbone(teacher_model)
            if parts is not None:
                backbone, lm_weight, lm_bias = parts
                out = backbone(ids)
                hidden = (
                    out.last_hidden_state
                    if hasattr(out, "last_hidden_state")
                    else (out[0] if isinstance(out, tuple) else out)
                )
                t_lp, _ = chunked_gather_token_logprobs(
                    hidden,
                    lm_weight,
                    ids,
                    mask,
                    lm_head_bias=lm_bias,
                    chunk_size=int(chunk_size),
                    use_checkpointing=False,
                    return_entropy=False,
                )
            else:
                out_fb = teacher_model(ids)
                logits = out_fb.logits if hasattr(out_fb, "logits") else out_fb
                t_lp, _ = gather_token_logprobs(logits, ids, mask)
        return t_lp.detach().to(device=input_ids.device, dtype=torch.float32)
    finally:
        if was_training:
            teacher_model.train()


def _validate_teacher_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"teacher_base_url must be a valid http(s) URL, got {base_url!r}"
        )
    host = (parsed.hostname or "").lower()
    is_local = host in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme == "http" and not is_local:
        raise ValueError(
            "Plaintext HTTP teacher_base_url is only allowed on localhost/loopback; "
            "use HTTPS for remote teacher servers."
        )
    return cleaned


def create_openai_teacher_logprob_fn(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> Callable[[Sequence[int]], list[float]]:
    """Build an SSRF-guarded vLLM/OpenAI echo-logprob scorer for remote teacher OPD.

    Calls ``POST {base_url}/completions`` with ``prompt=<token_ids>, echo=True,
    max_tokens=0, logprobs=1`` so a small student can distill on-policy from a
    disaggregated frontier teacher (e.g. Amazon Ergo 1.1T or Muse Spark 816B).
    """
    root = _validate_teacher_url(base_url)
    endpoint = root if root.endswith("/completions") else f"{root}/completions"
    token = (
        api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY")
    )

    def _score_tokens(input_ids: Sequence[int]) -> list[float]:
        import httpx

        ids = [int(x) for x in input_ids]
        if len(ids) < 2:
            return []
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        payload = {
            "model": model,
            "prompt": ids,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }
        with httpx.Client(timeout=float(timeout)) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("Teacher echo-logprobs response missing choices[0]")
        lp_block = choices[0].get("logprobs") or {}
        raw_lps = lp_block.get("token_logprobs") or []
        # Echo logprobs start with None for BOS/token 0; drop position 0 to align with [1:]
        aligned = [float(x) if x is not None else 0.0 for x in raw_lps[1:]]
        target_len = len(ids) - 1
        if len(aligned) < target_len:
            aligned.extend([0.0] * (target_len - len(aligned)))
        return aligned[:target_len]

    return _score_tokens


def compute_tree_rpo_credits(
    nodes: Sequence[TreeRolloutNode] | Sequence[dict[str, Any]],
    *,
    gamma: float = 1.0,
    normalize_std: bool = False,
    leave_one_out: bool = False,
) -> TreeRPOCreditResult:
    """Compute TreeRPO bottom-up expected values & sibling-relative branch advantages."""
    from stateset_agents.core import rust_accelerator

    parent_ids: list[int] = []
    node_rewards: list[float] = []
    is_leaf: list[bool] = []

    for item in nodes:
        if isinstance(item, TreeRolloutNode):
            parent_ids.append(int(item.parent_id))
            node_rewards.append(float(item.reward))
            is_leaf.append(bool(item.is_leaf))
        else:
            parent_ids.append(int(item.get("parent_id", -1)))
            node_rewards.append(float(item.get("reward", 0.0)))
            is_leaf.append(bool(item.get("is_leaf", False)))

    raw = rust_accelerator.compute_tree_branch_advantages(
        parent_ids,
        node_rewards,
        is_leaf,
        gamma=float(gamma),
        normalize_std=bool(normalize_std),
        leave_one_out=bool(leave_one_out),
    )
    return TreeRPOCreditResult(
        node_values=tuple(float(v) for v in raw["node_values"]),
        node_advantages=tuple(float(a) for a in raw["node_advantages"]),
        branch_point_count=int(raw["branch_point_count"]),
        leaf_count=int(raw["leaf_count"]),
        max_depth=int(raw["max_depth"]),
        prefix_sharing_savings=float(raw["prefix_sharing_savings"]),
        rust_accelerated=bool(raw["rust_accelerated"]),
    )


@dataclass(frozen=True)
class SDPOConfig:
    """Configuration for Zero-Teacher Self-Distilled Policy Optimization (SDPO).

    SDPO eliminates the separate external teacher checkpoint required by OPD by
    scoring the student's own on-policy tokens under a frozen self-teacher view
    conditioned on privileged hindsight feedback (rubric failures, tool errors,
    or verifier diagnostics).
    """

    sdpo_coef: float = 1.0
    rl_coef: float = 1.0
    adv_clip: float = 5.0
    center_per_token: bool = False
    chunk_size: int = 256

    def __post_init__(self) -> None:
        if float(self.sdpo_coef) < 0.0:
            raise ValueError("sdpo_coef must be >= 0.0")
        if float(self.rl_coef) < 0.0:
            raise ValueError("rl_coef must be >= 0.0")
        if float(self.adv_clip) <= 0.0:
            raise ValueError("adv_clip must be > 0.0")
        if int(self.chunk_size) < 1:
            raise ValueError("chunk_size must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_hindsight_feedback(
    failed_criteria: Sequence[str],
    *,
    passed_criteria: Sequence[str] = (),
    hint_text: str = "",
) -> str:
    """Format concise privileged verifier hindsight feedback for self-teacher SDPO."""
    lines = [
        "[PRIVILEGED HINDSIGHT FEEDBACK FOR SELF-TEACHER CONDITIONING]",
    ]
    failed_clean = [str(c).strip() for c in failed_criteria if str(c).strip()]
    passed_clean = [str(c).strip() for c in passed_criteria if str(c).strip()]
    if failed_clean:
        lines.append("Missed rubric requirements to satisfy:")
        for item in failed_clean:
            lines.append(f"- {item}")
    else:
        lines.append(
            "All rubric criteria satisfied; preserve exact verified reasoning."
        )
    if passed_clean:
        lines.append(
            f"Already satisfied ({len(passed_clean)}): {', '.join(passed_clean[:6])}"
        )
    if hint_text.strip():
        lines.append(f"Verifier hint: {hint_text.strip()}")
    return "\n".join(lines)


def compute_sdpo_hindsight_logprobs(
    student_model: Any,
    student_response_mask: Any,
    hindsight_input_ids: Any,
    hindsight_response_mask: Any,
    *,
    chunk_size: int = 256,
) -> Any:
    """Score student response tokens under the student's own hindsight-conditioned snapshot.

    Uses ``student_model`` itself in ``eval()`` + ``torch.no_grad()`` (zero external
    teacher model!), computes chunked log-probabilities over ``hindsight_input_ids``
    (which carries a longer privileged hindsight prompt prefix before the exact same
    response tokens), and aligns the active response log-probabilities back onto
    ``student_response_mask[:, 1:]`` with shape ``[B, T_student - 1]``.
    """
    import torch

    bsz, stu_len = int(student_response_mask.shape[0]), int(
        student_response_mask.shape[1]
    )
    if (
        int(hindsight_input_ids.shape[0]) != bsz
        or int(hindsight_response_mask.shape[0]) != bsz
    ):
        raise ValueError(
            "Batch size mismatch between student_response_mask and hindsight tensors"
        )
    if stu_len < 2 or int(hindsight_input_ids.shape[1]) < 2:
        raise ValueError("Sequences must contain at least 2 tokens for SDPO scoring")

    raw_hind_lp = compute_teacher_logprobs_local(
        student_model,
        hindsight_input_ids,
        hindsight_response_mask,
        chunk_size=int(chunk_size),
    )
    aligned = torch.zeros(
        (bsz, stu_len - 1),
        dtype=torch.float32,
        device=student_response_mask.device,
    )
    stu_shift = student_response_mask[:, 1:] > 0.5
    hind_shift = hindsight_response_mask[:, 1:] > 0.5
    for idx in range(bsz):
        stu_pos = torch.nonzero(stu_shift[idx], as_tuple=False).squeeze(-1)
        hind_pos = torch.nonzero(hind_shift[idx], as_tuple=False).squeeze(-1)
        if int(stu_pos.numel()) != int(hind_pos.numel()):
            raise ValueError(
                f"SDPO response token count mismatch on sample {idx}: "
                f"student has {int(stu_pos.numel())} active tokens vs "
                f"hindsight {int(hind_pos.numel())}."
            )
        if int(stu_pos.numel()) > 0:
            aligned[idx, stu_pos] = raw_hind_lp[idx, hind_pos].to(
                device=aligned.device, dtype=torch.float32
            )
    return aligned


@dataclass(frozen=True)
class BranchingTreeRolloutResult:
    """Complete entropy-guided branching TreeRPO rollout tree and bottom-up credits."""

    nodes: tuple[TreeRolloutNode, ...]
    credits: TreeRPOCreditResult
    fork_turn_indices: tuple[int, ...]
    turn_uncertainties: tuple[float, ...]
    leaf_rewards: tuple[float, ...]
    leaf_node_ids: tuple[int, ...]
    branch_payloads: tuple[Any, ...]
    fork_prefix_savings_est: float
    rust_accelerated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": len(self.nodes),
            "fork_turn_indices": list(self.fork_turn_indices),
            "turn_uncertainties": [round(u, 6) for u in self.turn_uncertainties],
            "leaf_rewards": [round(r, 6) for r in self.leaf_rewards],
            "leaf_node_ids": list(self.leaf_node_ids),
            "fork_prefix_savings_est": round(self.fork_prefix_savings_est, 6),
            "credits": self.credits.to_dict(),
            "rust_accelerated": self.rust_accelerated,
        }


def collect_branching_tree_rollouts(
    sandbox: Any,
    *,
    pilot_rollout_fn: Callable[[Any], dict[str, Any]],
    branch_rollout_fn: Callable[[Any, int, int], dict[str, Any]],
    branch_factor: int = 2,
    max_forks: int = 1,
    min_uncertainty: float = 0.5,
    gamma: float = 1.0,
    normalize_std: bool = False,
    leave_one_out: bool = False,
) -> BranchingTreeRolloutResult:
    """Collect entropy-guided prefix-sharing TreeRPO rollouts via sandbox snapshotting.

    1. Runs a pilot episode on ``sandbox.clone()`` capturing per-turn token entropies
       and pre-turn sandbox snapshots.
    2. Invokes Rust ``v0.5.0`` :func:`select_entropy_fork_points` to pinpoint the
       highest-uncertainty decision turns.
    3. Restores isolated sibling sandboxes via ``type(sandbox).from_snapshot(...)``
       at each selected fork point, executes ``branch_factor - 1`` sibling
       continuations alongside the pilot branch, and computes exact bottom-up
       TreeRPO values & zero-sum sibling advantages via Rust
       :func:`compute_tree_branch_advantages`.
    """
    from stateset_agents.core import rust_accelerator

    if int(branch_factor) < 2:
        raise ValueError("branch_factor must be >= 2")
    if int(max_forks) < 1:
        raise ValueError("max_forks must be >= 1")

    pilot_sb = sandbox.clone()
    pilot = pilot_rollout_fn(pilot_sb)
    turn_entropies: list[list[float]] = [
        [float(v) for v in row] for row in (pilot.get("turn_entropies") or [])
    ]
    turn_snapshots: list[dict[str, Any]] = list(pilot.get("turn_snapshots") or [])
    num_turns = len(turn_entropies)
    if num_turns == 0:
        raise ValueError(
            "pilot_rollout_fn must return at least one turn in 'turn_entropies'"
        )
    if len(turn_snapshots) != num_turns:
        raise ValueError(
            f"pilot_rollout_fn turn_snapshots length ({len(turn_snapshots)}) "
            f"must match turn_entropies length ({num_turns})"
        )

    raw_pilot_rewards = list(pilot.get("turn_rewards") or [])
    pilot_terminal = float(pilot.get("terminal_reward", 0.0))
    pilot_labels = list(pilot.get("turn_labels") or [])
    pilot_payload = pilot.get("payload")

    # Flatten per-turn token entropies into contiguous [1, total_tokens] + turn_spans
    flat_entropies: list[float] = []
    turn_spans: list[tuple[int, int]] = []
    for row in turn_entropies:
        start = len(flat_entropies)
        if row:
            flat_entropies.extend(row)
        else:
            flat_entropies.append(0.0)
        turn_spans.append((start, len(flat_entropies)))

    u_arr = np.asarray([flat_entropies], dtype=np.float64)
    mask_arr = np.ones_like(u_arr, dtype=np.float64)
    fork_res = rust_accelerator.select_entropy_fork_points(
        u_arr,
        mask_arr,
        [turn_spans],
        max_forks_per_episode=int(max_forks),
        min_uncertainty=float(min_uncertainty),
    )
    fork_indices = tuple(int(i) for i in (fork_res["fork_turn_indices"][0] or []))
    turn_uncertainties = tuple(
        float(u) for u in (fork_res["turn_mean_uncertainty"][0] or [])
    )
    fork_savings_est = float(fork_res["mean_prefix_reuse_fraction"])

    # Node 0 is the shared root state before turn 0; pilot turn t is node t + 1
    nodes: list[TreeRolloutNode] = [
        TreeRolloutNode(
            node_id=0, parent_id=-1, reward=0.0, is_leaf=False, label="root"
        )
    ]
    for t_idx in range(num_turns):
        is_last = t_idx == num_turns - 1
        step_r = (
            pilot_terminal
            if is_last
            else (
                float(raw_pilot_rewards[t_idx])
                if t_idx < len(raw_pilot_rewards)
                else 0.0
            )
        )
        lbl = (
            str(pilot_labels[t_idx])
            if t_idx < len(pilot_labels)
            else f"pilot_turn_{t_idx}"
        )
        nodes.append(
            TreeRolloutNode(
                node_id=t_idx + 1,
                parent_id=t_idx,
                reward=step_r,
                is_leaf=is_last,
                label=lbl,
            )
        )

    leaf_rewards: list[float] = [pilot_terminal]
    leaf_node_ids: list[int] = [num_turns]
    branch_payloads: list[Any] = [pilot_payload]

    sb_cls = type(sandbox)
    extra_siblings = int(branch_factor) - 1
    for fork_t in fork_indices:
        # State immediately before fork_t is node index `fork_t`
        parent_node_id = int(fork_t)
        snap = turn_snapshots[fork_t]
        for b_idx in range(extra_siblings):
            branch_sb = sb_cls.from_snapshot(
                sandbox.task,
                snap,
                reward_config=getattr(sandbox, "reward_config", None),
                judge=getattr(sandbox, "judge", None),
            )
            br = branch_rollout_fn(branch_sb, fork_t, b_idx)
            br_terminal = float(br.get("terminal_reward", 0.0))
            br_step_rewards = [float(r) for r in (br.get("turn_rewards") or [])]
            br_labels = [str(s) for s in (br.get("turn_labels") or [])]
            n_steps = max(1, len(br_step_rewards), len(br_labels))
            cur_parent = parent_node_id
            for step_i in range(n_steps):
                is_last = step_i == n_steps - 1
                nid = len(nodes)
                step_r = (
                    br_terminal
                    if is_last
                    else (
                        br_step_rewards[step_i]
                        if step_i < len(br_step_rewards)
                        else 0.0
                    )
                )
                lbl = (
                    br_labels[step_i]
                    if step_i < len(br_labels)
                    else f"fork{fork_t}_b{b_idx}_s{step_i}"
                )
                nodes.append(
                    TreeRolloutNode(
                        node_id=nid,
                        parent_id=cur_parent,
                        reward=step_r,
                        is_leaf=is_last,
                        label=lbl,
                    )
                )
                cur_parent = nid
            leaf_rewards.append(br_terminal)
            leaf_node_ids.append(cur_parent)
            branch_payloads.append(br.get("payload"))

    credits = compute_tree_rpo_credits(
        nodes,
        gamma=float(gamma),
        normalize_std=bool(normalize_std),
        leave_one_out=bool(leave_one_out),
    )
    return BranchingTreeRolloutResult(
        nodes=tuple(nodes),
        credits=credits,
        fork_turn_indices=fork_indices,
        turn_uncertainties=turn_uncertainties,
        leaf_rewards=tuple(leaf_rewards),
        leaf_node_ids=tuple(leaf_node_ids),
        branch_payloads=tuple(branch_payloads),
        fork_prefix_savings_est=fork_savings_est,
        rust_accelerated=bool(
            credits.rust_accelerated and fork_res["rust_accelerated"]
        ),
    )


__all__ = [
    "BranchingTreeRolloutResult",
    "OPDConfig",
    "SDPOConfig",
    "TreeRPOCreditResult",
    "TreeRolloutNode",
    "build_hindsight_feedback",
    "collect_branching_tree_rollouts",
    "compute_hybrid_opd_advantages",
    "compute_sdpo_hindsight_logprobs",
    "compute_teacher_logprobs_local",
    "compute_tree_rpo_credits",
    "create_openai_teacher_logprob_fn",
]
