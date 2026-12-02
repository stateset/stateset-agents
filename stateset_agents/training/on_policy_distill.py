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


__all__ = [
    "OPDConfig",
    "TreeRPOCreditResult",
    "TreeRolloutNode",
    "compute_hybrid_opd_advantages",
    "compute_teacher_logprobs_local",
    "compute_tree_rpo_credits",
    "create_openai_teacher_logprob_fn",
]
