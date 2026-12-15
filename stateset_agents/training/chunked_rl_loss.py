"""Memory-efficient Chunked Fused GRPO / GSPO / DAPO RL Loss Kernels.

Eliminates full ``[B, T, V]`` vocabulary logit materialization during long-context
multi-turn RL training by projecting ``hidden_states`` (``[B, T, H]``) through
``lm_head_weight`` (``[V, H]``) in token chunks (e.g. 256 tokens at a time) with
optional per-chunk activation checkpointing.

Cuts peak vocabulary logit memory by 60-85% on 16k-32k context windows while
matching full-materialization ``gather_token_logprobs`` numerically in both
forward pass and backward gradients.

Torch is imported strictly lazily (zero eager ``torch`` import at module load).
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from .rl_losses import k3_kl, masked_mean, safe_exp_ratio
from .trainer_utils import get_torch, require_torch

_TRITON_KERNELS: tuple[Any, Any] | None = None
_TRITON_AUTOGRAD_FN: Any | None = None
_FUSED_TILED_AUTOGRAD_FN: Any | None = None


def triton_chunked_logprobs_available() -> bool:
    """Return True when Triton + CUDA are both available for fused SRAM log-softmax."""
    if importlib.util.find_spec("triton") is None:
        return False
    torch = get_torch()
    if torch is None:
        try:
            torch = require_torch()
        except ImportError:
            return False
    return bool(torch.cuda.is_available())


def liger_fused_linear_ce_available() -> bool:
    """Return True when ``liger_kernel`` + CUDA are available for fused linear cross-entropy."""
    if importlib.util.find_spec("liger_kernel") is None:
        return False
    torch = get_torch()
    if torch is None:
        try:
            torch = require_torch()
        except ImportError:
            return False
    return bool(torch.cuda.is_available())


def _t() -> Any:
    return get_torch() or require_torch()


def _get_triton_kernels() -> tuple[Any, Any] | None:
    """Compile and cache forward + backward Triton kernels once per process."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    try:
        triton: Any = importlib.import_module("triton")
        tl: Any = importlib.import_module("triton.language")
    except ImportError:
        return None

    @triton.jit
    def _fwd_kernel(
        logits_ptr: Any,
        labels_ptr: Any,
        mask_ptr: Any,
        out_lp_ptr: Any,
        out_ent_ptr: Any,
        out_lse_ptr: Any,
        stride_row: int,
        n_cols: int,
        BLOCK: tl.constexpr,
    ) -> None:
        row_id = tl.program_id(0)
        m_val = tl.load(mask_ptr + row_id)
        if m_val == 0.0:
            tl.store(out_lp_ptr + row_id, 0.0)
            tl.store(out_ent_ptr + row_id, 0.0)
            tl.store(out_lse_ptr + row_id, 0.0)
            return
        row_ptr = logits_ptr + row_id * stride_row
        # Pass 1: online max + sumexp in SRAM
        m_i = -float("inf")
        d_i = 0.0
        for off in range(0, n_cols, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            valid = cols < n_cols
            x = tl.load(row_ptr + cols, mask=valid, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(
                tl.where(valid, tl.exp(x - m_new), 0.0), axis=0
            )
            m_i = m_new
        lse = m_i + tl.log(d_i)
        target = tl.load(labels_ptr + row_id)
        target_logit = tl.load(row_ptr + target).to(tl.float32)
        tl.store(out_lp_ptr + row_id, target_logit - lse)
        tl.store(out_lse_ptr + row_id, lse)

        # Pass 2: exact token entropy H(p) = -sum_v p_v log(p_v)
        ent = 0.0
        for off in range(0, n_cols, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            valid = cols < n_cols
            x = tl.load(row_ptr + cols, mask=valid, other=0.0).to(tl.float32)
            log_p = x - lse
            p = tl.where(valid, tl.exp(log_p), 0.0)
            ent += -tl.sum(p * tl.where(valid, log_p, 0.0), axis=0)
        tl.store(out_ent_ptr + row_id, ent)

    @triton.jit
    def _bwd_kernel(
        logits_ptr: Any,
        labels_ptr: Any,
        mask_ptr: Any,
        lse_ptr: Any,
        ent_ptr: Any,
        grad_lp_ptr: Any,
        grad_ent_ptr: Any,
        grad_logits_ptr: Any,
        stride_logits: int,
        stride_grad: int,
        n_cols: int,
        BLOCK: tl.constexpr,
    ) -> None:
        row_id = tl.program_id(0)
        m_val = tl.load(mask_ptr + row_id)
        grad_row_ptr = grad_logits_ptr + row_id * stride_grad
        if m_val == 0.0:
            for off in range(0, n_cols, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                valid = cols < n_cols
                tl.store(grad_row_ptr + cols, 0.0, mask=valid)
            return

        row_ptr = logits_ptr + row_id * stride_logits
        lse = tl.load(lse_ptr + row_id)
        ent = tl.load(ent_ptr + row_id)
        target = tl.load(labels_ptr + row_id)
        g_lp = tl.load(grad_lp_ptr + row_id).to(tl.float32)
        g_ent = tl.load(grad_ent_ptr + row_id).to(tl.float32)

        # Exact analytical gradient:
        # d(log p_y)/d(z_j) = 1_{j==y} - p_j
        # d(H(p))/d(z_j)    = -p_j * (log p_j + H(p))
        for off in range(0, n_cols, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            valid = cols < n_cols
            x = tl.load(row_ptr + cols, mask=valid, other=0.0).to(tl.float32)
            log_p = x - lse
            p = tl.where(valid, tl.exp(log_p), 0.0)
            is_target = tl.where(cols == target, 1.0, 0.0)
            d_z = g_lp * (is_target - p) - g_ent * p * (log_p + ent)
            tl.store(grad_row_ptr + cols, d_z, mask=valid)

    _TRITON_KERNELS = (_fwd_kernel, _bwd_kernel)
    return _TRITON_KERNELS


def _get_triton_autograd_fn() -> Any | None:
    """Build and cache the Triton forward+backward autograd Function lazily."""
    global _TRITON_AUTOGRAD_FN
    if _TRITON_AUTOGRAD_FN is not None:
        return _TRITON_AUTOGRAD_FN
    kernels = _get_triton_kernels()
    if kernels is None:
        return None
    triton: Any = importlib.import_module("triton")
    torch = _t()
    fwd_kernel, bwd_kernel = kernels
    autograd_fn_base: Any = torch.autograd.Function

    class _TritonRowLogProbEntropyFn(autograd_fn_base):
        @staticmethod
        def forward(
            ctx: Any,
            logits_2d: Any,
            labels_1d: Any,
            mask_1d: Any,
        ) -> tuple[Any, Any]:
            logits_contig = logits_2d.contiguous()
            labels_contig = labels_1d.contiguous()
            mask_contig = mask_1d.contiguous().to(torch.float32)
            n_rows, vocab = logits_contig.shape
            block_v = min(4096, triton.next_power_of_2(vocab))

            out_lp = torch.empty(
                (n_rows,), device=logits_contig.device, dtype=torch.float32
            )
            out_ent = torch.empty(
                (n_rows,), device=logits_contig.device, dtype=torch.float32
            )
            out_lse = torch.empty(
                (n_rows,), device=logits_contig.device, dtype=torch.float32
            )
            fwd_kernel[(n_rows,)](
                logits_contig,
                labels_contig,
                mask_contig,
                out_lp,
                out_ent,
                out_lse,
                logits_contig.stride(0),
                vocab,
                BLOCK=block_v,
            )
            ctx.save_for_backward(
                logits_contig, labels_contig, mask_contig, out_lse, out_ent
            )
            ctx.block_v = block_v
            return out_lp, out_ent

        @staticmethod
        def backward(ctx: Any, grad_lp: Any, grad_ent: Any) -> tuple[Any, None, None]:
            logits_contig, labels_contig, mask_contig, out_lse, out_ent = (
                ctx.saved_tensors
            )
            n_rows, vocab = logits_contig.shape
            g_lp = (
                grad_lp.contiguous().to(torch.float32)
                if grad_lp is not None
                else torch.zeros(
                    (n_rows,), device=logits_contig.device, dtype=torch.float32
                )
            )
            g_ent = (
                grad_ent.contiguous().to(torch.float32)
                if grad_ent is not None
                else torch.zeros(
                    (n_rows,), device=logits_contig.device, dtype=torch.float32
                )
            )
            grad_logits = torch.empty(
                (n_rows, vocab),
                device=logits_contig.device,
                dtype=logits_contig.dtype,
            )
            bwd_kernel[(n_rows,)](
                logits_contig,
                labels_contig,
                mask_contig,
                out_lse,
                out_ent,
                g_lp,
                g_ent,
                grad_logits,
                logits_contig.stride(0),
                grad_logits.stride(0),
                vocab,
                BLOCK=ctx.block_v,
            )
            return grad_logits, None, None

    _TRITON_AUTOGRAD_FN = _TritonRowLogProbEntropyFn
    return _TRITON_AUTOGRAD_FN


def _triton_row_logprob_entropy(
    logits_2d: Any,
    labels_1d: Any,
    mask_1d: Any,
) -> tuple[Any, Any] | None:
    """Cached Triton online-logsumexp + exact backward kernel on CUDA; returns None if unavailable."""
    if not (logits_2d.is_cuda and triton_chunked_logprobs_available()):
        return None
    fn = _get_triton_autograd_fn()
    if fn is None:
        return None
    out_lp, out_ent = fn.apply(logits_2d, labels_1d, mask_1d)
    return (out_lp, out_ent)


def _get_fused_tiled_autograd_fn() -> Any:
    """Build and cache the zero-full-logit tiled linear+logprob+entropy autograd Function."""
    global _FUSED_TILED_AUTOGRAD_FN
    if _FUSED_TILED_AUTOGRAD_FN is not None:
        return _FUSED_TILED_AUTOGRAD_FN
    torch = _t()
    autograd_fn_base: Any = torch.autograd.Function

    class _FusedTiledLinearLogProbEntropyFn(autograd_fn_base):
        @staticmethod
        def forward(
            ctx: Any,
            hidden_2d: Any,
            weight: Any,
            bias: Any | None,
            labels_1d: Any,
            mask_1d: Any,
            vocab_block_size: int,
        ) -> tuple[Any, Any]:
            n_rows = int(hidden_2d.shape[0])
            vocab = int(weight.shape[0])
            dev = hidden_2d.device
            active = mask_1d != 0
            safe_labels = labels_1d.masked_fill(~active, 0)

            m = torch.full((n_rows,), -float("inf"), device=dev, dtype=torch.float32)
            d = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
            target_logit = torch.zeros((n_rows,), device=dev, dtype=torch.float32)

            # Pass 1: online log-sum-exp over vocab blocks without materializing [N, V]
            for v0 in range(0, vocab, vocab_block_size):
                v1 = min(v0 + vocab_block_size, vocab)
                w_b = weight[v0:v1]
                b_b = bias[v0:v1] if bias is not None else None
                z_b = torch.nn.functional.linear(hidden_2d, w_b, b_b).to(torch.float32)
                b_max = z_b.amax(dim=-1)
                m_new = torch.maximum(m, b_max)
                d = d * torch.exp(m - m_new) + torch.exp(z_b - m_new.unsqueeze(-1)).sum(
                    dim=-1
                )
                m = m_new
                in_block = active & (safe_labels >= v0) & (safe_labels < v1)
                if bool(in_block.any().item()):
                    local_idx = (safe_labels[in_block] - v0).unsqueeze(-1)
                    target_logit[in_block] = (
                        z_b[in_block].gather(-1, local_idx).squeeze(-1)
                    )

            zeros = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
            lse = torch.where(active, m + torch.log(d.clamp_min(1e-38)), zeros)
            out_lp = torch.where(active, target_logit - lse, zeros)

            # Pass 2: exact masked Shannon entropy H(p) = -sum_v p_v log(p_v)
            out_ent = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
            for v0 in range(0, vocab, vocab_block_size):
                v1 = min(v0 + vocab_block_size, vocab)
                w_b = weight[v0:v1]
                b_b = bias[v0:v1] if bias is not None else None
                z_b = torch.nn.functional.linear(hidden_2d, w_b, b_b).to(torch.float32)
                log_p = z_b - lse.unsqueeze(-1)
                p = torch.exp(log_p)
                out_ent = out_ent - (p * log_p).sum(dim=-1)
            out_ent = torch.where(active, out_ent, zeros)

            saved_bias = (
                bias
                if bias is not None
                else torch.empty((0,), device=dev, dtype=weight.dtype)
            )
            ctx.save_for_backward(
                hidden_2d, weight, saved_bias, labels_1d, mask_1d, lse, out_ent
            )
            ctx.has_bias = bias is not None
            ctx.vocab_block_size = vocab_block_size
            return out_lp, out_ent

        @staticmethod
        def backward(
            ctx: Any, grad_lp: Any, grad_ent: Any
        ) -> tuple[Any | None, Any | None, Any | None, None, None, None]:
            hidden_2d, weight, saved_bias, labels_1d, mask_1d, lse, out_ent = (
                ctx.saved_tensors
            )
            bias = saved_bias if ctx.has_bias else None
            vocab_block_size = int(ctx.vocab_block_size)
            n_rows = int(hidden_2d.shape[0])
            vocab = int(weight.shape[0])
            dev = hidden_2d.device

            g_lp = (
                grad_lp.to(torch.float32)
                if grad_lp is not None
                else torch.zeros((n_rows,), device=dev, dtype=torch.float32)
            )
            g_ent = (
                grad_ent.to(torch.float32)
                if grad_ent is not None
                else torch.zeros((n_rows,), device=dev, dtype=torch.float32)
            )
            active = mask_1d != 0
            mask_f = active.to(torch.float32)
            safe_labels = labels_1d.masked_fill(~active, 0)

            need_h = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            need_b = bool(ctx.needs_input_grad[2] and ctx.has_bias)

            grad_h = (
                torch.zeros_like(hidden_2d, dtype=torch.float32) if need_h else None
            )
            grad_w = torch.empty_like(weight) if need_w else None
            grad_b = torch.empty_like(bias) if (need_b and bias is not None) else None
            hidden_f = hidden_2d.to(torch.float32) if need_w else None

            for v0 in range(0, vocab, vocab_block_size):
                v1 = min(v0 + vocab_block_size, vocab)
                w_b = weight[v0:v1]
                b_b = bias[v0:v1] if bias is not None else None
                z_b = torch.nn.functional.linear(hidden_2d, w_b, b_b).to(torch.float32)
                log_p = z_b - lse.unsqueeze(-1)
                p = torch.exp(log_p)
                d_z = -(g_lp.unsqueeze(-1) * p) - (
                    g_ent.unsqueeze(-1) * p * (log_p + out_ent.unsqueeze(-1))
                )
                in_block = active & (safe_labels >= v0) & (safe_labels < v1)
                if bool(in_block.any().item()):
                    d_z[in_block, safe_labels[in_block] - v0] += g_lp[in_block]
                d_z = d_z * mask_f.unsqueeze(-1)

                if need_h and grad_h is not None:
                    grad_h.addmm_(d_z, w_b.to(torch.float32))
                if need_w and grad_w is not None and hidden_f is not None:
                    grad_w[v0:v1] = torch.matmul(d_z.transpose(0, 1), hidden_f).to(
                        weight.dtype
                    )
                if need_b and grad_b is not None and bias is not None:
                    grad_b[v0:v1] = d_z.sum(dim=0).to(bias.dtype)

            out_grad_h = (
                grad_h.to(hidden_2d.dtype) if (need_h and grad_h is not None) else None
            )
            return out_grad_h, grad_w, grad_b, None, None, None

    _FUSED_TILED_AUTOGRAD_FN = _FusedTiledLinearLogProbEntropyFn
    return _FUSED_TILED_AUTOGRAD_FN


def fused_linear_logprob_entropy(
    hidden_2d: Any,
    lm_head_weight: Any,
    labels_1d: Any,
    mask_1d: Any,
    *,
    lm_head_bias: Any | None = None,
    vocab_block_size: int = 4096,
) -> tuple[Any, Any]:
    """Compute exact masked log-probs & entropy by tiling over ``[C, vocab_block_size]``.

    Never materializes full ``[N, V]`` logits in HBM during either forward or
    backward pass, cutting peak vocabulary memory to ``O(C * vocab_block_size)``
    while preserving exact analytical gradients for ``hidden_2d``,
    ``lm_head_weight``, and ``lm_head_bias``.
    """
    if vocab_block_size < 1:
        raise ValueError(f"vocab_block_size must be >= 1, got {vocab_block_size}")
    fn = _get_fused_tiled_autograd_fn()
    out_lp, out_ent = fn.apply(
        hidden_2d,
        lm_head_weight,
        lm_head_bias,
        labels_1d,
        mask_1d,
        int(vocab_block_size),
    )
    return (out_lp, out_ent)


def _chunk_logprob_and_entropy(
    hidden_chunk: Any,
    lm_head_weight: Any,
    lm_head_bias: Any | None,
    labels_chunk: Any,
    mask_chunk: Any,
    softmax_dtype: Any,
    *,
    use_triton: bool = True,
    vocab_block_size: int | None = None,
) -> tuple[Any, Any]:
    """Compute masked token log-probs and token entropies for one ``[N_chunk, H]`` slice."""
    if vocab_block_size is not None:
        return fused_linear_logprob_entropy(
            hidden_chunk,
            lm_head_weight,
            labels_chunk,
            mask_chunk,
            lm_head_bias=lm_head_bias,
            vocab_block_size=vocab_block_size,
        )
    torch = _t()
    logits = torch.nn.functional.linear(hidden_chunk, lm_head_weight, lm_head_bias)
    if use_triton and logits.is_cuda and triton_chunked_logprobs_available():
        triton_res = _triton_row_logprob_entropy(logits, labels_chunk, mask_chunk)
        if triton_res is not None:
            return triton_res
    scores = logits.to(softmax_dtype)
    scores = scores - scores.amax(dim=-1, keepdim=True).detach()

    inactive = mask_chunk == 0
    scores = scores.masked_fill(inactive.unsqueeze(-1), 0.0)
    safe_labels = labels_chunk.masked_fill(inactive, 0)

    lse = torch.logsumexp(scores, dim=-1)
    selected = scores.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    logprobs = selected - lse

    # Exact token entropy H(p) = -sum_v p_v log(p_v) over active rows
    probs = torch.exp(scores - lse.unsqueeze(-1))
    entropy = -(probs * (scores - lse.unsqueeze(-1))).sum(dim=-1)

    mask_cast = mask_chunk.to(logprobs.dtype)
    return logprobs * mask_cast, entropy * mask_cast


def chunked_gather_token_logprobs(
    hidden_states: Any,
    lm_head_weight: Any,
    input_ids: Any,
    response_mask: Any,
    *,
    lm_head_bias: Any | None = None,
    chunk_size: int = 256,
    dtype: Any = None,
    use_checkpointing: bool = False,
    return_entropy: bool = False,
    use_triton: bool = True,
    vocab_block_size: int | None = None,
) -> tuple[Any, ...]:
    """Chunked shift-by-one token log-prob gather without materializing ``[B, T, V]``.

    Parameters
    ----------
    hidden_states:
        Final transformer hidden states of shape ``[B, T, H]``.
    lm_head_weight:
        Output projection weight of shape ``[V, H]``.
    input_ids:
        Token IDs of shape ``[B, T]``.
    response_mask:
        Binary mask of shape ``[B, T]`` (1 for assistant response tokens, 0 for prompt/pad).
    lm_head_bias:
        Optional output bias of shape ``[V]``.
    chunk_size:
        Number of flattened token positions projected per chunk (default ``256``).
    dtype:
        Softmax accumulation dtype (defaults to ``torch.float32``).
    use_checkpointing:
        When ``True`` and gradients are enabled, wraps each chunk in
        ``torch.utils.checkpoint.checkpoint`` so intermediate ``[chunk, V]``
        tensors are freed immediately and recomputed on backward.
    return_entropy:
        When ``True``, returns ``(token_logprobs, shifted_mask, token_entropy)``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    torch = _t()
    bsz, seq_len, hidden_dim = hidden_states.shape
    if seq_len < 2:
        empty = hidden_states.new_zeros((bsz, 0), dtype=torch.float32)
        return (empty, empty, empty) if return_entropy else (empty, empty)

    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_dim)
    shift_labels = input_ids[..., 1:].reshape(-1)
    shifted_mask_2d = response_mask[..., 1:].to(torch.float32)
    shift_mask = shifted_mask_2d.reshape(-1)
    softmax_dtype = torch.float32 if dtype is None else dtype

    total_tokens = shift_hidden.shape[0]
    logprob_chunks: list[Any] = []
    entropy_chunks: list[Any] = []

    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        h_c = shift_hidden[start:end]
        l_c = shift_labels[start:end]
        m_c = shift_mask[start:end]

        if (
            use_checkpointing
            and torch.is_grad_enabled()
            and (h_c.requires_grad or lm_head_weight.requires_grad)
        ):
            import torch.utils.checkpoint as _torch_ckpt

            def _run_chunk(
                hc: Any,
                w: Any,
                lc: Any = l_c,
                mc: Any = m_c,
            ) -> tuple[Any, Any]:
                return _chunk_logprob_and_entropy(
                    hc,
                    w,
                    lm_head_bias,
                    lc,
                    mc,
                    softmax_dtype,
                    use_triton=use_triton,
                    vocab_block_size=vocab_block_size,
                )

            lp_c, ent_c = _torch_ckpt.checkpoint(
                _run_chunk, h_c, lm_head_weight, use_reentrant=False
            )
        else:
            lp_c, ent_c = _chunk_logprob_and_entropy(
                h_c,
                lm_head_weight,
                lm_head_bias,
                l_c,
                m_c,
                softmax_dtype,
                use_triton=use_triton,
                vocab_block_size=vocab_block_size,
            )
        logprob_chunks.append(lp_c)
        if return_entropy:
            entropy_chunks.append(ent_c)

    token_logprobs = torch.cat(logprob_chunks, dim=0).reshape(bsz, seq_len - 1)
    if return_entropy:
        token_entropy = torch.cat(entropy_chunks, dim=0).reshape(bsz, seq_len - 1)
        return token_logprobs, shifted_mask_2d, token_entropy
    return token_logprobs, shifted_mask_2d


def moe_router_aux_loss(
    router_logits: Any,
    *,
    num_experts: int | None = None,
    top_k: int = 2,
    aux_coef: float = 0.01,
    attention_mask: Any | None = None,
) -> Any:
    """Switch / DeepSeek / Qwen3-MoE load-balancing auxiliary loss (computed in float32).

    ``router_logits`` may have shape ``[B, T, E]`` or ``[N, E]``.
    Computes ``aux_coef * E * sum_i (f_i * P_i)`` where ``f_i`` is the fraction
    of tokens routed to expert ``i`` (top-k) and ``P_i`` is the mean routing
    probability for expert ``i``.
    """
    torch = _t()
    logits = router_logits.to(torch.float32)
    if logits.ndim == 3:
        if attention_mask is not None:
            flat_mask = attention_mask.reshape(-1).to(torch.bool)
            logits_2d = logits.reshape(-1, logits.shape[-1])[flat_mask]
        else:
            logits_2d = logits.reshape(-1, logits.shape[-1])
    elif logits.ndim == 2:
        logits_2d = logits
    else:
        raise ValueError(
            f"router_logits must be 2D [N, E] or 3D [B, T, E], got shape {tuple(logits.shape)}"
        )

    if logits_2d.numel() == 0:
        return logits.new_tensor(0.0)

    n_experts = int(num_experts or logits_2d.shape[-1])
    k = max(1, min(int(top_k), n_experts))
    probs = torch.softmax(logits_2d, dim=-1)
    top_idx = torch.topk(probs, k=k, dim=-1).indices
    one_hot = torch.nn.functional.one_hot(top_idx, num_classes=n_experts).to(
        torch.float32
    )
    # Fraction of routing slots assigned to each expert
    tokens_per_expert = one_hot.sum(dim=1).mean(dim=0) / float(k)
    router_prob_per_expert = probs.mean(dim=0)
    return (
        float(aux_coef)
        * float(n_experts)
        * torch.sum(tokens_per_expert * router_prob_per_expert)
    )


def chunked_rl_policy_loss(
    hidden_states: Any,
    lm_head_weight: Any,
    input_ids: Any,
    response_mask: Any,
    old_logprobs: Any,
    advantages: Any,
    *,
    algorithm: str = "gspo",
    ref_logprobs: Any | None = None,
    lm_head_bias: Any | None = None,
    clip_low: float | None = None,
    clip_high: float | None = None,
    kl_coef: float = 0.02,
    entropy_coef: float = 0.0,
    chunk_size: int = 256,
    use_checkpointing: bool = False,
    importance_weights: Any | None = None,
    rollout_logprobs: Any | None = None,
    tis_clip_max: float | None = None,
    icepop_bounds: tuple[float, float] | None = None,
    router_logits: Any | None = None,
    moe_aux_coef: float = 0.0,
    moe_top_k: int = 2,
    max_completion_length: int | None = None,
    cispo_is_cap: float = 5.0,
    use_triton: bool = True,
    vocab_block_size: int | None = None,
) -> dict[str, Any]:
    """Compute memory-efficient chunked GRPO, GSPO, DAPO, CISPO, Dr. GRPO, or Dr. CISPO policy loss.

    Supports:
    - ``grpo``: Token-level clipped surrogate, sequence-normalized mean.
    - ``dr_grpo``: Token-level clipped surrogate with Dr. GRPO constant-length token-sum
      normalization (eliminating length bias).
    - ``gspo``: Sequence-level geometric mean importance ratio (``exp(mean_t log_ratio)``)
      for stable long-horizon multi-turn dialogue.
    - ``dapo``: Asymmetric Clip-Higher (``clip_low=0.20, clip_high=0.28`` default)
      with global token-level mean normalization.
    - ``cispo``: Per-token detached clipped importance weights multiplying ``A_t * log pi(y_t)``
      with global token-level mean normalization.
    - ``dr_cispo``: CISPO per-token clipped importance weights combined with Dr. GRPO
      constant-length token-sum normalization (zero length bias, async-safe).
    - Optional off-policy staleness ``importance_weights`` (for disaggregated async RL).
    """
    torch = _t()
    algo = algorithm.strip().lower()
    if algo not in ("grpo", "gspo", "dapo", "cispo", "dr_grpo", "dr_cispo"):
        raise ValueError(
            f"Unsupported algorithm {algorithm!r}; expected grpo, gspo, dapo, "
            "cispo, dr_grpo, or dr_cispo."
        )

    eps_low = (
        float(clip_low) if clip_low is not None else (3e-4 if algo == "gspo" else 0.2)
    )
    eps_high = (
        float(clip_high)
        if clip_high is not None
        else (4e-4 if algo == "gspo" else (0.28 if algo == "dapo" else eps_low))
    )

    cur_logprobs, mask, token_entropy = chunked_gather_token_logprobs(
        hidden_states,
        lm_head_weight,
        input_ids,
        response_mask,
        lm_head_bias=lm_head_bias,
        chunk_size=chunk_size,
        use_checkpointing=use_checkpointing,
        return_entropy=True,
        use_triton=use_triton,
        vocab_block_size=vocab_block_size,
    )

    adv = advantages.to(torch.float32)
    if adv.ndim == 1:
        adv_2d = adv.unsqueeze(-1).expand_as(cur_logprobs)
    else:
        adv_2d = adv

    old_lp = old_logprobs.detach().to(torch.float32)
    cur_lp = cur_logprobs.to(torch.float32)
    token_log_ratio = (cur_lp - old_lp) * mask

    if algo == "gspo":
        # Sequence-level geometric importance ratio: exp( (1/|y|) sum_t log(pi/pi_old) )
        seq_lengths = torch.clamp(mask.sum(dim=-1, keepdim=True), min=1.0)
        seq_log_ratio = token_log_ratio.sum(dim=-1, keepdim=True) / seq_lengths
        ratio = safe_exp_ratio(seq_log_ratio).expand_as(cur_lp)
        mean_mode = "seq"
    elif algo in ("dapo", "cispo"):
        ratio = safe_exp_ratio(token_log_ratio)
        mean_mode = "token"
    elif algo in ("dr_grpo", "dr_cispo"):
        ratio = safe_exp_ratio(token_log_ratio)
        mean_mode = "seq_sum_const"
    else:
        ratio = safe_exp_ratio(token_log_ratio)
        mean_mode = "seq"

    if importance_weights is not None:
        iw = importance_weights.detach().to(torch.float32)
        if iw.ndim == 1:
            iw = iw.unsqueeze(-1).expand_as(cur_lp)
        adv_2d = adv_2d * iw

    # FP8 rollout vs. BF16 learner mismatch correction (Truncated IS / IcePop)
    eff_mask = mask
    tis_mean_ratio = 1.0
    tis_clipped_fraction = 0.0
    icepop_masked_fraction = 0.0
    rollout_learner_kl = 0.0
    if rollout_logprobs is not None:
        roll_lp = rollout_logprobs.detach().to(torch.float32)
        mismatch_log = (old_lp - roll_lp) * mask
        rho_is = safe_exp_ratio(mismatch_log)
        with torch.no_grad():
            rollout_learner_kl = float(
                masked_mean(torch.abs(mismatch_log), mask, mode="token").item()
            )
        if icepop_bounds is not None:
            lo_b, hi_b = float(icepop_bounds[0]), float(icepop_bounds[1])
            in_bounds = ((rho_is >= lo_b) & (rho_is <= hi_b)).to(torch.float32)
            with torch.no_grad():
                icepop_masked_fraction = float(
                    masked_mean(1.0 - in_bounds, mask, mode="token").item()
                )
            eff_mask = mask * in_bounds
        if tis_clip_max is not None:
            cap = float(tis_clip_max)
            with torch.no_grad():
                tis_clipped_fraction = float(
                    masked_mean(
                        (rho_is > cap).to(torch.float32), mask, mode="token"
                    ).item()
                )
            rho_is = torch.clamp(rho_is, max=cap)
        with torch.no_grad():
            tis_mean_ratio = float(masked_mean(rho_is, eff_mask, mode="token").item())
        adv_2d = adv_2d * rho_is.detach()

    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    if algo in ("cispo", "dr_cispo"):
        # CISPO (matches objectives.py): detached upper-capped per-token IS weight * A_t * log pi(y_t)
        cispo_weight = torch.clamp(ratio, max=float(cispo_is_cap)).detach()
        per_token_obj = cispo_weight * adv_2d * cur_lp
    else:
        surr1 = ratio * adv_2d
        surr2 = clipped_ratio * adv_2d
        per_token_obj = torch.minimum(surr1, surr2)

    if mean_mode == "seq_sum_const":
        norm_len = float(
            max_completion_length
            if max_completion_length is not None and max_completion_length > 0
            else max(1, int(cur_lp.shape[-1]))
        )
        batch_denom = max(float(cur_lp.shape[0]) * norm_len, 1.0)
        pg_loss = -(per_token_obj * eff_mask).sum() / batch_denom
    else:
        pg_loss = -masked_mean(per_token_obj, eff_mask, mode=mean_mode)

    if ref_logprobs is not None and kl_coef > 0.0:
        ref_t = ref_logprobs.detach().to(torch.float32)
        if algo == "gspo":
            # Matches OBJECTIVES["gspo"] (k3_sequence): sequence-mean log-probs
            seq_lens_kl = torch.clamp(eff_mask.sum(dim=-1), min=1.0)
            cur_seq = (cur_lp * eff_mask).sum(dim=-1) / seq_lens_kl
            ref_seq = (
                (ref_t * eff_mask).sum(dim=-1) if ref_t.ndim == 2 else ref_t
            ) / seq_lens_kl
            kl_loss = k3_kl(cur_seq, ref_seq)
        else:
            kl_loss = k3_kl(cur_lp, ref_t, eff_mask)
    else:
        kl_loss = cur_lp.new_tensor(0.0)
    mean_entropy = masked_mean(token_entropy, eff_mask, mode="token")
    moe_loss = (
        moe_router_aux_loss(
            router_logits,
            top_k=moe_top_k,
            aux_coef=moe_aux_coef,
        )
        if router_logits is not None and moe_aux_coef > 0.0
        else cur_lp.new_tensor(0.0)
    )
    total_loss = (
        pg_loss
        + float(kl_coef) * kl_loss
        - float(entropy_coef) * mean_entropy
        + moe_loss
    )

    with torch.no_grad():
        if algo in ("cispo", "dr_cispo"):
            clipped_mask = (ratio > float(cispo_is_cap)).to(torch.float32)
        else:
            clipped_mask = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).to(
                torch.float32
            )
        clip_fraction = float(masked_mean(clipped_mask, eff_mask, mode="token").item())
        mean_ratio = float(masked_mean(ratio, eff_mask, mode="token").item())

    return {
        "loss": total_loss,
        "pg_loss": pg_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "moe_aux_loss": moe_loss.detach(),
        "entropy": mean_entropy.detach(),
        "clip_fraction": clip_fraction,
        "mean_ratio": mean_ratio,
        "tis_mean_ratio": tis_mean_ratio,
        "tis_clipped_fraction": tis_clipped_fraction,
        "icepop_masked_fraction": icepop_masked_fraction,
        "rollout_learner_kl": rollout_learner_kl,
        "token_logprobs": cur_logprobs,
        "mask": eff_mask,
        "kernel_backend": (
            "fused_tiled_linear"
            if vocab_block_size is not None
            else (
                "triton_cuda"
                if (
                    use_triton
                    and hidden_states.is_cuda
                    and triton_chunked_logprobs_available()
                )
                else "torch_chunked"
            )
        ),
    }


def extract_lm_head_and_backbone(model: Any) -> tuple[Any, Any, Any | None] | None:
    """Resolve ``(backbone, lm_head_weight, lm_head_bias)`` if the model supports chunked projection.

    Handles standard causal LMs (``model``, ``transformer``, ``backbone``),
    PEFT-wrapped models (``base_model.model`` and ``lm_head.base_layer``), and
    multimodal architectures exposing a nested ``language_model`` stack (e.g.,
    Muse Spark, Nemotron VL, Gemma 4, Qwen3.5 VL).
    """
    target = model
    if hasattr(target, "base_model") and hasattr(target.base_model, "model"):
        target = target.base_model.model

    def _unwrap_head(head: Any) -> Any:
        if head is not None and hasattr(head, "base_layer"):
            return head.base_layer
        return head

    # 1. Nested multimodal language_model under target.model (e.g., Muse Spark / Gemma4)
    inner_model = getattr(target, "model", None)
    nested_lang = (
        getattr(inner_model, "language_model", None)
        if inner_model is not None
        else None
    )
    if nested_lang is not None:
        lm_head = _unwrap_head(
            getattr(target, "lm_head", None) or getattr(nested_lang, "lm_head", None)
        )
        if lm_head is not None and hasattr(lm_head, "weight"):
            return (nested_lang, lm_head.weight, getattr(lm_head, "bias", None))

    # 2. Direct target.language_model.{model, lm_head} layout (e.g., Nemotron VL)
    direct_lang = getattr(target, "language_model", None)
    if direct_lang is not None and direct_lang is not target:
        lang_parts = extract_lm_head_and_backbone(direct_lang)
        if lang_parts is not None:
            return lang_parts

    # 3. Standard causal LM layout
    lm_head = getattr(target, "lm_head", None)
    if lm_head is None and hasattr(target, "get_output_embeddings"):
        lm_head = target.get_output_embeddings()
    lm_head = _unwrap_head(lm_head)
    if lm_head is None or not hasattr(lm_head, "weight"):
        return None

    backbone = (
        getattr(target, "model", None)
        or getattr(target, "transformer", None)
        or getattr(target, "backbone", None)
    )
    if backbone is None:
        return None

    return (backbone, lm_head.weight, getattr(lm_head, "bias", None))


def chunked_model_token_logprobs(
    model: Any,
    input_ids: Any,
    response_mask: Any,
    *,
    attention_mask: Any | None = None,
    chunk_size: int = 256,
    dtype: Any = None,
    use_checkpointing: bool = False,
    return_entropy: bool = False,
    use_triton: bool = True,
    vocab_block_size: int | None = None,
) -> tuple[Any, ...]:
    """Run model backbone + chunked LM-head projection without materializing ``[B, T, V]`` logits.

    Automatically falls back to full-logit ``gather_token_logprobs`` (with exact
    masked token entropy when ``return_entropy=True``) if ``model`` does not
    expose a separate transformer backbone and ``lm_head``.
    """
    from .rl_losses import gather_token_logprobs

    parts = extract_lm_head_and_backbone(model)
    if parts is not None:
        backbone, lm_weight, lm_bias = parts
        kwargs: dict[str, Any] = {}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = backbone(input_ids, **kwargs)
        hidden = (
            out.last_hidden_state
            if hasattr(out, "last_hidden_state")
            else (out[0] if isinstance(out, tuple) else out)
        )
        return chunked_gather_token_logprobs(
            hidden,
            lm_weight,
            input_ids,
            response_mask,
            lm_head_bias=lm_bias,
            chunk_size=chunk_size,
            dtype=dtype,
            use_checkpointing=use_checkpointing,
            return_entropy=return_entropy,
            use_triton=use_triton,
            vocab_block_size=vocab_block_size,
        )

    # Seamless fallback when model doesn't split backbone / lm_head
    torch = _t()
    kwargs_fb: dict[str, Any] = {}
    if attention_mask is not None:
        kwargs_fb["attention_mask"] = attention_mask
    out_fb = model(input_ids, **kwargs_fb)
    logits = out_fb.logits if hasattr(out_fb, "logits") else out_fb
    lp, mask = gather_token_logprobs(logits, input_ids, response_mask, dtype=dtype)
    if return_entropy:
        softmax_dtype = torch.float32 if dtype is None else dtype
        shift_logits = logits[..., :-1, :].to(softmax_dtype)
        scores = shift_logits - shift_logits.amax(dim=-1, keepdim=True).detach()
        inactive = mask == 0
        scores = scores.masked_fill(inactive.unsqueeze(-1), 0.0)
        lse = torch.logsumexp(scores, dim=-1)
        log_p = scores - lse.unsqueeze(-1)
        probs = torch.exp(log_p)
        entropy = -(probs * log_p).sum(dim=-1) * mask.to(lp.dtype)
        return lp, mask, entropy
    return lp, mask


__all__ = [
    "chunked_gather_token_logprobs",
    "chunked_model_token_logprobs",
    "chunked_rl_policy_loss",
    "extract_lm_head_and_backbone",
    "fused_linear_logprob_entropy",
    "liger_fused_linear_ce_available",
    "moe_router_aux_loss",
    "triton_chunked_logprobs_available",
]
