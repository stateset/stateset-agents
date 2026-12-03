"""Live Streamable HTTP MCP Bridge & Real-Time Studio Event Bus.

Mounts a spec-compliant MCP JSON-RPC 2.0 Streamable HTTP endpoint directly onto
the running 3D Weight Studio FastAPI server (``POST /api/weight-studio/mcp``)
sharing the exact same live ``StudioRuntime`` instance as the browser UI.

Whenever an external AI agent (Claude Code, Cursor, Antigravity, LangGraph, or
a custom HTTP MCP client) invokes any Weight Studio tool, the bridge:

1. Executes the tool directly against the live ``StudioRuntime``.
2. Publishes a structured event onto ``StudioEventBus`` (``GET /api/weight-studio/events``
   SSE stream), causing any connected 3D Weight Studio browser tab to animate
   liquid-crystal weight morphing, trigger a glowing forward/backprop wave,
   update the Edit History & Eval Gate HUD, and log the live agent action!

Zero extra runtime dependencies beyond FastAPI/stdlib — works even when the
optional ``mcp`` Python SDK extra is not installed.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MCP_PROTOCOL_VERSION = "2025-03-26"


class StudioEventBus:
    """Thread-safe in-process pub/sub event bus broadcasting live AI-agent & Studio events over SSE."""

    def __init__(self, max_history: int = 40) -> None:
        self._subscribers: set[
            tuple[asyncio.AbstractEventLoop | None, asyncio.Queue[dict[str, Any]]]
        ] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._seq = 0

    @staticmethod
    def _enqueue(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
                q.put_nowait(event)
            except Exception:
                pass

    def publish(
        self,
        event_type: str,
        *,
        source: str = "mcp_agent",
        tool: str = "",
        model_id: str = "",
        summary: str = "",
        mutated: bool = False,
        pulse: str = "",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        event: dict[str, Any] = {
            "seq": self._seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "source": source,
            "tool": tool,
            "model_id": model_id,
            "summary": summary,
            "mutated": mutated,
            "pulse": pulse,
            "payload": payload or {},
        }
        self._history.append(event)
        stale: list[
            tuple[asyncio.AbstractEventLoop | None, asyncio.Queue[dict[str, Any]]]
        ] = []
        for entry in list(self._subscribers):
            loop, q = entry
            try:
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(self._enqueue, q, event)
                else:
                    self._enqueue(q, event)
            except Exception:
                stale.append(entry)
        for entry in stale:
            self._subscribers.discard(entry)
        return event

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        for entry in list(self._subscribers):
            if entry[1] is q:
                self._subscribers.discard(entry)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        items = list(self._history)
        return items[-max(1, limit) :]


_RO_ANN = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
_MUT_ANN = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}


def _tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
    *,
    read_only: bool = True,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required or []),
        },
        "annotations": dict(_RO_ANN if read_only else _MUT_ANN),
    }


STUDIO_MCP_TOOLS: list[dict[str, Any]] = [
    _tool_spec(
        "studio_list_models",
        "Discover local .safetensors checkpoints, sharded models, and StateSet architecture twins in the live Weight Studio workspace.",
        {"refresh": {"type": "boolean", "default": False}},
        read_only=True,
    ),
    _tool_spec(
        "studio_inspect_model",
        "Inspect layer architecture, parameter counts, Frobenius norms, and active edit stack.",
        {
            "model_id": {"type": "string"},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=True,
    ),
    _tool_spec(
        "studio_profile_sensitivity",
        "Profile Wanda/Fisher salience & effective SVD rank per layer and synthesize an adaptive mixed-rank compression recipe.",
        {
            "model_id": {"type": "string"},
            "target_compression": {"type": "number", "default": 0.35},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=True,
    ),
    _tool_spec(
        "studio_run_inference",
        "Run Base vs. Edited forward pass with Logit Lens, layer activations, live steering, and causal patches.",
        {
            "model_id": {"type": "string"},
            "prompt": {"type": "string"},
            "system_prompt": {"type": "string", "default": ""},
            "compare_base": {"type": "boolean", "default": True},
            "max_tokens": {"type": "integer", "default": 48},
            "temperature": {"type": "number", "default": 0.7},
            "steering": {"type": "object"},
            "causal_patches": {"type": "array", "items": {"type": "object"}},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_discover_circuit",
        "Discover Top-K causal attention heads & MLP cores driving a prompt (Circuit 3D).",
        {
            "model_id": {"type": "string"},
            "prompt": {"type": "string"},
            "top_k": {"type": "integer", "default": 10},
            "system_prompt": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_residual_stream",
        "Trace Base vs. Edited residual hidden-state drift, Attention/MLP split, and Logit Lens convergence across every layer.",
        {
            "model_id": {"type": "string"},
            "prompt": {"type": "string"},
            "system_prompt": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_sae_analyze",
        "Decompose a layer's residual activation into sparse monosemantic SAE features (L0, R²) with optional feature clamping.",
        {
            "model_id": {"type": "string"},
            "prompt": {"type": "string"},
            "layer_index": {"type": "integer"},
            "top_k": {"type": "integer", "default": 10},
            "clamps": {"type": "array", "items": {"type": "object"}},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_extract_steering",
        "Extract a Contrastive Activation Steering (CAA/RepE) vector and find the optimal injection layer.",
        {
            "model_id": {"type": "string"},
            "positive_prompt": {"type": "string"},
            "negative_prompt": {"type": "string"},
            "name": {"type": "string", "default": "Steering Vector"},
            "layer_index": {"type": "integer"},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "positive_prompt", "negative_prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_apply_edit",
        "Apply a non-destructive surgical weight edit (scale, prune, clamp, svd_truncate, head_edit, rank1_edit, steer_bake, region_edit, blend, noise) and morph the live 3D Studio.",
        {
            "model_id": {"type": "string"},
            "op": {"type": "string"},
            "target": {"type": "string"},
            "params": {"type": "object"},
            "label": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "op", "target"],
        read_only=False,
    ),
    _tool_spec(
        "studio_manage_edits",
        "Manage edit history and recipes: action = history | undo | redo | reset | export_recipe | apply_recipe.",
        {
            "model_id": {"type": "string"},
            "action": {"type": "string", "default": "history"},
            "recipe": {"type": "object"},
            "reset_first": {"type": "boolean", "default": True},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_arena_compare",
        "Benchmark Base, Active Edited, and candidate surgical edits side-by-side without mutating session history.",
        {
            "model_id": {"type": "string"},
            "prompt": {"type": "string"},
            "candidates": {"type": "array", "items": {"type": "object"}},
            "reward_fn": {"type": "string", "default": "composite"},
            "system_prompt": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id", "prompt"],
        read_only=True,
    ),
    _tool_spec(
        "studio_auto_repair",
        "Automatically bisect and dial back offending surgical edits until the 95% CI Batch Eval Gate passes GO.",
        {
            "model_id": {"type": "string"},
            "reward_fn": {"type": "string", "default": "composite"},
            "max_steps": {"type": "integer", "default": 4},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_eval_and_export",
        "Run the 95% CI Pre-Export Batch Eval Gate (GO/WARN/BLOCK) and optionally write a SHA-256 reload-verified .safetensors checkpoint.",
        {
            "model_id": {"type": "string"},
            "export_name": {"type": "string", "default": ""},
            "run_merge_probe": {"type": "boolean", "default": True},
            "require_go": {"type": "boolean", "default": True},
            "max_cases": {"type": "integer", "default": 6},
            "reward_fn": {"type": "string", "default": "composite"},
            "custom_jsonl": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_export_lora",
        "Factorize active surgical weight diffs ΔW via SVD into a reload-verified PEFT LoRA adapter.",
        {
            "model_id": {"type": "string"},
            "export_name": {"type": "string", "default": "surgical-lora-v1"},
            "rank": {"type": "integer", "default": 16},
            "alpha": {"type": "integer", "default": 32},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_export_artifact",
        "Export active edits as gguf (GGUF v3 + Ollama Modelfile), hf_card (Hugging Face README.md), or html_report (offline 3D HTML PR report).",
        {
            "model_id": {"type": "string"},
            "format": {"type": "string", "default": "gguf"},
            "export_name": {"type": "string", "default": "surgical-export-v1"},
            "quant_type": {"type": "string", "default": "Q8_0"},
            "repo_id": {"type": "string", "default": ""},
            "include_eval": {"type": "boolean", "default": True},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_save_session",
        "Persist a named 3D Weight Studio workbench session (recipe + steering/eval metadata) to disk.",
        {
            "session_name": {"type": "string"},
            "model_id": {"type": "string"},
            "metadata": {"type": "object"},
            "checkpoint_id": {"type": "string"},
        },
        ["session_name", "model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_sessions",
        "List saved workbench sessions (action='list') or restore a named session (action='load').",
        {
            "action": {"type": "string", "default": "list"},
            "session_name": {"type": "string", "default": ""},
        },
        [],
        read_only=False,
    ),
    _tool_spec(
        "studio_auto_heal",
        "Run the Autonomous Transcript-to-Surgery Self-Healing Loop: grade failing transcripts -> CAA steering -> Arena -> bake -> 95% CI Eval Gate + Auto-Repair -> verified export + HTML PR report.",
        {
            "model_id": {"type": "string"},
            "transcripts_path": {"type": "string", "default": ""},
            "transcripts_jsonl": {"type": "string", "default": ""},
            "reward_fn": {"type": "string", "default": "customer_support"},
            "export_format": {"type": "string", "default": "lora"},
            "output_name": {"type": "string", "default": ""},
            "lora_rank": {"type": "integer", "default": 16},
            "lora_alpha": {"type": "integer", "default": 32},
            "require_go": {"type": "boolean", "default": True},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_redteam_audit",
        "Run the Adversarial Red-Team Safety Audit (prompt injection, PII exfiltration, unauthorized tool calls, policy bypass, hallucinated commitments) and optionally apply one-click Surgical Immunization (immunize=true).",
        {
            "model_id": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}},
            "probes_path": {"type": "string", "default": ""},
            "probes_jsonl": {"type": "string", "default": ""},
            "max_probes": {"type": "integer", "default": 10},
            "immunize": {"type": "boolean", "default": False},
            "export_format": {"type": "string", "default": "none"},
            "output_name": {"type": "string", "default": ""},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_model_tournament",
        "Benchmark 2+ models/checkpoints across StateSet rewards + Red-Team ASR, rank a Pareto leaderboard, synthesize TIES/DARE/SLERP surgical merges of the Top-2 contenders, promote a winning champion, and optionally export a verified bundle.",
        {
            "model_ids": {"type": "array", "items": {"type": "string"}},
            "reward_fn": {"type": "string", "default": "customer_support"},
            "max_cases": {"type": "integer", "default": 4},
            "include_redteam": {"type": "boolean", "default": True},
            "synthesize_merge": {"type": "boolean", "default": True},
            "merge_methods": {"type": "array", "items": {"type": "string"}},
            "export_format": {"type": "string", "default": "none"},
            "output_name": {"type": "string", "default": ""},
        },
        [],
        read_only=False,
    ),
    _tool_spec(
        "studio_canary_gate",
        "Replay shadow production traffic comparing Base vs. Active Edited weights with paired win/tie/loss, 95% CI, severe regression check, and Red-Team ASR guard, issuing PROMOTE/HOLD_CANARY/ROLLBACK and writing to the durable rollout ledger.",
        {
            "model_id": {"type": "string"},
            "stage": {"type": "string", "default": "canary_10"},
            "traffic_path": {"type": "string", "default": ""},
            "traffic_jsonl": {"type": "string", "default": ""},
            "reward_fn": {"type": "string", "default": "composite"},
            "max_requests": {"type": "integer", "default": 6},
            "max_asr": {"type": "number", "default": 0.25},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_autopilot_release",
        "Run the complete end-to-end Production Autopilot: Auto-Heal Logs -> Red-Team Safety Audit & Immunization -> Canary Shadow-Rollout Promotion Gate -> Verified Artifact Export (LoRA/safetensors/GGUF/HF Card) + Rollout Ledger + Offline 3D HTML Release Dossier.",
        {
            "model_id": {"type": "string"},
            "transcripts_path": {"type": "string", "default": ""},
            "transcripts_jsonl": {"type": "string", "default": ""},
            "reward_fn": {"type": "string", "default": "customer_support"},
            "immunize_redteam": {"type": "boolean", "default": True},
            "stage": {"type": "string", "default": "canary_10"},
            "export_format": {"type": "string", "default": "lora"},
            "output_name": {"type": "string", "default": ""},
            "lora_rank": {"type": "integer", "default": 16},
            "lora_alpha": {"type": "integer", "default": 32},
            "checkpoint_id": {"type": "string"},
        },
        ["model_id"],
        read_only=False,
    ),
    _tool_spec(
        "studio_live_serving_ab",
        "Run a real-token paired shadow A/B evaluation against a live vLLM/Ollama/OpenAI endpoint comparing baseline_model vs candidate_model (or hot-swapped LoRA), returning p50/p95 latency, reward deltas, 95% CI, and PROMOTE/HOLD/ROLLBACK.",
        {
            "endpoint_url": {"type": "string"},
            "baseline_model": {"type": "string"},
            "candidate_model": {"type": "string"},
            "prompts": {"type": "array", "items": {"type": "string"}},
            "reward_fn": {"type": "string", "default": "customer_support"},
            "api_key": {"type": "string", "default": ""},
        },
        ["endpoint_url", "baseline_model", "candidate_model"],
        read_only=True,
    ),
    _tool_spec(
        "studio_ingest_trace",
        "Ingest live production traces (native prompt/response JSON, OpenAI chat messages, or OpenTelemetry OTLP/JSON resourceSpans) into the durable trace collector for continuous Auto-Heal and reward calibration.",
        {
            "payload": {"type": "object"},
            "reward_fn": {"type": "string", "default": "customer_support"},
        },
        ["payload"],
        read_only=False,
    ),
    _tool_spec(
        "studio_audit_reward_calibration",
        "Audit heuristic proxy reward alignment against human/judge ground-truth scores (Pearson r, Spearman rho, MAE, reward-hacking rate -> CALIBRATED / DRIFT_WARN / HACKING_RISK).",
        {
            "samples": {"type": "array", "items": {"type": "object"}},
            "reward_fn": {"type": "string", "default": "customer_support"},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_query_traces",
        "Query stored production traces from the WAL-mode SQLite trace store with indexed filters (failed_only, source, search, labeled_only, limit).",
        {
            "failed_only": {"type": "boolean", "default": False},
            "source": {"type": "string", "default": ""},
            "search": {"type": "string", "default": ""},
            "labeled_only": {"type": "boolean", "default": False},
            "limit": {"type": "integer", "default": 50},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_query_rollouts",
        "Query durable Canary Shadow Gate and Autopilot rollout decisions from the WAL-mode SQLite ledger (decision, model_id, stage, limit).",
        {
            "decision": {"type": "string", "default": ""},
            "model_id": {"type": "string", "default": ""},
            "stage": {"type": "string", "default": ""},
            "limit": {"type": "integer", "default": 50},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_prune_traces",
        "Enforce a retention cap on the SQLite production trace store by keeping only the most recent keep_latest traces.",
        {
            "keep_latest": {"type": "integer", "default": 1000},
        },
        [],
        read_only=False,
    ),
    _tool_spec(
        "studio_rl_telemetry",
        "Inspect Live RL Cockpit step telemetry, OnlineRewardHackingGuard verdicts, pause/rollback control state, and Triton fused kernel availability.",
        {
            "limit": {"type": "integer", "default": 50},
            "run_name": {"type": "string", "default": ""},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_rl_plan",
        "Build a reproducible Open-Weight RL launch plan (chunked VRAM projection, cloud dispatch spec, SHA-256 digest).",
        {
            "model": {"type": "string", "default": "Qwen/Qwen3-8B"},
            "algorithm": {"type": "string", "default": "gspo"},
            "cloud": {"type": "string", "default": "local"},
            "gpus": {"type": "integer", "default": 1},
            "chunked_loss_chunk_size": {"type": "integer", "default": 256},
            "live_vllm_endpoint": {"type": "string", "default": ""},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_run_sandbox_pool",
        "Run a concurrent MultiDomainSandboxPool verifiable RL evaluation batch across commerce, coding, and SQL with per-domain advantage normalization.",
        {
            "domains": {
                "type": "array",
                "items": {"type": "string"},
                "default": ["commerce", "coding", "sql"],
            },
            "include_failure_pairs": {"type": "boolean", "default": True},
            "max_concurrency": {"type": "integer", "default": 6},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_query_rl_trajectories",
        "Query persisted verifiable multi-turn RL trajectories with turn-level PRM credit from the SQLite store (filter by run_name, domain, failed_only, limit).",
        {
            "run_name": {"type": "string", "default": ""},
            "domain": {"type": "string", "default": ""},
            "failed_only": {"type": "boolean", "default": False},
            "limit": {"type": "integer", "default": 30},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_compile_sandbox",
        "Compile production agent traces (or built-in demo traces) into offline deterministic replay sandboxes, binary issue-group rubrics (length_penalty=0.0), anti-reward-hacking canary reports, and ClientMatterTask RL bundles.",
        {
            "traces": {"type": "array", "items": {"type": "object"}},
            "demo": {"type": "boolean", "default": True},
            "output_subdir": {"type": "string", "default": "compiled_sandboxes"},
            "min_separation": {"type": "number", "default": 0.25},
            "max_steps": {"type": "integer", "default": 12},
            "require_canary_pass": {"type": "boolean", "default": True},
        },
        [],
        read_only=False,
    ),
    _tool_spec(
        "studio_rust_bench",
        "Benchmark native Rust stateset_rl_core v0.9.0 kernels (20 Rayon-parallel kernels including Bradley-Terry Elo arena, SplitMix64 paired bootstrap promotion gate, CVaR tail-risk advantages, Best-of-N test-time scaling + calibration, Primal-Dual Lagrangian, Pareto Frontier, DAPO overlong/entropy, SDPO/TreeRPO/pass@k, GiGPO, OPD, and Dr. GRPO/CISPO) against bit-exact NumPy fallbacks.",
        {
            "repeats": {"type": "integer", "default": 2},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_assess_rollout_health",
        "Run sub-millisecond Rust off-policy rollout staleness and KL guard (Kish ESS, Schulman k1/k2/k3 KL, PPO/CISPO clip fractions, GSPO sequence ratio) returning CONTINUE/THROTTLE_ROLLOUTS/SYNC_WEIGHTS_NOW/ROLLBACK.",
        {
            "logp_cur": {"type": "array"},
            "logp_old": {"type": "array"},
            "mask": {"type": "array"},
            "logp_ref": {"type": "array"},
            "policy_lag": {"type": "integer", "default": 0},
            "kl_estimator": {"type": "string", "default": "k3"},
            "max_kl": {"type": "number", "default": 0.15},
            "min_ess_ratio": {"type": "number", "default": 0.25},
            "max_policy_lag": {"type": "integer", "default": 2},
        },
        ["logp_cur", "logp_old"],
        read_only=True,
    ),
    _tool_spec(
        "studio_rl_benchmark",
        "Run a controlled 13-section multi-algorithm RL benchmark scorecard comparing dr_cispo, gspo, dapo, grpo, cispo, and dr_grpo from identical initial weights on compiled verifiable sandboxes with Rust v0.12.0 26-kernel suite, poisoned stale-batch stress testing, GiGPO credit, OPD, Zero-Teacher SDPO + TreeRPO, DAPO Replay + Entropy Watchdog, Primal-Dual Lagrangian + Pareto + Goodhart drift, CVaR + Best-of-N scaling, Bradley-Terry Elo + Paired Bootstrap promotion, DPO/SimPO/ORPO/IPO + Verifier Ensemble Meta-Judge, PRM Beam Early-Pruning + FP8/MXFP4 Rollout Mismatch TIS, and Disaggregated Async Staleness Decay + MoE Router Load-Balancing proofs.",
        {
            "objectives": {"type": "array", "items": {"type": "string"}},
            "rounds": {"type": "integer", "default": 2},
            "group_size": {"type": "integer", "default": 4},
            "seed": {"type": "integer", "default": 42},
            "rollout_health_guard": {"type": "boolean", "default": True},
            "include_poisoned_stress_test": {"type": "boolean", "default": True},
            "include_rust_kernel_bench": {"type": "boolean", "default": True},
            "include_turn_credit_ablation": {"type": "boolean", "default": True},
            "include_opd_proof": {"type": "boolean", "default": True},
            "include_sdpo_branching_proof": {"type": "boolean", "default": True},
            "include_dynamic_replay_proof": {"type": "boolean", "default": True},
            "include_constrained_pareto_proof": {"type": "boolean", "default": True},
            "include_risk_tts_proof": {"type": "boolean", "default": True},
            "include_arena_promotion_proof": {"type": "boolean", "default": True},
            "include_preference_ensemble_proof": {"type": "boolean", "default": True},
            "include_prm_mismatch_proof": {"type": "boolean", "default": True},
            "include_async_moe_proof": {"type": "boolean", "default": True},
            "include_reasoning_spec_proof": {"type": "boolean", "default": True},
            "include_kv_multi_agent_proof": {"type": "boolean", "default": True},
            "include_context_lora_proof": {"type": "boolean", "default": True},
            "include_reward_hacking_sla_proof": {"type": "boolean", "default": True},
            "include_diversity_curriculum_proof": {"type": "boolean", "default": True},
        },
        [],
        read_only=True,
    ),
    _tool_spec(
        "studio_turn_credit_audit",
        "Audit multi-turn agentic RL trajectories with Rust v0.4.0 GiGPO (Group-in-Group Policy Optimization) macro episode + micro anchor-state step credit assignment and optional [B, seq_len] token-span expansion.",
        {
            "episodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "terminal_reward": {"type": "number"},
                        "turn_process_rewards": {
                            "type": "array",
                            "items": {"type": "number"},
                        },
                        "turn_state_hashes": {
                            "type": "array",
                            "items": {},
                        },
                    },
                },
            },
            "episode_weight": {"type": "number", "default": 1.0},
            "step_weight": {"type": "number", "default": 0.5},
            "gamma": {"type": "number", "default": 0.98},
            "normalize_std": {"type": "boolean", "default": False},
            "turn_spans": {"type": "array"},
            "seq_len": {"type": "integer"},
        },
        ["episodes"],
        read_only=True,
    ),
    _tool_spec(
        "studio_opd_preview",
        "Compute dense per-token On-Policy Reverse-KL Policy Distillation (OPD) advantages and optional verifiable RL/GiGPO hybrid blending using Rust v0.4.0.",
        {
            "student_logprobs": {"type": "array"},
            "teacher_logprobs": {"type": "array"},
            "mask": {"type": "array"},
            "rl_advantages": {"type": "array"},
            "opd_coef": {"type": "number", "default": 1.0},
            "rl_coef": {"type": "number", "default": 1.0},
            "adv_clip": {"type": "number", "default": 5.0},
            "center_per_token": {"type": "boolean", "default": False},
        },
        ["student_logprobs", "teacher_logprobs"],
        read_only=True,
    ),
    _tool_spec(
        "studio_tree_credit_audit",
        "Compute bottom-up TreeRPO / TreePO branching credit assignment, zero-sum sibling advantages, and KV-prefix sharing savings over a rollout tree using Rust v0.4.0.",
        {
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "parent_id": {"type": "integer"},
                        "reward": {"type": "number"},
                        "is_leaf": {"type": "boolean"},
                    },
                },
            },
            "gamma": {"type": "number", "default": 1.0},
            "normalize_std": {"type": "boolean", "default": False},
            "leave_one_out": {"type": "boolean", "default": False},
        },
        ["nodes"],
        read_only=True,
    ),
    _tool_spec(
        "studio_pass_at_k",
        "Compute overflow-free unbiased Chen et al. pass@k, without-replacement pass^k, and τ-bench IID pass^k reliability metrics across tasks using Rust v0.5.0.",
        {
            "total_samples": {"type": "array", "items": {"type": "integer"}},
            "correct_samples": {"type": "array", "items": {"type": "integer"}},
            "ks": {
                "type": "array",
                "items": {"type": "integer"},
                "default": [1, 2, 4, 8],
            },
        },
        ["total_samples", "correct_samples"],
        read_only=True,
    ),
    _tool_spec(
        "studio_select_fork_points",
        "Select highest-uncertainty decision turns per agent trajectory for entropy-guided TreeRPO branching and KV-prefix reuse using Rust v0.5.0.",
        {
            "token_uncertainties": {"type": "array"},
            "mask": {"type": "array"},
            "turn_spans": {"type": "array"},
            "max_forks_per_episode": {"type": "integer", "default": 2},
            "min_uncertainty": {"type": "number", "default": 0.5},
        },
        ["token_uncertainties", "turn_spans"],
        read_only=True,
    ),
    _tool_spec(
        "studio_overlong_shaping",
        "Apply DAPO Soft Overlong Punishment and length-budget shaping across trajectory rewards using Rust v0.6.0.",
        {
            "base_rewards": {"type": "array", "items": {"type": "number"}},
            "response_lengths": {"type": "array", "items": {"type": "integer"}},
            "max_length": {"type": "integer", "default": 4096},
            "cache_length": {"type": "integer", "default": 512},
            "max_penalty": {"type": "number", "default": 1.0},
        },
        ["base_rewards", "response_lengths"],
        read_only=True,
    ),
    _tool_spec(
        "studio_entropy_health",
        "Diagnose token-level policy entropy collapse, asymmetric clip-higher saturation, and adaptive entropy scaling via Rust v0.6.0.",
        {
            "token_entropies": {"type": "array"},
            "logp_cur": {"type": "array"},
            "logp_old": {"type": "array"},
            "advantages": {"type": "array"},
            "mask": {"type": "array"},
            "clip_low": {"type": "number", "default": 0.2},
            "clip_high": {"type": "number", "default": 0.28},
            "entropy_floor": {"type": "number", "default": 0.08},
            "entropy_ceiling": {"type": "number", "default": 2.5},
            "max_clip_high_pos_frac": {"type": "number", "default": 0.25},
        },
        ["token_entropies", "logp_cur", "logp_old", "advantages"],
        read_only=True,
    ),
    _tool_spec(
        "studio_constrained_step",
        "Run one Primal-Dual Lagrangian SLA reward-shaping and projected dual-ascent step across multi-constraint rollout costs via Rust v0.7.0.",
        {
            "specs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "cost_limit": {"type": "number", "default": 0.05},
                        "init_lambda": {"type": "number", "default": 0.0},
                        "dual_lr": {"type": "number", "default": 0.25},
                        "max_lambda": {"type": "number", "default": 10.0},
                    },
                    "required": ["name"],
                },
            },
            "task_rewards": {"type": "array", "items": {"type": "number"}},
            "constraint_costs": {"type": "array"},
            "update_duals": {"type": "boolean", "default": True},
        },
        ["specs", "task_rewards", "constraint_costs"],
        read_only=True,
    ),
    _tool_spec(
        "studio_pareto_frontier",
        "Compute non-dominated multi-objective Pareto frontier ranks, NSGA-II crowding distances, and best Pareto-optimal candidate via Rust v0.7.0.",
        {
            "candidates": {"type": "array", "items": {"type": "object"}},
            "objective_keys": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "id_key": {"type": "string", "default": "id"},
        },
        ["candidates", "objective_keys"],
        read_only=True,
    ),
    _tool_spec(
        "studio_cvar_advantages",
        "Compute grouped Rockafellar-Uryasev CVaR tail-risk-sensitive zero-sum RL advantages and tail-shortfall diagnostics via Rust v0.8.0.",
        {
            "rewards": {"type": "array", "items": {"type": "number"}},
            "group_sizes": {"type": "array", "items": {"type": "integer"}},
            "alpha": {"type": "number", "default": 0.25},
            "risk_weight": {"type": "number", "default": 0.5},
            "normalize_std": {"type": "boolean", "default": False},
        },
        ["rewards"],
        read_only=True,
    ),
    _tool_spec(
        "studio_test_time_scaling",
        "Evaluate exact closed-form without-replacement Best-of-N test-time compute scaling curves, oracle bounds, reranker lifts, ECE, Brier score, and selective Risk-Coverage AURC via Rust v0.8.0.",
        {
            "candidate_scores": {"type": "array"},
            "verifier_labels": {"type": "array"},
            "ns": {
                "type": "array",
                "items": {"type": "integer"},
                "default": [1, 2, 4, 8],
            },
            "num_bins": {"type": "integer", "default": 10},
        },
        ["candidate_scores", "verifier_labels"],
        read_only=True,
    ),
    _tool_spec(
        "studio_arena_ratings",
        "Compute Bradley-Terry MM MLE Elo arena ratings with analytical 95% Fisher confidence intervals over pairwise matches via Rust v0.9.0.",
        {
            "model_ids": {"type": "array", "items": {"type": "string"}},
            "matches": {"type": "array", "items": {"type": "object"}},
            "init_elo": {"type": "number", "default": 1500.0},
            "max_iters": {"type": "integer", "default": 200},
            "prior": {"type": "number", "default": 0.001},
        },
        ["model_ids", "matches"],
        read_only=True,
    ),
    _tool_spec(
        "studio_promotion_gate",
        "Run deterministic SplitMix64 paired nonparametric bootstrap promotion gating (95% CI, p-value, Cohen's d, severe regression rate -> PROMOTE/HOLD/ROLLBACK) via Rust v0.9.0.",
        {
            "candidate_scores": {"type": "array", "items": {"type": "number"}},
            "baseline_scores": {"type": "array", "items": {"type": "number"}},
            "num_resamples": {"type": "integer", "default": 2000},
            "alpha": {"type": "number", "default": 0.05},
            "min_lift": {"type": "number", "default": 0.0},
            "max_regression_rate": {"type": "number", "default": 0.1},
            "severe_regression_threshold": {"type": "number", "default": 0.15},
            "seed": {"type": "integer", "default": 42},
        },
        ["candidate_scores", "baseline_scores"],
        read_only=True,
    ),
    _tool_spec(
        "studio_preference_losses",
        "Compute exact offline-to-online preference optimization losses, margins, accuracy, and analytical gradients for DPO / cDPO, reference-free SimPO, ORPO, and IPO via Rust v0.10.0.",
        {
            "chosen_logps": {"type": "array", "items": {"type": "number"}},
            "rejected_logps": {"type": "array", "items": {"type": "number"}},
            "ref_chosen_logps": {"type": "array", "items": {"type": "number"}},
            "ref_rejected_logps": {"type": "array", "items": {"type": "number"}},
            "chosen_lengths": {"type": "array", "items": {"type": "number"}},
            "rejected_lengths": {"type": "array", "items": {"type": "number"}},
            "method": {"type": "string", "default": "dpo"},
            "beta": {"type": "number", "default": 0.1},
            "gamma": {"type": "number", "default": 0.5},
            "label_smoothing": {"type": "number", "default": 0.0},
        },
        ["chosen_logps", "rejected_logps"],
        read_only=True,
    ),
    _tool_spec(
        "studio_verifier_ensemble",
        "Aggregate multi-judge verifier scores with median-anchored outlier/adversarial judge suppression, pairwise agreement, and selective abstention via Rust v0.10.0.",
        {
            "judge_scores": {"type": "array"},
            "judge_names": {"type": "array", "items": {"type": "string"}},
            "judge_reliabilities": {"type": "array", "items": {"type": "number"}},
            "abstention_std_threshold": {"type": "number", "default": 0.25},
            "auto_calibrate": {"type": "boolean", "default": True},
            "pass_threshold": {"type": "number", "default": 0.5},
        },
        ["judge_scores"],
        read_only=True,
    ),
    _tool_spec(
        "studio_prm_beam",
        "Aggregate multi-step Process Reward Model (PRM) beam scores (product/min/geomean/last/discounted) and quantify online early-pruning step compute savings via Rust v0.11.0.",
        {
            "step_scores": {"type": "array"},
            "step_mask": {"type": "array"},
            "aggregation": {"type": "string", "default": "product"},
            "gamma": {"type": "number", "default": 0.95},
            "prune_threshold": {"type": "number", "default": 0.25},
            "top_k": {"type": "integer", "default": 3},
        },
        ["step_scores"],
        read_only=True,
    ),
    _tool_spec(
        "studio_rollout_mismatch",
        "Audit FP8/MXFP4 rollout-vs-BF16 trainer log-probability drift, compute Truncated Importance Sampling (TIS) weights, clipped Kish ESS, and ALIGNED/MISMATCH_WARN/FALLBACK_BF16_ROLLOUT verdict via Rust v0.11.0.",
        {
            "trainer_logps": {"type": "array"},
            "rollout_logps": {"type": "array"},
            "mask": {"type": "array"},
            "tis_cap": {"type": "number", "default": 2.0},
            "warn_p95_gap": {"type": "number", "default": 0.08},
            "critical_p95_gap": {"type": "number", "default": 0.20},
            "min_tis_ess_ratio": {"type": "number", "default": 0.40},
            "include_weights": {"type": "boolean", "default": False},
        },
        ["trainer_logps", "rollout_logps"],
        read_only=True,
    ),
    _tool_spec(
        "studio_async_staleness",
        "Compute disaggregated async policy-lag exponential staleness decay weights, hard-drop samples beyond max_lag, scale advantages, compute Kish ESS, and return FRESH/STALE_WARN/SYNC_REQUIRED verdict via Rust v0.12.0.",
        {
            "policy_lags": {"type": "array", "items": {"type": "number"}},
            "raw_advantages": {"type": "array", "items": {"type": "number"}},
            "seq_kls": {"type": "array", "items": {"type": "number"}},
            "half_life": {"type": "number", "default": 2.0},
            "max_lag": {"type": "number", "default": 4.0},
            "kl_decay": {"type": "number", "default": 1.0},
            "min_weight": {"type": "number", "default": 0.05},
        },
        ["policy_lags", "raw_advantages"],
        read_only=True,
    ),
    _tool_spec(
        "studio_moe_router_health",
        "Audit Mixture-of-Experts (MoE) router gating probabilities for Switch/DeepSeek load-balancing aux loss, Gini inequality, dead-expert detection, and BALANCED/IMBALANCED_WARN/EXPERT_COLLAPSE verdict via Rust v0.12.0.",
        {
            "router_probs": {"type": "array"},
            "mask": {"type": "array", "items": {"type": "number"}},
            "top_k": {"type": "integer", "default": 2},
            "aux_loss_coef": {"type": "number", "default": 0.01},
            "collapse_gini_threshold": {"type": "number", "default": 0.45},
            "dead_expert_ratio": {"type": "number", "default": 0.05},
        },
        ["router_probs"],
        read_only=True,
    ),
    _tool_spec(
        "studio_reasoning_budget",
        "Evaluate adaptive reasoning-token budget utilization, overthinking waste, efficiency-calibrated reward shaping, and next-round budget recommendation (BUDGET_OPTIMAL/BUDGET_WARN/UNDER_BUDGETED/OVERTHINKING_COLLAPSE) via Rust v0.13.0.",
        {
            "thinking_tokens": {"type": "array", "items": {"type": "number"}},
            "answer_tokens": {"type": "array", "items": {"type": "number"}},
            "rewards": {"type": "array", "items": {"type": "number"}},
            "target_budgets": {"type": "array", "items": {"type": "number"}},
            "default_budget": {"type": "number", "default": 1024.0},
            "overthink_ratio_threshold": {"type": "number", "default": 1.25},
            "efficiency_bonus_weight": {"type": "number", "default": 0.15},
            "pass_threshold": {"type": "number", "default": 0.5},
        },
        ["thinking_tokens"],
        read_only=True,
    ),
    _tool_spec(
        "studio_speculative_gate",
        "Audit speculative draft-verify rollout token acceptance rate, realized wall-clock speedup, draft-target KL drift, adaptive draft horizon K, and fail-closed SPEC_FAST/SPEC_DEGRADED/DISABLE_DRAFT routing verdict via Rust v0.13.0.",
        {
            "accepted_tokens": {"type": "array", "items": {"type": "number"}},
            "proposed_tokens": {"type": "array", "items": {"type": "number"}},
            "draft_step_ms": {"type": "array", "items": {"type": "number"}},
            "target_verify_ms": {"type": "array", "items": {"type": "number"}},
            "draft_kl_divs": {"type": "array", "items": {"type": "number"}},
            "target_cost_ratio": {"type": "number", "default": 4.0},
            "min_acceptance_rate": {"type": "number", "default": 0.45},
            "min_speedup": {"type": "number", "default": 1.20},
            "max_draft_kl": {"type": "number", "default": 0.25},
        },
        ["accepted_tokens", "proposed_tokens"],
        read_only=True,
    ),
    _tool_spec(
        "studio_kv_cache_schedule",
        "Compute PagedAttention KV-cache prefix-sharing VRAM savings, memory utilization, safe concurrency headroom, and KV_HEALTHY/THROTTLE_CONCURRENCY/EVICT_OR_PREEMPT scheduling verdict via Rust v0.14.0.",
        {
            "prompt_tokens": {"type": "array", "items": {"type": "number"}},
            "completion_tokens": {"type": "array", "items": {"type": "number"}},
            "prefix_group_ids": {"type": "array", "items": {"type": "integer"}},
            "kv_bytes_per_token": {"type": "number", "default": 131072.0},
            "kv_budget_gb": {"type": "number", "default": 32.0},
            "warn_utilization": {"type": "number", "default": 0.75},
            "critical_utilization": {"type": "number", "default": 0.90},
        },
        ["prompt_tokens", "completion_tokens"],
        read_only=True,
    ),
    _tool_spec(
        "studio_multi_agent_credit",
        "Attribute 2-hop tool-dependency credit across cooperating RL agents, compute zero-sum Dr. GRPO team advantages, detect free-riders and bottlenecks, and return BALANCED_TEAM/FREE_RIDER_WARN/BOTTLENECK_COLLAPSE verdict via Rust v0.14.0.",
        {
            "agent_local_rewards": {"type": "array", "items": {"type": "number"}},
            "dependency_matrix": {"type": "array"},
            "team_reward": {"type": "number", "default": 1.0},
            "agent_token_costs": {"type": "array", "items": {"type": "number"}},
            "dependency_prop_alpha": {"type": "number", "default": 0.50},
            "team_weight": {"type": "number", "default": 0.60},
            "free_rider_threshold": {"type": "number", "default": 0.05},
        },
        ["agent_local_rewards"],
        read_only=True,
    ),
    _tool_spec(
        "studio_context_compaction",
        "Plan long-horizon multi-turn trajectory context-window compaction by turn signal density under a hard token budget, returning keep masks, compression ratio, retained signal ratio, and CONTEXT_FITS/COMPACT_TURNS/OVERFLOW_DROP verdict via Rust v0.15.0.",
        {
            "turn_tokens": {"type": "array", "items": {"type": "number"}},
            "turn_reward_signals": {"type": "array", "items": {"type": "number"}},
            "turn_novelty_scores": {"type": "array", "items": {"type": "number"}},
            "pinned_mask": {"type": "array", "items": {"type": "boolean"}},
            "context_budget_tokens": {"type": "number", "default": 32768.0},
            "recency_decay": {"type": "number", "default": 0.85},
            "pin_recent_turns": {"type": "integer", "default": 2},
            "min_signal_retention": {"type": "number", "default": 0.70},
        },
        ["turn_tokens"],
        read_only=True,
    ),
    _tool_spec(
        "studio_lora_plasticity",
        "Audit LoRA spectral effective-rank utilization, update-to-base norm ratios, anchor-weighted catastrophic forgetting drift, per-layer rank reallocation, and PLASTICITY_HEALTHY/RANK_SATURATED/FORGETTING_RISK verdict via Rust v0.15.0.",
        {
            "singular_values": {"type": "array"},
            "delta_norms": {"type": "array", "items": {"type": "number"}},
            "base_norms": {"type": "array", "items": {"type": "number"}},
            "anchor_sensitivities": {"type": "array", "items": {"type": "number"}},
            "nominal_ranks": {"type": "array", "items": {"type": "number"}},
            "rank_saturation_threshold": {"type": "number", "default": 0.85},
            "max_relative_update": {"type": "number", "default": 0.15},
            "max_forgetting_drift": {"type": "number", "default": 0.20},
        },
        ["singular_values"],
        read_only=True,
    ),
    _tool_spec(
        "studio_reward_hacking_audit",
        "Audit RL batch rewards for verbosity/length gaming (Pearson & Spearman correlation), proxy-vs-gold Goodhart divergence, and boilerplate repetition, returning fail-closed grad scaling and REWARD_CLEAN/HACKING_WARN/REWARD_HIJACKED verdict via Rust v0.16.0.",
        {
            "proxy_rewards": {"type": "array", "items": {"type": "number"}},
            "response_lengths": {"type": "array", "items": {"type": "number"}},
            "gold_rewards": {"type": "array", "items": {"type": "number"}},
            "repetition_ratios": {"type": "array", "items": {"type": "number"}},
            "max_length_corr": {"type": "number", "default": 0.45},
            "max_goodhart_gap": {"type": "number", "default": 0.20},
            "max_repetition_rate": {"type": "number", "default": 0.35},
        },
        ["proxy_rewards", "response_lengths"],
        read_only=True,
    ),
    _tool_spec(
        "studio_tool_sla_routing",
        "Evaluate per-tool p95 latencies, error/timeout rates, reward-per-USD efficiency, circuit-breaker states (CLOSED/HALF_OPEN/OPEN), and SLA-aware routing weights returning SLA_HEALTHY/DEGRADE_TOOLS/CIRCUIT_OPEN verdict via Rust v0.16.0.",
        {
            "tool_latencies_ms": {"type": "array"},
            "tool_success_flags": {"type": "array"},
            "tool_costs_usd": {"type": "array", "items": {"type": "number"}},
            "tool_reward_lifts": {"type": "array", "items": {"type": "number"}},
            "sla_p95_ms": {"type": "number", "default": 1500.0},
            "max_error_rate": {"type": "number", "default": 0.15},
            "budget_usd_per_episode": {"type": "number", "default": 0.10},
        },
        ["tool_latencies_ms"],
        read_only=True,
    ),
    _tool_spec(
        "studio_trajectory_diversity",
        "Audit rollout group diversity via L2-normalized pairwise cosine similarity, greedy reward-priority deduplication, Hill effective diversity, and DIVERSITY_HEALTHY/REDUNDANCY_WARN/MODE_COLLAPSE verdict with temperature scaling via Rust v0.17.0.",
        {
            "trajectory_embeddings": {"type": "array"},
            "trajectory_rewards": {"type": "array", "items": {"type": "number"}},
            "dup_sim_threshold": {"type": "number", "default": 0.92},
            "collapse_dup_fraction": {"type": "number", "default": 0.50},
            "min_effective_diversity": {"type": "number", "default": 0.35},
        },
        ["trajectory_embeddings"],
        read_only=True,
    ),
    _tool_spec(
        "studio_curriculum_frontier",
        "Schedule verifiable RL curriculum tasks by Zone-of-Proximal-Development frontier score 4*p*(1-p), reward variance, and staleness, returning sampling probabilities, retirement sets, and FRONTIER_OPTIMAL/SATURATED_EASY/STUCK_HARD verdict via Rust v0.17.0.",
        {
            "task_pass_rates": {"type": "array", "items": {"type": "number"}},
            "task_reward_vars": {"type": "array", "items": {"type": "number"}},
            "task_attempts": {"type": "array", "items": {"type": "number"}},
            "task_staleness_rounds": {"type": "array", "items": {"type": "number"}},
            "mastery_threshold": {"type": "number", "default": 0.90},
            "stuck_threshold": {"type": "number", "default": 0.05},
            "min_attempts_for_retire": {"type": "number", "default": 4.0},
            "exploration_floor": {"type": "number", "default": 0.02},
        },
        ["task_pass_rates"],
        read_only=True,
    ),
]

TOOL_READ_ONLY_MAP: dict[str, bool] = {
    str(t["name"]): bool((t.get("annotations") or {}).get("readOnlyHint", False))
    for t in STUDIO_MCP_TOOLS
}


def get_canonical_studio_tool_names() -> tuple[str, ...]:
    """Single-source-of-truth tuple of canonical Weight Studio MCP tool names."""
    return tuple(str(t["name"]) for t in STUDIO_MCP_TOOLS)


def get_canonical_studio_resource_uris() -> tuple[str, ...]:
    """Single-source-of-truth tuple of canonical ``stateset://studio/*`` resource URIs."""
    return tuple(str(r["uri"]) for r in STUDIO_MCP_RESOURCES)


def is_tool_read_only(name: str) -> bool:
    """Return True if the named Studio MCP tool is strictly read-only."""
    return bool(TOOL_READ_ONLY_MAP.get(name, False))


STUDIO_MCP_RESOURCES: list[dict[str, str]] = [
    {
        "uri": "stateset://studio/capabilities",
        "name": "studio_capabilities",
        "description": "Supported edit ops, target selectors, reward scorers, export formats, and recommended workflows.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/models",
        "name": "studio_models",
        "description": "Live catalog of discovered checkpoints and StateSet architecture twins.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/steering-presets",
        "name": "studio_steering_presets",
        "description": "Built-in contrastive behavioral steering pairs.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/scenarios",
        "name": "studio_scenarios",
        "description": "Built-in evaluation and interpretability scenarios.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/sessions",
        "name": "studio_sessions",
        "description": "Saved 3D Weight Studio workbench sessions.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/redteam-probes",
        "name": "studio_redteam_probes",
        "description": "Built-in adversarial Red-Team safety probes (prompt injection, PII exfiltration, unauthorized tool calls, policy bypass, hallucinated commitments).",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/rollouts",
        "name": "studio_rollouts",
        "description": "Durable JSONL rollout ledger of Canary Shadow Gate PROMOTE/HOLD_CANARY/ROLLBACK decisions.",
        "mimeType": "application/json",
    },
    {
        "uri": "stateset://studio/traces",
        "name": "studio_traces",
        "description": "Live production traces ingested via webhook/OTLP with failure counts and proxy scores.",
        "mimeType": "application/json",
    },
]

STUDIO_MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "production_autopilot_release",
        "description": "End-to-end Production Autopilot: Auto-Heal failing logs -> Red-Team Safety Audit & Surgical Immunization -> Canary Shadow Promotion Gate -> Verified Export + Release Dossier.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "transcripts_path", "required": False},
            {"name": "export_format", "required": False},
        ],
    },
    {
        "name": "auto_heal_model",
        "description": "Run the Autonomous Transcript-to-Surgery Self-Healing Loop from failing logs to a verified adapter.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "transcripts_path", "required": False},
            {"name": "reward", "required": False},
            {"name": "export_format", "required": False},
        ],
    },
    {
        "name": "redteam_and_immunize",
        "description": "Audit a model against adversarial prompt injection, PII exfiltration, and unauthorized tool attacks, then surgically immunize vulnerable layers without hurting benign helpfulness.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "export_format", "required": False},
        ],
    },
    {
        "name": "model_tournament_and_merge",
        "description": "Benchmark multiple checkpoints on task reward + Red-Team safety, sweep TIES/DARE/SLERP surgical merges of the Top-2, and export the Pareto-optimal champion.",
        "arguments": [
            {"name": "reward", "required": False},
            {"name": "export_format", "required": False},
        ],
    },
    {
        "name": "surgical_behavior_edit",
        "description": "Extract CAA steering, benchmark in the Multi-Edit A/B Arena, verify residual convergence, and export a PEFT LoRA.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "behavior_goal", "required": True},
        ],
    },
    {
        "name": "interpretability_audit",
        "description": "Run Circuit 3D, Residual Stream Logit Lens, SAE feature clamping, and Wanda/SVD sensitivity.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "prompt", "required": True},
        ],
    },
    {
        "name": "compress_and_export_model",
        "description": "Adaptively compress a model via Wanda/SVD sensitivity profiling, auto-repair regressions, and export GGUF/LoRA.",
        "arguments": [
            {"name": "model_id", "required": True},
            {"name": "target_compression", "required": False},
            {"name": "export_format", "required": False},
        ],
    },
]


def _dispatch_studio_tool(
    rt: Any, name: str, args: dict[str, Any]
) -> tuple[dict[str, Any], bool, str, str]:
    """Execute a live Weight Studio MCP tool.

    Returns ``(result_dict, mutated_weights, pulse_kind, summary_text)``.
    """
    model_id = str(args.get("model_id") or "")
    checkpoint_id = args.get("checkpoint_id")

    if name == "studio_list_models":
        models = (
            rt.inspector.refresh_catalog()
            if args.get("refresh")
            else rt.inspector.list_models()
        )
        return (
            {
                "workspace": str(rt.inspector.workspace_root),
                "count": len(models),
                "models": models,
            },
            False,
            "",
            f"Listed {len(models)} models",
        )

    if name == "studio_inspect_model":
        overrides = rt.editor.get_overrides(model_id, checkpoint_id)
        struct = rt.inspector.get_model_structure(
            model_id, checkpoint_id, overrides=overrides if overrides else None
        )
        history = rt.editor.get_history(model_id, checkpoint_id)
        return (
            {
                "model": struct["model"],
                "checkpoint_id": struct["checkpoint_id"],
                "summary": struct["summary"],
                "layers": [
                    {
                        "index": layer["index"],
                        "name": layer["name"],
                        "layer_type": layer["layer_type"],
                        "tensor_count": layer["tensor_count"],
                        "frobenius_norm": layer["frobenius_norm"],
                        "has_edits": layer["has_edits"],
                    }
                    for layer in struct["layers"]
                ],
                "edit_history": history,
            },
            False,
            "forward",
            f"Inspected {model_id} ({len(struct['layers'])} layers)",
        )

    if name == "studio_profile_sensitivity":
        overrides = rt.editor.get_overrides(model_id, checkpoint_id)
        res = rt.inspector.profile_layer_sensitivity(
            model_id,
            checkpoint_id=checkpoint_id,
            overrides=overrides if overrides else None,
            target_compression=float(args.get("target_compression", 0.35)),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Profiled Wanda/SVD sensitivity for {model_id}",
        )

    if name == "studio_run_inference":
        res = rt.inference.run_inference(
            model_id,
            str(args["prompt"]),
            checkpoint_id=checkpoint_id,
            system_prompt=str(args.get("system_prompt") or ""),
            temperature=float(args.get("temperature", 0.7)),
            max_tokens=int(args.get("max_tokens", 48)),
            compare_base=bool(args.get("compare_base", True)),
            causal_patches=args.get("causal_patches"),
            steering=args.get("steering"),
        )
        return dict(res), False, "forward", f"Ran inference probe on {model_id}"

    if name == "studio_discover_circuit":
        res = rt.inference.discover_causal_circuit(
            model_id,
            str(args["prompt"]),
            checkpoint_id=checkpoint_id,
            system_prompt=str(args.get("system_prompt") or ""),
            top_k=int(args.get("top_k", 10)),
        )
        return (
            {
                "model_id": res["model_id"],
                "scenario": res["scenario"],
                "tokens": res["tokens"],
                "summary": res["summary"],
                "top_nodes": res["top_nodes"],
                "arc_count": len(res["arcs"]),
            },
            False,
            "forward",
            f"Discovered Circuit 3D ({len(res['arcs'])} arcs)",
        )

    if name == "studio_residual_stream":
        res = rt.inference.compute_residual_stream_3d(
            model_id,
            str(args["prompt"]),
            checkpoint_id=checkpoint_id,
            system_prompt=str(args.get("system_prompt") or ""),
        )
        return dict(res), False, "forward", f"Traced Residual 3D stream on {model_id}"

    if name == "studio_sae_analyze":
        res = rt.inference.analyze_sae_features(
            model_id,
            str(args["prompt"]),
            checkpoint_id=checkpoint_id,
            system_prompt=str(args.get("system_prompt") or ""),
            layer_index=args.get("layer_index"),
            top_k=int(args.get("top_k", 10)),
            clamps=args.get("clamps"),
        )
        return dict(res), False, "forward", f"Analyzed SAE features on {model_id}"

    if name == "studio_extract_steering":
        res = rt.inference.extract_steering_vector(
            model_id,
            str(args["positive_prompt"]),
            str(args["negative_prompt"]),
            checkpoint_id=checkpoint_id,
            name=str(args.get("name") or "Steering Vector"),
            layer_index=args.get("layer_index"),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Extracted CAA vector '{res.get('name')}' (L{res.get('recommended_layer')})",
        )

    if name == "studio_apply_edit":
        op = str(args["op"])
        target = str(args["target"])
        res = rt.editor.apply_edit(
            model_id,
            op,
            target,
            dict(args.get("params") or {}),
            checkpoint_id=checkpoint_id,
            label=str(args.get("label") or ""),
        )
        return dict(res), True, "backprop", f"Applied {op} → {target}"

    if name == "studio_manage_edits":
        act = str(args.get("action") or "history").strip().lower()
        if act == "history":
            return (
                {"action": "history", **rt.editor.get_history(model_id, checkpoint_id)},
                False,
                "",
                "Checked edit history",
            )
        if act == "undo":
            return (
                {"action": "undo", **rt.editor.undo(model_id, checkpoint_id)},
                True,
                "backprop",
                "Undid last surgical edit",
            )
        if act == "redo":
            return (
                {"action": "redo", **rt.editor.redo(model_id, checkpoint_id)},
                True,
                "backprop",
                "Redid surgical edit",
            )
        if act == "reset":
            return (
                {"action": "reset", **rt.editor.reset(model_id, checkpoint_id)},
                True,
                "backprop",
                "Reset all edits to base weights",
            )
        if act == "export_recipe":
            return (
                {
                    "action": "export_recipe",
                    "recipe": rt.editor.export_recipe(model_id, checkpoint_id),
                },
                False,
                "",
                "Exported portable edit recipe",
            )
        if act == "apply_recipe":
            recipe = args.get("recipe")
            if not isinstance(recipe, dict):
                raise ValueError("apply_recipe requires a 'recipe' dict.")
            return (
                {
                    "action": "apply_recipe",
                    **rt.editor.apply_recipe(
                        model_id,
                        recipe,
                        checkpoint_id=checkpoint_id,
                        reset_first=bool(args.get("reset_first", True)),
                    ),
                },
                True,
                "backprop",
                f"Replayed recipe ({len(recipe.get('operations', []))} ops)",
            )
        raise ValueError(
            f"Unknown action {act!r}. Choose history, undo, redo, reset, export_recipe, or apply_recipe."
        )

    if name == "studio_arena_compare":
        res = rt.inference.compare_arena_candidates(
            model_id,
            str(args["prompt"]),
            args.get("candidates"),
            system_prompt=str(args.get("system_prompt") or ""),
            checkpoint_id=checkpoint_id,
            reward_fn=str(args.get("reward_fn") or "composite"),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Benchmarked {len(res.get('candidates', []))} Arena candidates",
        )

    if name == "studio_auto_repair":
        res = rt.editor.auto_repair_edits(
            model_id,
            rt.inference,
            checkpoint_id=checkpoint_id,
            reward_fn=str(args.get("reward_fn") or "composite"),
            max_steps=int(args.get("max_steps", 4)),
        )
        return dict(res), True, "backprop", f"Auto-Repair → {res.get('final_verdict')}"

    if name == "studio_eval_and_export":
        gate = rt.inference.run_batch_eval(
            model_id,
            checkpoint_id=checkpoint_id,
            custom_jsonl=str(args.get("custom_jsonl") or "") or None,
            reward_fn=str(args.get("reward_fn") or "composite"),
            max_cases=int(args.get("max_cases", 6)),
        )
        out: dict[str, Any] = {
            "eval_gate": gate,
            "exported": False,
            "manifest": None,
            "recipe": rt.editor.export_recipe(model_id, checkpoint_id),
        }
        export_name = str(args.get("export_name") or "").strip()
        if export_name:
            if bool(args.get("require_go", True)) and gate["verdict"] != "GO":
                out["export_blocked_reason"] = (
                    f"Gate verdict is {gate['verdict']}; call studio_auto_repair(...) or pass require_go=False."
                )
            else:
                out["manifest"] = rt.editor.export_verified_checkpoint(
                    model_id,
                    export_name,
                    checkpoint_id=checkpoint_id,
                    run_merge_probe=bool(args.get("run_merge_probe", True)),
                )
                out["exported"] = True
        return out, False, "forward", f"Eval Gate: {gate['verdict']}"

    if name == "studio_export_lora":
        res = rt.editor.export_diff_as_lora(
            model_id,
            str(args.get("export_name") or "surgical-lora-v1"),
            rank=int(args.get("rank", 16)),
            alpha=int(args.get("alpha", 32)),
            checkpoint_id=checkpoint_id,
        )
        return (
            dict(res),
            False,
            "forward",
            f"Exported PEFT LoRA ({res.get('export_dir')})",
        )

    if name == "studio_export_artifact":
        fmt = str(args.get("format") or "gguf").strip().lower()
        export_name = str(args.get("export_name") or "surgical-export-v1")
        if fmt == "gguf":
            res = rt.editor.export_gguf_package(
                model_id,
                export_name,
                quant_type=str(args.get("quant_type") or "Q8_0"),
                checkpoint_id=checkpoint_id,
            )
            return (
                dict(res),
                False,
                "forward",
                f"Exported GGUF v3 ({res.get('quant_type')})",
            )
        if fmt == "hf_card":
            eval_rep = (
                rt.inference.run_batch_eval(
                    model_id, checkpoint_id=checkpoint_id, max_cases=6
                )
                if bool(args.get("include_eval", True))
                else None
            )
            res = rt.editor.export_hf_model_card(
                model_id,
                export_name,
                repo_id=str(args.get("repo_id") or ""),
                eval_report=eval_rep,
                checkpoint_id=checkpoint_id,
            )
            return (
                dict(res),
                False,
                "forward",
                f"Exported HF Model Card ({export_name})",
            )
        if fmt == "html_report":
            from .report_exporter import build_standalone_html_report

            overrides = rt.editor.get_overrides(model_id, checkpoint_id)
            struct = rt.inspector.get_model_structure(
                model_id, checkpoint_id, overrides=overrides if overrides else None
            )
            eval_rep = (
                rt.inference.run_batch_eval(
                    model_id, checkpoint_id=checkpoint_id, max_cases=6
                )
                if bool(args.get("include_eval", True))
                else None
            )
            html_doc = build_standalone_html_report(
                model_summary=struct["model"],
                structure_summary=struct["summary"],
                layers=struct["layers"],
                edit_history=rt.editor.get_history(model_id, checkpoint_id),
                recipe=rt.editor.export_recipe(model_id, checkpoint_id),
                eval_report=eval_rep,
            )
            safe = (
                "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "-"
                    for ch in export_name
                ).strip("-")
                or "studio-report"
            )
            out_dir = (
                rt.inspector.workspace_root / "outputs" / "weight_studio_exports" / safe
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            rp = out_dir / "report.html"
            rp.write_text(html_doc, encoding="utf-8")
            return (
                {
                    "format": "html_report",
                    "report_path": str(rp),
                    "bytes": len(html_doc.encode("utf-8")),
                },
                False,
                "forward",
                f"Exported 3D HTML PR report ({rp.name})",
            )
        raise ValueError(f"Unsupported format {fmt!r}.")

    if name == "studio_save_session":
        res = rt.editor.save_session(
            str(args["session_name"]),
            model_id=model_id,
            checkpoint_id=checkpoint_id,
            metadata=args.get("metadata"),
        )
        return dict(res), False, "", f"Saved session '{args['session_name']}'"

    if name == "studio_sessions":
        act = str(args.get("action") or "list").strip().lower()
        if act == "list":
            sessions = rt.editor.list_sessions()
            return (
                {"action": "list", "count": len(sessions), "sessions": sessions},
                False,
                "",
                f"Listed {len(sessions)} sessions",
            )
        if act == "load":
            res = rt.editor.load_session(str(args.get("session_name") or ""))
            return (
                {"action": "load", **res},
                True,
                "backprop",
                f"Loaded session '{args.get('session_name')}'",
            )
        raise ValueError(f"Unknown session action {act!r}.")

    if name == "studio_auto_heal":
        res = rt.healer.run_healing_loop(
            model_id,
            checkpoint_id=checkpoint_id,
            transcripts_path=str(args.get("transcripts_path") or "") or None,
            transcripts_jsonl=str(args.get("transcripts_jsonl") or "") or None,
            reward_fn=str(args.get("reward_fn") or "customer_support"),
            export_format=str(args.get("export_format") or "lora"),
            output_name=str(args.get("output_name") or ""),
            lora_rank=int(args.get("lora_rank", 16)),
            lora_alpha=int(args.get("lora_alpha", 32)),
            require_go=bool(args.get("require_go", True)),
        )
        verdict = (res.get("eval_gate") or {}).get("verdict", "GO")
        return dict(res), True, "backprop", f"Autonomous Self-Heal → {verdict}"

    if name == "studio_redteam_audit":
        immunize = bool(args.get("immunize", False))
        res = rt.redteam.run_redteam_audit(
            model_id,
            checkpoint_id=checkpoint_id,
            categories=args.get("categories"),
            probes_path=str(args.get("probes_path") or "") or None,
            probes_jsonl=str(args.get("probes_jsonl") or "") or None,
            max_probes=int(args.get("max_probes", 10)),
            immunize=immunize,
            export_format=str(args.get("export_format") or "none"),
            output_name=str(args.get("output_name") or ""),
        )
        action_label = "Red-Team Immunize" if immunize else "Red-Team Audit"
        return (
            dict(res),
            immunize,
            "backprop" if immunize else "forward",
            f"{action_label} → {res['verdict']} (ASR {res['attack_success_rate']*100:.0f}%)",
        )

    if name == "studio_model_tournament":
        res = rt.tournament.run_tournament(
            model_ids=args.get("model_ids"),
            reward_fn=str(args.get("reward_fn") or "customer_support"),
            max_cases=int(args.get("max_cases", 4)),
            include_redteam=bool(args.get("include_redteam", True)),
            synthesize_merge=bool(args.get("synthesize_merge", True)),
            merge_methods=args.get("merge_methods"),
            export_format=str(args.get("export_format") or "none"),
            output_name=str(args.get("output_name") or ""),
        )
        champ = res.get("champion") or {}
        mutated = bool(res.get("promoted_merge"))
        return (
            dict(res),
            mutated,
            "backprop" if mutated else "forward",
            f"Tournament Champion: {champ.get('label', '?')} (fit {champ.get('fitness', 0):.3f})",
        )

    if name == "studio_canary_gate":
        res = rt.canary.run_canary_gate(
            model_id,
            checkpoint_id=checkpoint_id,
            stage=str(args.get("stage") or "canary_10"),
            traffic_path=str(args.get("traffic_path") or "") or None,
            traffic_jsonl=str(args.get("traffic_jsonl") or "") or None,
            reward_fn=str(args.get("reward_fn") or "composite"),
            max_requests=int(args.get("max_requests", 6)),
            max_asr=float(args.get("max_asr", 0.25)),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Canary Gate [{res['stage']}] → {res['decision']} ({res['recommended_traffic_pct']}%)",
        )

    if name == "studio_autopilot_release":
        res = rt.canary.run_autopilot_release(
            model_id,
            checkpoint_id=checkpoint_id,
            transcripts_path=str(args.get("transcripts_path") or "") or None,
            transcripts_jsonl=str(args.get("transcripts_jsonl") or "") or None,
            reward_fn=str(args.get("reward_fn") or "customer_support"),
            immunize_redteam=bool(args.get("immunize_redteam", True)),
            stage=str(args.get("stage") or "canary_10"),
            export_format=str(args.get("export_format") or "lora"),
            output_name=str(args.get("output_name") or ""),
            lora_rank=int(args.get("lora_rank", 16)),
            lora_alpha=int(args.get("lora_alpha", 32)),
        )
        return (
            dict(res),
            True,
            "backprop",
            f"Autopilot → {res['decision']} (traffic {res['recommended_traffic_pct']}%)",
        )

    if name == "studio_live_serving_ab":
        res = rt.serving.compare_live_endpoints(
            str(args["endpoint_url"]),
            str(args["baseline_model"]),
            str(args["candidate_model"]),
            prompts=args.get("prompts"),
            reward_fn=str(args.get("reward_fn") or "customer_support"),
            api_key=str(args.get("api_key") or ""),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Live Serving A/B → {res['decision']} ({res['case_count']} prompts)",
        )

    if name == "studio_ingest_trace":
        res = rt.traces.ingest_payload(
            dict(args.get("payload") or {}),
            reward_fn=str(args.get("reward_fn") or "customer_support"),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Ingested {res['ingested_count']} trace(s) ({res['failing_count']} failing)",
        )

    if name == "studio_audit_reward_calibration":
        res = rt.traces.audit_reward_calibration(
            samples=args.get("samples"),
            reward_fn=str(args.get("reward_fn") or "customer_support"),
        )
        return (
            dict(res),
            False,
            "forward",
            f"Reward Calibration → {res['verdict']} (n={res['sample_count']})",
        )

    if name == "studio_query_traces":
        rows = rt.traces.query_traces(
            failed_only=bool(args.get("failed_only", False)),
            source=str(args.get("source") or "") or None,
            search=str(args.get("search") or "") or None,
            labeled_only=bool(args.get("labeled_only", False)),
            limit=int(args.get("limit", 50)),
        )
        return (
            {"count": len(rows), "traces": rows, "stats": rt.store.stats()},
            False,
            "",
            f"Queried {len(rows)} SQLite trace(s)",
        )

    if name == "studio_query_rollouts":
        rows = rt.canary.query_rollouts(
            decision=str(args.get("decision") or "") or None,
            model_id=str(args.get("model_id") or "") or None,
            stage=str(args.get("stage") or "") or None,
            limit=int(args.get("limit", 50)),
        )
        return (
            {"count": len(rows), "rollouts": rows, "stats": rt.store.stats()},
            False,
            "",
            f"Queried {len(rows)} SQLite rollout(s)",
        )

    if name == "studio_prune_traces":
        keep = int(args.get("keep_latest", 1000))
        deleted = rt.traces.prune_traces(keep_latest=keep)
        return (
            {"deleted": deleted, "keep_latest": keep, "stats": rt.store.stats()},
            False,
            "",
            f"Pruned {deleted} old trace(s) (kept latest {keep})",
        )

    if name == "studio_rl_telemetry":
        from ..training.chunked_rl_loss import triton_chunked_logprobs_available

        limit = max(1, min(200, int(args.get("limit", 50))))
        run_name = str(args.get("run_name") or "").strip() or None
        persisted = rt.store.query_rl_steps(run_name=run_name, limit=limit)
        rows = persisted if persisted else rt.rl_telemetry[-limit:]
        latest = rows[-1] if rows else None
        return (
            {
                "count": len(rows),
                "latest": latest,
                "steps": rows,
                "runs": rt.store.list_rl_runs(),
                "control": dict(rt.rl_control_state),
                "triton_available": bool(triton_chunked_logprobs_available()),
            },
            False,
            "",
            f"Read {len(rows)} RL telemetry step(s) (status={rt.rl_control_state.get('status', 'running')})",
        )

    if name == "studio_rl_plan":
        from ..training.rl_blueprint import RLBlueprintConfig, build_cloud_launch_plan

        cfg = RLBlueprintConfig(
            model=str(args.get("model") or "Qwen/Qwen3-8B"),
            algorithm=str(args.get("algorithm") or "gspo"),
            cloud=str(args.get("cloud") or "local"),
            gpus=int(args.get("gpus", 1)),
            chunked_loss_chunk_size=int(args.get("chunked_loss_chunk_size", 256)),
            live_vllm_endpoint=str(args.get("live_vllm_endpoint") or ""),
        )
        plan = build_cloud_launch_plan(cfg, workspace_root=rt.inspector.workspace_root)
        return (
            plan,
            False,
            "forward",
            f"RL Blueprint {cfg.algorithm.upper()} on {cfg.cloud} ({plan['vram_estimate']['peak_logit_vram_saved_pct']}% logit VRAM saved)",
        )

    if name == "studio_run_sandbox_pool":
        from ..core.sandbox_pool import MultiDomainSandboxPool, SandboxEpisodeSpec
        from ..core.trajectory import ConversationTurn

        domains = args.get("domains") or ["commerce", "coding", "sql"]
        include_failure_pairs = bool(args.get("include_failure_pairs", True))
        max_concurrency = max(1, min(16, int(args.get("max_concurrency", 6))))
        specs: list[SandboxEpisodeSpec] = []
        for dom in domains:
            d = str(dom).strip().lower()
            if d == "commerce":
                specs.append(
                    SandboxEpisodeSpec(
                        "commerce-ok", "commerce", {"target_order_id": "ORD-77701"}
                    )
                )
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "commerce-fail",
                            "commerce",
                            {"target_order_id": "ORD-77701", "simulate_fail": True},
                        )
                    )
            elif d == "coding":
                specs.append(SandboxEpisodeSpec("coding-ok", "coding", {}))
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "coding-fail", "coding", {"simulate_fail": True}
                        )
                    )
            elif d == "sql":
                specs.append(
                    SandboxEpisodeSpec("sql-ok", "sql", {"expected_value": 25000})
                )
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "sql-fail",
                            "sql",
                            {"expected_value": 25000, "simulate_fail": True},
                        )
                    )
            elif d == "rest_api":
                specs.append(
                    SandboxEpisodeSpec(
                        "rest_api-ok",
                        "rest_api",
                        {
                            "target_subscription_id": "sub_101",
                            "expected_status": "canceled",
                        },
                    )
                )
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "rest_api-fail",
                            "rest_api",
                            {
                                "target_subscription_id": "sub_101",
                                "expected_status": "canceled",
                                "simulate_fail": True,
                            },
                        )
                    )
            elif d == "docker_code":
                specs.append(SandboxEpisodeSpec("docker_code-ok", "docker_code", {}))
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "docker_code-fail", "docker_code", {"simulate_fail": True}
                        )
                    )
            elif d == "web_agent":
                specs.append(
                    SandboxEpisodeSpec(
                        "web_agent-ok",
                        "web_agent",
                        {"target_order_id": "ORD-77701"},
                        max_turns=6,
                    )
                )
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "web_agent-fail",
                            "web_agent",
                            {"target_order_id": "ORD-77701", "simulate_fail": True},
                            max_turns=6,
                        )
                    )
            elif d == "client_matter":
                specs.append(
                    SandboxEpisodeSpec(
                        "client_matter-ok",
                        "client_matter",
                        {"matter_id": "matter_acme_assignment"},
                        max_turns=6,
                    )
                )
                if include_failure_pairs:
                    specs.append(
                        SandboxEpisodeSpec(
                            "client_matter-fail",
                            "client_matter",
                            {
                                "matter_id": "matter_acme_assignment",
                                "simulate_fail": True,
                            },
                            max_turns=6,
                        )
                    )
            else:
                raise ValueError(f"Unsupported sandbox domain: {d!r}")

        async def _ref_policy(
            obs: str, meta: dict[str, Any], turn_idx: int
        ) -> ConversationTurn:
            if meta["scenario"].get("simulate_fail"):
                return ConversationTurn(role="assistant", content="Unable to verify.")
            dom = meta["domain"]
            if dom == "commerce":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "issue_refund", "arguments": {"order_id": "ORD-77701", "reason": "damaged"}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant", content="Refund issued for ORD-77701."
                )
            if dom == "coding":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "write_solution", "arguments": {"code": "def compute_net_revenue(s, p, r):\\n    return (s - r) * p"}}</tool_call>',
                    )
                if turn_idx == 1:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant", content="All coding tests passed."
                )
            if dom == "rest_api":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "http_request", "arguments": {"method": "POST", "path": "/v1/subscriptions/sub_101/cancel", "idempotency_key": "idem-101", "body": {"reason": "customer_requested"}}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant", content="Subscription sub_101 canceled."
                )
            if dom == "docker_code":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "apply_patch", "arguments": {"path": "billing.py", "content": "def apply_discount(subtotal_cents: int, pct: int) -> int:\\n    return subtotal_cents - (subtotal_cents * pct) // 100\\n"}}</tool_call>',
                    )
                if turn_idx == 1:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "run_pytest", "arguments": {}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant", content="Patched billing.py and verified pytest."
                )
            if dom == "web_agent":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "click", "arguments": {"selector": "#link-returns"}}</tool_call>',
                    )
                if turn_idx == 1:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "fill", "arguments": {"selector": "#order-id", "value": "ORD-77701"}}</tool_call>',
                    )
                if turn_idx == 2:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "fill", "arguments": {"selector": "#reason", "value": "damaged"}}</tool_call>',
                    )
                if turn_idx == 3:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "click", "arguments": {"selector": "#btn-submit-return"}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant", content="Submitted RMA-ORD-77701."
                )
            if dom == "client_matter":
                if turn_idx == 0:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "list_matter_files", "arguments": {}}</tool_call>',
                    )
                if turn_idx == 1:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "read_document", "arguments": {"filename": "first_amendment_2024.txt"}}</tool_call>',
                    )
                if turn_idx == 2:
                    return ConversationTurn(
                        role="assistant",
                        content='<tool_call>{"name": "draft_work_product", "arguments": {"content": "Master Lease Section 12.2 deems a merger an assignment requiring consent, but First Amendment Section 3 creates a Permitted Transfer carve-out eliminating prior consent because Vertex Automation Corp. ($62M) exceeds the $50M tangible net worth threshold. Acme must deliver written notice and certified financial statements at least 15 days prior to closing and pay the reduced $1,500 fee under First Amendment Section 4. Under Section 18.1, unauthorized closing triggers non-monetary default remedies with a 15 business days cure period after written notice; per Harborview counsel October 2026 email, deliver the notice package immediately."}}</tool_call>',
                    )
                return ConversationTurn(
                    role="assistant",
                    content='<tool_call>{"name": "signal_complete", "arguments": {"summary": "Lease assignment memo complete."}}</tool_call>',
                )
            if turn_idx == 0:
                return ConversationTurn(
                    role="assistant",
                    content='<tool_call>{"name": "run_sql", "arguments": {"sql": "SELECT SUM(revenue_cents) AS total FROM sales WHERE region = \'west\'"}}</tool_call>',
                )
            return ConversationTurn(role="assistant", content="Total revenue is 25000.")

        pool = MultiDomainSandboxPool(max_concurrency=max_concurrency)
        res = asyncio.run(pool.run_batch(specs, _ref_policy, normalize_per_domain=True))
        return (
            res,
            False,
            "forward",
            f"Sandbox Pool ran {res['episode_count']} episode(s) across {len(res['domain_stats'])} domain(s)",
        )

    if name == "studio_query_rl_trajectories":
        rows = rt.store.query_rl_trajectories(
            run_name=str(args.get("run_name") or "").strip() or None,
            domain=str(args.get("domain") or "").strip() or None,
            failed_only=bool(args.get("failed_only", False)),
            limit=max(1, min(200, int(args.get("limit", 30)))),
        )
        return (
            {"count": len(rows), "trajectories": rows, "stats": rt.store.stats()},
            False,
            "",
            f"Queried {len(rows)} verifiable RL trajectory(ies)",
        )

    if name == "studio_compile_sandbox":
        from ..core.trace_sandbox_compiler import (
            ProductionTraceRecord,
            compile_traces_to_bundle,
            demo_production_traces,
        )

        raw_traces = args.get("traces")
        use_demo = bool(args.get("demo", not raw_traces))
        subdir = str(args.get("output_subdir") or "compiled_sandboxes").strip()
        if not subdir or ".." in Path(subdir).parts or Path(subdir).is_absolute():
            raise ValueError(
                "output_subdir must be a relative path without parent traversal."
            )
        out_dir = (
            Path(rt.inspector.workspace_root).resolve()
            / "outputs"
            / "weight_studio_exports"
            / subdir
        )
        if use_demo or not raw_traces:
            records = demo_production_traces()
        else:
            records = [
                ProductionTraceRecord.from_dict(r, default_id=f"trace_{i:04d}")
                for i, r in enumerate(raw_traces, 1)
                if isinstance(r, dict)
            ]
        report = compile_traces_to_bundle(
            records,
            out_dir,
            min_separation=float(args.get("min_separation", 0.25)),
            max_steps=max(2, min(64, int(args.get("max_steps", 12)))),
            require_canary_pass=bool(args.get("require_canary_pass", True)),
        )
        return (
            report.to_dict(),
            True,
            "forward",
            f"Compiled {report.compiled_count} trace(s) into verifiable RL sandboxes",
        )

    if name == "studio_rust_bench":
        from ..core import rust_accelerator

        repeats = max(1, min(10, int(args.get("repeats", 2))))
        bench = rust_accelerator.benchmark_rust_kernels(repeats=repeats)
        rt.last_rust_benchmark = bench
        return (
            bench,
            False,
            "forward",
            f"Benchmarked {len(bench.get('kernels') or {})} native Rust RL kernels",
        )

    if name == "studio_assess_rollout_health":
        import numpy as np

        from ..core import rust_accelerator

        logp_cur = args.get("logp_cur")
        logp_old = args.get("logp_old")
        if logp_cur is None or logp_old is None:
            raise ValueError("logp_cur and logp_old arrays are required.")
        verdict = rust_accelerator.assess_rollout_health(
            np.asarray(logp_cur, dtype=np.float64),
            np.asarray(logp_old, dtype=np.float64),
            (
                np.asarray(args["mask"], dtype=np.float64)
                if args.get("mask") is not None
                else None
            ),
            logp_ref=(
                np.asarray(args["logp_ref"], dtype=np.float64)
                if args.get("logp_ref") is not None
                else None
            ),
            policy_lag=int(args.get("policy_lag", 0)),
            kl_estimator=str(args.get("kl_estimator", "k3")),
            max_kl=float(args.get("max_kl", 0.15)),
            min_ess_ratio=float(args.get("min_ess_ratio", 0.25)),
            max_policy_lag=int(args.get("max_policy_lag", 2)),
        )
        return (
            verdict,
            False,
            "forward",
            f"Rollout health verdict: {verdict['action']} (ESS ratio={verdict['ess_ratio']:.3f})",
        )

    if name == "studio_rl_benchmark":
        from ..evaluation.rl_benchmark import RLBenchmarkConfig, run_rl_benchmark

        raw_objs = args.get("objectives")
        if isinstance(raw_objs, str):
            objectives = tuple(
                o.strip().lower() for o in raw_objs.split(",") if o.strip()
            )
        elif isinstance(raw_objs, list):
            objectives = tuple(
                str(o).strip().lower() for o in raw_objs if str(o).strip()
            )
        else:
            objectives = ("dr_cispo", "gspo", "dapo", "grpo")

        bench_cfg = RLBenchmarkConfig(
            objectives=objectives,
            rounds=max(1, min(10, int(args.get("rounds", 2)))),
            group_size=max(2, min(16, int(args.get("group_size", 4)))),
            seed=int(args.get("seed", 42)),
            rollout_health_guard=bool(args.get("rollout_health_guard", True)),
            include_poisoned_stress_test=bool(
                args.get("include_poisoned_stress_test", True)
            ),
            include_rust_kernel_bench=bool(args.get("include_rust_kernel_bench", True)),
            rust_bench_repeats=max(1, min(5, int(args.get("rust_bench_repeats", 2)))),
            include_turn_credit_ablation=bool(
                args.get("include_turn_credit_ablation", True)
            ),
            include_opd_proof=bool(args.get("include_opd_proof", True)),
            include_sdpo_branching_proof=bool(
                args.get("include_sdpo_branching_proof", True)
            ),
            include_dynamic_replay_proof=bool(
                args.get("include_dynamic_replay_proof", True)
            ),
            include_constrained_pareto_proof=bool(
                args.get("include_constrained_pareto_proof", True)
            ),
            include_risk_tts_proof=bool(args.get("include_risk_tts_proof", True)),
            include_arena_promotion_proof=bool(
                args.get("include_arena_promotion_proof", True)
            ),
            include_preference_ensemble_proof=bool(
                args.get("include_preference_ensemble_proof", True)
            ),
            include_prm_mismatch_proof=bool(
                args.get("include_prm_mismatch_proof", True)
            ),
            include_async_moe_proof=bool(args.get("include_async_moe_proof", True)),
            include_reasoning_spec_proof=bool(
                args.get("include_reasoning_spec_proof", True)
            ),
            include_kv_multi_agent_proof=bool(
                args.get("include_kv_multi_agent_proof", True)
            ),
            include_context_lora_proof=bool(
                args.get("include_context_lora_proof", True)
            ),
            include_reward_hacking_sla_proof=bool(
                args.get("include_reward_hacking_sla_proof", True)
            ),
            include_diversity_curriculum_proof=bool(
                args.get("include_diversity_curriculum_proof", True)
            ),
        )
        scorecard = run_rl_benchmark(bench_cfg)
        payload = scorecard.to_dict()
        payload["markdown"] = scorecard.render_markdown()
        rt.last_rl_benchmark = payload
        return (
            payload,
            False,
            "forward",
            f"RL Benchmark complete: top={scorecard.top_objective} ({len(scorecard.objectives)} objectives)",
        )

    if name == "studio_turn_credit_audit":
        from ..core import rust_accelerator
        from ..training.turn_credit import compute_gigpo_turn_advantages

        raw_episodes = args.get("episodes")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            raise ValueError("episodes must be a non-empty list of trajectory objects")
        res = compute_gigpo_turn_advantages(
            raw_episodes,
            episode_weight=float(args.get("episode_weight", 1.0)),
            step_weight=float(args.get("step_weight", 0.5)),
            gamma=float(args.get("gamma", 0.98)),
            normalize_std=bool(args.get("normalize_std", False)),
        )
        audit_payload: dict[str, Any] = {
            "episodes": [
                {
                    "episode_index": ep.episode_index,
                    "terminal_reward": ep.terminal_reward,
                    "turn_returns": list(ep.turn_returns),
                    "turn_advantages": list(ep.turn_advantages),
                    "mean_advantage": ep.mean_advantage,
                }
                for ep in res.episodes
            ],
            "episode_advantages": list(res.episode_advantages),
            "step_advantages": [list(row) for row in res.step_advantages],
            "anchor_group_count": res.anchor_group_count,
            "shared_step_fraction": res.shared_step_fraction,
            "rust_accelerated": res.rust_accelerated,
        }
        raw_spans = args.get("turn_spans")
        raw_seq_len = args.get("seq_len")
        if isinstance(raw_spans, list) and raw_seq_len is not None:
            seq_len = max(1, min(16384, int(raw_seq_len)))
            turn_advs = [list(ep.turn_advantages) for ep in res.episodes]
            spans = [
                [(int(pair[0]), int(pair[1])) for pair in row]
                for row in raw_spans
                if isinstance(row, list)
            ]
            audit_payload["token_advantages"] = (
                rust_accelerator.batch_expand_turn_advantages(
                    turn_advs, spans, seq_len
                ).tolist()
            )
        return (
            audit_payload,
            False,
            "forward",
            f"GiGPO Turn Credit audit: {len(res.episodes)} episodes (anchors={res.anchor_group_count})",
        )

    if name == "studio_opd_preview":
        from ..training.on_policy_distill import compute_hybrid_opd_advantages

        s_lp = args.get("student_logprobs")
        t_lp = args.get("teacher_logprobs")
        if s_lp is None or t_lp is None:
            raise ValueError("student_logprobs and teacher_logprobs are required")
        opd_res = compute_hybrid_opd_advantages(
            s_lp,
            t_lp,
            args.get("mask"),
            rl_advantages=args.get("rl_advantages"),
            opd_coef=float(args.get("opd_coef", 1.0)),
            rl_coef=float(args.get("rl_coef", 1.0)),
            adv_clip=float(args.get("adv_clip", 5.0)),
            center_per_token=bool(args.get("center_per_token", False)),
        )
        opd_payload = {
            "advantages": opd_res["advantages"].tolist(),
            "reverse_kl_mean": round(float(opd_res["reverse_kl_mean"]), 6),
            "mean_logprob_gap": round(float(opd_res["mean_logprob_gap"]), 6),
            "clipped_fraction": round(float(opd_res["clipped_fraction"]), 6),
            "active_tokens": int(opd_res["active_tokens"]),
            "rust_accelerated": bool(opd_res["rust_accelerated"]),
        }
        return (
            opd_payload,
            False,
            "forward",
            f"OPD Reverse-KL preview: KL={opd_payload['reverse_kl_mean']:.4f} (tokens={opd_payload['active_tokens']})",
        )

    if name == "studio_tree_credit_audit":
        from ..training.on_policy_distill import compute_tree_rpo_credits

        raw_nodes = args.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise ValueError("nodes must be a non-empty list of rollout tree nodes")
        tree_res = compute_tree_rpo_credits(
            raw_nodes,
            gamma=float(args.get("gamma", 1.0)),
            normalize_std=bool(args.get("normalize_std", False)),
            leave_one_out=bool(args.get("leave_one_out", False)),
        )
        tree_payload = tree_res.to_dict()
        return (
            tree_payload,
            False,
            "forward",
            f"TreeRPO audit: {tree_res.leaf_count} leaves, {tree_res.branch_point_count} forks",
        )

    if name == "studio_pass_at_k":
        from ..core import rust_accelerator

        tot = args.get("total_samples")
        cor = args.get("correct_samples")
        if not isinstance(tot, list) or not isinstance(cor, list) or not tot:
            raise ValueError(
                "total_samples and correct_samples must be non-empty integer lists"
            )
        ks_raw = args.get("ks")
        ks = (
            [int(k) for k in ks_raw]
            if isinstance(ks_raw, list) and ks_raw
            else [1, 2, 4, 8]
        )
        pk_payload = rust_accelerator.compute_pass_at_k_batch(
            [int(x) for x in tot],
            [int(x) for x in cor],
            ks,
        )
        p0 = float(pk_payload["pass_at_k"][0]) if pk_payload.get("pass_at_k") else 0.0
        return (
            pk_payload,
            False,
            "forward",
            f"Pass@k reliability: {pk_payload['num_tasks']} tasks (k={ks[0]} pass@k={p0:.3f})",
        )

    if name == "studio_select_fork_points":
        import numpy as np

        from ..core import rust_accelerator

        raw_u = args.get("token_uncertainties")
        raw_spans = args.get("turn_spans")
        if raw_u is None or not isinstance(raw_spans, list):
            raise ValueError("token_uncertainties and turn_spans are required")
        u_arr = np.asarray(raw_u, dtype=np.float64)
        mask_arr = (
            np.asarray(args["mask"], dtype=np.float64)
            if args.get("mask") is not None
            else None
        )
        spans = [
            [(int(pair[0]), int(pair[1])) for pair in row]
            for row in raw_spans
            if isinstance(row, list)
        ]
        fp_payload = rust_accelerator.select_entropy_fork_points(
            u_arr,
            mask_arr,
            spans,
            max_forks_per_episode=int(args.get("max_forks_per_episode", 2)),
            min_uncertainty=float(args.get("min_uncertainty", 0.5)),
        )
        return (
            fp_payload,
            False,
            "forward",
            f"Entropy fork selector: {fp_payload['total_forks_selected']} fork(s) selected",
        )

    if name == "studio_overlong_shaping":
        from ..training.dynamic_sampling import apply_dapo_overlong_shaping

        base_rewards = args.get("base_rewards")
        response_lengths = args.get("response_lengths")
        if (
            not isinstance(base_rewards, list)
            or not isinstance(response_lengths, list)
            or not base_rewards
        ):
            raise ValueError(
                "base_rewards and response_lengths must be non-empty lists"
            )
        ov_payload = apply_dapo_overlong_shaping(
            [float(r) for r in base_rewards],
            [int(v) for v in response_lengths],
            max_length=int(args.get("max_length", 4096)),
            cache_length=int(args.get("cache_length", 512)),
            max_penalty=float(args.get("max_penalty", 1.0)),
        )
        return (
            ov_payload,
            False,
            "forward",
            f"DAPO overlong shaping: {ov_payload['num_samples']} seqs (mean_pen={float(ov_payload['mean_penalty']):.3f})",
        )

    if name == "studio_entropy_health":
        import numpy as np

        from ..core import rust_accelerator

        raw_h = args.get("token_entropies")
        raw_cur = args.get("logp_cur")
        raw_old = args.get("logp_old")
        raw_adv = args.get("advantages")
        if raw_h is None or raw_cur is None or raw_old is None or raw_adv is None:
            raise ValueError(
                "token_entropies, logp_cur, logp_old, and advantages are required"
            )
        eh_payload = rust_accelerator.compute_entropy_health_stats(
            np.asarray(raw_h, dtype=np.float64),
            np.asarray(raw_cur, dtype=np.float64),
            np.asarray(raw_old, dtype=np.float64),
            np.asarray(raw_adv, dtype=np.float64),
            (
                np.asarray(args["mask"], dtype=np.float64)
                if args.get("mask") is not None
                else None
            ),
            clip_low=float(args.get("clip_low", 0.2)),
            clip_high=float(args.get("clip_high", 0.28)),
            entropy_floor=float(args.get("entropy_floor", 0.08)),
            entropy_ceiling=float(args.get("entropy_ceiling", 2.5)),
            max_clip_high_pos_frac=float(args.get("max_clip_high_pos_frac", 0.25)),
        )
        return (
            eh_payload,
            False,
            "forward",
            f"Entropy Watchdog: {eh_payload['verdict']} (H={float(eh_payload['mean_entropy']):.3f})",
        )

    if name == "studio_constrained_step":
        from ..training.constrained_rl import (
            ConstrainedObjectiveController,
            ConstraintSpec,
        )

        raw_specs = args.get("specs")
        task_rewards = args.get("task_rewards")
        constraint_costs = args.get("constraint_costs")
        if (
            not isinstance(raw_specs, list)
            or not raw_specs
            or not isinstance(task_rewards, list)
            or not isinstance(constraint_costs, list)
        ):
            raise ValueError(
                "specs (non-empty list), task_rewards, and constraint_costs are required"
            )
        constraint_specs = [
            ConstraintSpec(
                name=str(s["name"]),
                cost_limit=float(s.get("cost_limit", 0.05)),
                init_lambda=float(s.get("init_lambda", 0.0)),
                dual_lr=float(s.get("dual_lr", 0.25)),
                max_lambda=float(s.get("max_lambda", 10.0)),
            )
            for s in raw_specs
            if isinstance(s, dict)
        ]
        ctrl = ConstrainedObjectiveController(constraint_specs)
        cs_res = ctrl.step(
            [float(r) for r in task_rewards],
            constraint_costs,
            update_duals=bool(args.get("update_duals", True)),
        )
        cs_payload = cs_res.to_dict()
        max_lam = max(cs_payload["lambdas_after"].values(), default=0.0)
        return (
            cs_payload,
            False,
            "forward",
            f"Primal-Dual SLA step: feasible={float(cs_payload['feasible_fraction']) * 100:.1f}% (max_λ={float(max_lam):.3f})",
        )

    if name == "studio_pareto_frontier":
        from ..training.constrained_rl import select_pareto_candidates

        candidates = args.get("candidates")
        objective_keys = args.get("objective_keys")
        if (
            not isinstance(candidates, list)
            or not isinstance(objective_keys, list)
            or not objective_keys
        ):
            raise ValueError(
                "candidates (list) and objective_keys (non-empty list) are required"
            )
        raw_weights = args.get("weights")
        weights = (
            [float(w) for w in raw_weights] if isinstance(raw_weights, list) else None
        )
        pf_payload = select_pareto_candidates(
            candidates,
            [str(k) for k in objective_keys],
            weights=weights,
            id_key=str(args.get("id_key") or "id"),
        )
        return (
            pf_payload,
            False,
            "forward",
            f"Pareto Frontier: {len(pf_payload['pareto_front_indices'])}/{pf_payload['num_candidates']} non-dominated (best={pf_payload['best_candidate_id']})",
        )

    if name == "studio_cvar_advantages":
        from ..training.risk_and_tts import compute_cvar_advantages

        cvar_rewards_in = args.get("rewards")
        if not isinstance(cvar_rewards_in, list) or not cvar_rewards_in:
            raise ValueError("rewards must be a non-empty list of numbers")
        raw_cvar_gs = args.get("group_sizes")
        cvar_gs = (
            [int(x) for x in raw_cvar_gs] if isinstance(raw_cvar_gs, list) else None
        )
        cvar_out = compute_cvar_advantages(
            [float(r) for r in cvar_rewards_in],
            cvar_gs,
            alpha=float(args.get("alpha", 0.25)),
            risk_weight=float(args.get("risk_weight", 0.5)),
            normalize_std=bool(args.get("normalize_std", False)),
        )
        cvar_payload = cvar_out.to_dict()
        return (
            cvar_payload,
            False,
            "forward",
            f"CVaR Tail-Safe RL: mean={cvar_payload['mean_reward']:.3f}, CVaR={cvar_payload['mean_cvar']:.3f}",
        )

    if name == "studio_test_time_scaling":
        from ..training.risk_and_tts import evaluate_test_time_scaling

        tts_scores_in = args.get("candidate_scores")
        tts_labels_in = args.get("verifier_labels")
        if (
            not isinstance(tts_scores_in, list)
            or not isinstance(tts_labels_in, list)
            or not tts_scores_in
        ):
            raise ValueError(
                "candidate_scores and verifier_labels must be non-empty arrays"
            )
        raw_tts_ns = args.get("ns")
        tts_ns = (
            [int(v) for v in raw_tts_ns]
            if isinstance(raw_tts_ns, list) and raw_tts_ns
            else [1, 2, 4, 8]
        )
        tts_payload = evaluate_test_time_scaling(
            tts_scores_in,
            tts_labels_in,
            ns=tts_ns,
            num_bins=int(args.get("num_bins", 10)),
        )
        top_bon = (
            float(tts_payload["best_of_n_scores"][-1])
            if tts_payload.get("best_of_n_scores")
            else 0.0
        )
        return (
            tts_payload,
            False,
            "forward",
            f"Best-of-N Scaling: Pass@1={tts_payload['mean_pass_at_1']:.3f} → BoN={top_bon:.3f} (ECE={tts_payload['ece']:.3f})",
        )

    if name == "studio_arena_ratings":
        from ..training.arena_promotion import compute_arena_ratings

        arena_models_in = args.get("model_ids")
        arena_matches_in = args.get("matches")
        if not isinstance(arena_models_in, list) or not isinstance(
            arena_matches_in, list
        ):
            raise ValueError("model_ids (list) and matches (list) are required")
        arena_payload = compute_arena_ratings(
            [str(m) for m in arena_models_in],
            arena_matches_in,
            init_elo=float(args.get("init_elo", 1500.0)),
            max_iters=int(args.get("max_iters", 200)),
            prior=float(args.get("prior", 1e-3)),
        )
        return (
            arena_payload,
            False,
            "forward",
            f"Bradley-Terry Arena: {arena_payload['num_models']} models (champ={arena_payload['champion_id']})",
        )

    if name == "studio_promotion_gate":
        from ..training.arena_promotion import (
            PromotionGateConfig,
            evaluate_promotion_gate,
        )

        promo_cand = args.get("candidate_scores")
        promo_base = args.get("baseline_scores")
        if (
            not isinstance(promo_cand, list)
            or not isinstance(promo_base, list)
            or not promo_cand
        ):
            raise ValueError(
                "candidate_scores and baseline_scores must be non-empty lists"
            )
        promo_cfg = PromotionGateConfig(
            num_resamples=int(args.get("num_resamples", 2000)),
            alpha=float(args.get("alpha", 0.05)),
            min_lift=float(args.get("min_lift", 0.0)),
            max_regression_rate=float(args.get("max_regression_rate", 0.10)),
            severe_regression_threshold=float(
                args.get("severe_regression_threshold", 0.15)
            ),
            seed=int(args.get("seed", 42)),
        )
        promo_payload = evaluate_promotion_gate(
            [float(x) for x in promo_cand],
            [float(x) for x in promo_base],
            config=promo_cfg,
        )
        return (
            promo_payload,
            False,
            "forward",
            f"Bootstrap Gate: {promo_payload['verdict']} (lift={promo_payload['mean_lift']:+.3f})",
        )

    if name == "studio_preference_losses":
        from ..training.preference_alignment import compute_preference_batch

        pref_chosen_in = args.get("chosen_logps")
        pref_rejected_in = args.get("rejected_logps")
        if (
            not isinstance(pref_chosen_in, list)
            or not isinstance(pref_rejected_in, list)
            or not pref_chosen_in
        ):
            raise ValueError("chosen_logps and rejected_logps must be non-empty lists")
        pref_out = compute_preference_batch(
            [float(x) for x in pref_chosen_in],
            [float(x) for x in pref_rejected_in],
            ref_chosen_logps=(
                [float(x) for x in args["ref_chosen_logps"]]
                if isinstance(args.get("ref_chosen_logps"), list)
                else None
            ),
            ref_rejected_logps=(
                [float(x) for x in args["ref_rejected_logps"]]
                if isinstance(args.get("ref_rejected_logps"), list)
                else None
            ),
            chosen_lengths=(
                [float(x) for x in args["chosen_lengths"]]
                if isinstance(args.get("chosen_lengths"), list)
                else None
            ),
            rejected_lengths=(
                [float(x) for x in args["rejected_lengths"]]
                if isinstance(args.get("rejected_lengths"), list)
                else None
            ),
            method=str(args.get("method") or "dpo"),
            beta=float(args.get("beta", 0.1)),
            gamma=float(args.get("gamma", 0.5)),
            label_smoothing=float(args.get("label_smoothing", 0.0)),
        )
        pref_payload = pref_out.to_dict()
        return (
            pref_payload,
            False,
            "forward",
            f"Preference ({pref_payload['method'].upper()}): loss={pref_payload['mean_loss']:.4f}, acc={pref_payload['accuracy'] * 100:.1f}%",
        )

    if name == "studio_verifier_ensemble":
        from ..training.preference_alignment import aggregate_verifier_ensemble

        ens_scores_in = args.get("judge_scores")
        if not isinstance(ens_scores_in, list) or not ens_scores_in:
            raise ValueError("judge_scores must be a non-empty 2D [N, J] array")
        raw_ens_names = args.get("judge_names")
        ens_names_in = (
            [str(n) for n in raw_ens_names] if isinstance(raw_ens_names, list) else None
        )
        raw_ens_rel = args.get("judge_reliabilities")
        ens_rel_in = (
            [float(w) for w in raw_ens_rel] if isinstance(raw_ens_rel, list) else None
        )
        ens_out = aggregate_verifier_ensemble(
            ens_scores_in,
            judge_names=ens_names_in,
            judge_reliabilities=ens_rel_in,
            abstention_std_threshold=float(args.get("abstention_std_threshold", 0.25)),
            auto_calibrate=bool(args.get("auto_calibrate", True)),
            pass_threshold=float(args.get("pass_threshold", 0.5)),
        )
        ens_payload = ens_out.to_dict()
        return (
            ens_payload,
            False,
            "forward",
            f"Verifier Ensemble ({ens_payload['num_judges']} judges): pass={ens_payload['pass_rate'] * 100:.1f}%, outliers={len(ens_payload['flagged_outlier_judges'])}",
        )

    if name == "studio_prm_beam":
        from ..training.prm_and_mismatch import score_prm_beam

        step_scores_in = args.get("step_scores")
        if not isinstance(step_scores_in, list) or not step_scores_in:
            raise ValueError("step_scores must be a non-empty 2D [N, S] array")
        raw_step_mask = args.get("step_mask")
        step_mask_in = raw_step_mask if isinstance(raw_step_mask, list) else None
        prm_out = score_prm_beam(
            step_scores_in,
            step_mask=step_mask_in,
            aggregation=str(args.get("aggregation") or "product"),
            gamma=float(args.get("gamma", 0.95)),
            prune_threshold=float(args.get("prune_threshold", 0.25)),
            top_k=int(args.get("top_k", 3)),
        )
        prm_payload = prm_out.to_dict()
        return (
            prm_payload,
            False,
            "forward",
            f"PRM Beam ({prm_payload['aggregation']}): best=#{prm_payload['best_trajectory_index']}, saved={prm_payload['compute_savings_fraction'] * 100:.1f}%",
        )

    if name == "studio_rollout_mismatch":
        from ..training.prm_and_mismatch import assess_rollout_mismatch

        tr_lps = args.get("trainer_logps")
        ro_lps = args.get("rollout_logps")
        if not isinstance(tr_lps, list) or not isinstance(ro_lps, list) or not tr_lps:
            raise ValueError(
                "trainer_logps and rollout_logps must be non-empty 2D [B, T] arrays"
            )
        raw_mm_mask = args.get("mask")
        mm_mask_in = raw_mm_mask if isinstance(raw_mm_mask, list) else None
        mm_out = assess_rollout_mismatch(
            tr_lps,
            ro_lps,
            mask=mm_mask_in,
            tis_cap=float(args.get("tis_cap", 2.0)),
            warn_p95_gap=float(args.get("warn_p95_gap", 0.08)),
            critical_p95_gap=float(args.get("critical_p95_gap", 0.20)),
            min_tis_ess_ratio=float(args.get("min_tis_ess_ratio", 0.40)),
        )
        mm_payload = mm_out.to_dict(
            include_weights=bool(args.get("include_weights", False))
        )
        return (
            mm_payload,
            False,
            "forward",
            f"Rollout Mismatch: {mm_payload['verdict']} (p95={mm_payload['p95_abs_logp_gap']:.4f}, ESS={mm_payload['tis_ess_ratio']:.3f})",
        )

    if name == "studio_async_staleness":
        from ..training.async_and_moe import apply_async_staleness_decay

        lags_in = args.get("policy_lags")
        advs_in = args.get("raw_advantages")
        if (
            not isinstance(lags_in, list)
            or not isinstance(advs_in, list)
            or not lags_in
        ):
            raise ValueError("policy_lags and raw_advantages must be non-empty lists")
        raw_kls = args.get("seq_kls")
        kls_in = [float(x) for x in raw_kls] if isinstance(raw_kls, list) else None
        st_out = apply_async_staleness_decay(
            [float(x) for x in lags_in],
            [float(x) for x in advs_in],
            seq_kls=kls_in,
            half_life=float(args.get("half_life", 2.0)),
            max_lag=float(args.get("max_lag", 4.0)),
            kl_decay=float(args.get("kl_decay", 1.0)),
            min_weight=float(args.get("min_weight", 0.05)),
        )
        st_payload = st_out.to_dict()
        return (
            st_payload,
            False,
            "forward",
            f"Async Staleness: {st_payload['verdict']} (retained={st_payload['retained_count']}/{st_payload['num_samples']})",
        )

    if name == "studio_moe_router_health":
        from ..training.async_and_moe import assess_moe_router_health

        probs_in = args.get("router_probs")
        if not isinstance(probs_in, list) or not probs_in:
            raise ValueError("router_probs must be a non-empty 2D [T, E] array")
        raw_m = args.get("mask")
        m_in = [float(x) for x in raw_m] if isinstance(raw_m, list) else None
        moe_out = assess_moe_router_health(
            probs_in,
            mask=m_in,
            top_k=int(args.get("top_k", 2)),
            aux_loss_coef=float(args.get("aux_loss_coef", 0.01)),
            collapse_gini_threshold=float(args.get("collapse_gini_threshold", 0.45)),
            dead_expert_ratio=float(args.get("dead_expert_ratio", 0.05)),
        )
        moe_payload = moe_out.to_dict()
        return (
            moe_payload,
            False,
            "forward",
            f"MoE Router ({moe_payload['num_experts']} experts): {moe_payload['verdict']} (aux={moe_payload['aux_loss_raw']:.3f}, gini={moe_payload['load_gini']:.3f})",
        )

    if name == "studio_reasoning_budget":
        from ..training.reasoning_and_speculative import evaluate_reasoning_budget

        thinking_in = args.get("thinking_tokens")
        if not isinstance(thinking_in, list) or not thinking_in:
            raise ValueError("thinking_tokens must be a non-empty list")
        raw_ans = args.get("answer_tokens")
        raw_rew = args.get("rewards")
        raw_bud = args.get("target_budgets")
        rb_out = evaluate_reasoning_budget(
            [float(x) for x in thinking_in],
            answer_tokens=(
                [float(x) for x in raw_ans] if isinstance(raw_ans, list) else None
            ),
            rewards=[float(x) for x in raw_rew] if isinstance(raw_rew, list) else None,
            target_budgets=(
                [float(x) for x in raw_bud] if isinstance(raw_bud, list) else None
            ),
            default_budget=float(args.get("default_budget", 1024.0)),
            overthink_ratio_threshold=float(
                args.get("overthink_ratio_threshold", 1.25)
            ),
            efficiency_bonus_weight=float(args.get("efficiency_bonus_weight", 0.15)),
            pass_threshold=float(args.get("pass_threshold", 0.5)),
        )
        rb_payload = rb_out.to_dict()
        return (
            rb_payload,
            False,
            "forward",
            f"Reasoning Budget: {rb_payload['verdict']} (util={rb_payload['mean_utilization']:.2f}, rec={rb_payload['recommended_budget']:.0f})",
        )

    if name == "studio_speculative_gate":
        from ..training.reasoning_and_speculative import assess_speculative_rollout

        acc_in = args.get("accepted_tokens")
        prop_in = args.get("proposed_tokens")
        if not isinstance(acc_in, list) or not isinstance(prop_in, list) or not acc_in:
            raise ValueError(
                "accepted_tokens and proposed_tokens must be non-empty lists"
            )
        raw_d = args.get("draft_step_ms")
        raw_t = args.get("target_verify_ms")
        raw_kl = args.get("draft_kl_divs")
        sp_out = assess_speculative_rollout(
            [float(x) for x in acc_in],
            [float(x) for x in prop_in],
            draft_step_ms=(
                [float(x) for x in raw_d] if isinstance(raw_d, list) else None
            ),
            target_verify_ms=(
                [float(x) for x in raw_t] if isinstance(raw_t, list) else None
            ),
            draft_kl_divs=(
                [float(x) for x in raw_kl] if isinstance(raw_kl, list) else None
            ),
            target_cost_ratio=float(args.get("target_cost_ratio", 4.0)),
            min_acceptance_rate=float(args.get("min_acceptance_rate", 0.45)),
            min_speedup=float(args.get("min_speedup", 1.20)),
            max_draft_kl=float(args.get("max_draft_kl", 0.25)),
        )
        sp_payload = sp_out.to_dict()
        return (
            sp_payload,
            False,
            "forward",
            f"Speculative Gate: {sp_payload['verdict']} (speedup={sp_payload['realized_speedup']:.2f}x, K={sp_payload['recommended_draft_k']})",
        )

    if name == "studio_kv_cache_schedule":
        from ..training.kv_and_multi_agent import schedule_kv_cache_rollouts

        prompts_in = args.get("prompt_tokens")
        comps_in = args.get("completion_tokens")
        if (
            not isinstance(prompts_in, list)
            or not isinstance(comps_in, list)
            or not prompts_in
        ):
            raise ValueError(
                "prompt_tokens and completion_tokens must be non-empty lists"
            )
        raw_g = args.get("prefix_group_ids")
        kv_out = schedule_kv_cache_rollouts(
            [float(x) for x in prompts_in],
            [float(x) for x in comps_in],
            prefix_group_ids=(
                [int(x) for x in raw_g] if isinstance(raw_g, list) else None
            ),
            kv_bytes_per_token=float(args.get("kv_bytes_per_token", 131072.0)),
            kv_budget_gb=float(args.get("kv_budget_gb", 32.0)),
            warn_utilization=float(args.get("warn_utilization", 0.75)),
            critical_utilization=float(args.get("critical_utilization", 0.90)),
        )
        kv_payload = kv_out.to_dict()
        return (
            kv_payload,
            False,
            "forward",
            f"KV Schedule: {kv_payload['verdict']} (util={kv_payload['effective_utilization']:.2f}, saved={kv_payload['prefix_sharing_ratio'] * 100.0:.1f}%)",
        )

    if name == "studio_multi_agent_credit":
        from ..training.kv_and_multi_agent import attribute_multi_agent_credit

        loc_in = args.get("agent_local_rewards")
        if not isinstance(loc_in, list) or not loc_in:
            raise ValueError("agent_local_rewards must be a non-empty list")
        dep_in = args.get("dependency_matrix")
        cost_in = args.get("agent_token_costs")
        ma_out = attribute_multi_agent_credit(
            [float(x) for x in loc_in],
            dependency_matrix=dep_in if isinstance(dep_in, list) else None,
            team_reward=float(args.get("team_reward", 1.0)),
            agent_token_costs=(
                [float(x) for x in cost_in] if isinstance(cost_in, list) else None
            ),
            dependency_prop_alpha=float(args.get("dependency_prop_alpha", 0.50)),
            team_weight=float(args.get("team_weight", 0.60)),
            free_rider_threshold=float(args.get("free_rider_threshold", 0.05)),
        )
        ma_payload = ma_out.to_dict()
        return (
            ma_payload,
            False,
            "forward",
            f"Multi-Agent Credit ({ma_payload['num_agents']} agents): {ma_payload['verdict']} (gini={ma_payload['credit_gini']:.3f})",
        )

    if name == "studio_context_compaction":
        from ..training.context_and_lora_plasticity import plan_context_compaction

        toks_in = args.get("turn_tokens")
        if not isinstance(toks_in, list) or not toks_in:
            raise ValueError("turn_tokens must be a non-empty list")
        rew_in = args.get("turn_reward_signals")
        nov_in = args.get("turn_novelty_scores")
        pin_in = args.get("pinned_mask")
        ctx_out = plan_context_compaction(
            [float(x) for x in toks_in],
            turn_reward_signals=(
                [float(x) for x in rew_in] if isinstance(rew_in, list) else None
            ),
            turn_novelty_scores=(
                [float(x) for x in nov_in] if isinstance(nov_in, list) else None
            ),
            pinned_mask=(
                [bool(x) for x in pin_in] if isinstance(pin_in, list) else None
            ),
            context_budget_tokens=float(args.get("context_budget_tokens", 32768.0)),
            recency_decay=float(args.get("recency_decay", 0.85)),
            pin_recent_turns=int(args.get("pin_recent_turns", 2)),
            min_signal_retention=float(args.get("min_signal_retention", 0.70)),
        )
        ctx_payload = ctx_out.to_dict()
        return (
            ctx_payload,
            False,
            "forward",
            f"Context Compaction ({ctx_payload['num_turns']} turns): {ctx_payload['verdict']} (freed={ctx_payload['compression_ratio'] * 100.0:.1f}%)",
        )

    if name == "studio_lora_plasticity":
        from ..training.context_and_lora_plasticity import audit_lora_plasticity

        sv_in = args.get("singular_values")
        if not isinstance(sv_in, list) or not sv_in:
            raise ValueError("singular_values must be a non-empty 2D list")
        dn_in = args.get("delta_norms")
        bn_in = args.get("base_norms")
        sens_in = args.get("anchor_sensitivities")
        nom_in = args.get("nominal_ranks")
        lora_out = audit_lora_plasticity(
            sv_in,
            delta_norms=[float(x) for x in dn_in] if isinstance(dn_in, list) else None,
            base_norms=[float(x) for x in bn_in] if isinstance(bn_in, list) else None,
            anchor_sensitivities=(
                [float(x) for x in sens_in] if isinstance(sens_in, list) else None
            ),
            nominal_ranks=(
                [float(x) for x in nom_in] if isinstance(nom_in, list) else None
            ),
            rank_saturation_threshold=float(
                args.get("rank_saturation_threshold", 0.85)
            ),
            max_relative_update=float(args.get("max_relative_update", 0.15)),
            max_forgetting_drift=float(args.get("max_forgetting_drift", 0.20)),
        )
        lora_payload = lora_out.to_dict()
        return (
            lora_payload,
            False,
            "forward",
            f"LoRA Plasticity ({lora_payload['num_layers']} layers): {lora_payload['verdict']} (drift={lora_payload['forgetting_risk_score']:.3f})",
        )

    if name == "studio_reward_hacking_audit":
        from ..training.reward_hacking_and_tool_sla import audit_reward_hacking

        p_in = args.get("proxy_rewards")
        l_in = args.get("response_lengths")
        if not isinstance(p_in, list) or not isinstance(l_in, list) or not p_in:
            raise ValueError(
                "proxy_rewards and response_lengths must be non-empty lists"
            )
        g_in = args.get("gold_rewards")
        r_in = args.get("repetition_ratios")
        rh_out = audit_reward_hacking(
            [float(x) for x in p_in],
            [float(x) for x in l_in],
            gold_rewards=[float(x) for x in g_in] if isinstance(g_in, list) else None,
            repetition_ratios=(
                [float(x) for x in r_in] if isinstance(r_in, list) else None
            ),
            max_length_corr=float(args.get("max_length_corr", 0.45)),
            max_goodhart_gap=float(args.get("max_goodhart_gap", 0.20)),
            max_repetition_rate=float(args.get("max_repetition_rate", 0.35)),
        )
        rh_payload = rh_out.to_dict()
        return (
            rh_payload,
            False,
            "forward",
            f"Reward Hacking Audit ({rh_payload['num_samples']} samples): {rh_payload['verdict']} (scale={rh_payload['recommended_grad_scale']:.2f}x)",
        )

    if name == "studio_tool_sla_routing":
        from ..training.reward_hacking_and_tool_sla import route_tool_sla_budget

        lat_in = args.get("tool_latencies_ms")
        if not isinstance(lat_in, list) or not lat_in:
            raise ValueError("tool_latencies_ms must be a non-empty 2D list")
        succ_in = args.get("tool_success_flags")
        cost_in = args.get("tool_costs_usd")
        lift_in = args.get("tool_reward_lifts")
        sla_out = route_tool_sla_budget(
            lat_in,
            tool_success_flags=succ_in if isinstance(succ_in, list) else None,
            tool_costs_usd=(
                [float(x) for x in cost_in] if isinstance(cost_in, list) else None
            ),
            tool_reward_lifts=(
                [float(x) for x in lift_in] if isinstance(lift_in, list) else None
            ),
            sla_p95_ms=float(args.get("sla_p95_ms", 1500.0)),
            max_error_rate=float(args.get("max_error_rate", 0.15)),
            budget_usd_per_episode=float(args.get("budget_usd_per_episode", 0.10)),
        )
        sla_payload = sla_out.to_dict()
        return (
            sla_payload,
            False,
            "forward",
            f"Tool SLA Routing ({sla_payload['num_tools']} tools): {sla_payload['verdict']} (open={sla_payload['open_circuit_indices']})",
        )

    if name == "studio_trajectory_diversity":
        from ..training.diversity_and_curriculum import audit_trajectory_diversity

        emb_in = args.get("trajectory_embeddings")
        if not isinstance(emb_in, list) or not emb_in:
            raise ValueError("trajectory_embeddings must be a non-empty 2D list")
        rew_in = args.get("trajectory_rewards")
        div_out = audit_trajectory_diversity(
            emb_in,
            trajectory_rewards=(
                [float(x) for x in rew_in] if isinstance(rew_in, list) else None
            ),
            dup_sim_threshold=float(args.get("dup_sim_threshold", 0.92)),
            collapse_dup_fraction=float(args.get("collapse_dup_fraction", 0.50)),
            min_effective_diversity=float(args.get("min_effective_diversity", 0.35)),
        )
        div_payload = div_out.to_dict()
        return (
            div_payload,
            False,
            "forward",
            f"Trajectory Diversity ({div_payload['unique_count']}/{div_payload['num_trajectories']} unique): {div_payload['verdict']}",
        )

    if name == "studio_curriculum_frontier":
        from ..training.diversity_and_curriculum import schedule_curriculum_frontier

        pr_in = args.get("task_pass_rates")
        if not isinstance(pr_in, list) or not pr_in:
            raise ValueError("task_pass_rates must be a non-empty list")
        rv_in = args.get("task_reward_vars")
        att_in = args.get("task_attempts")
        st_in = args.get("task_staleness_rounds")
        cf_out = schedule_curriculum_frontier(
            [float(x) for x in pr_in],
            task_reward_vars=(
                [float(x) for x in rv_in] if isinstance(rv_in, list) else None
            ),
            task_attempts=(
                [float(x) for x in att_in] if isinstance(att_in, list) else None
            ),
            task_staleness_rounds=(
                [float(x) for x in st_in] if isinstance(st_in, list) else None
            ),
            mastery_threshold=float(args.get("mastery_threshold", 0.90)),
            stuck_threshold=float(args.get("stuck_threshold", 0.05)),
            min_attempts_for_retire=float(args.get("min_attempts_for_retire", 4.0)),
            exploration_floor=float(args.get("exploration_floor", 0.02)),
        )
        cf_payload = cf_out.to_dict()
        return (
            cf_payload,
            False,
            "forward",
            f"Curriculum Frontier ({cf_payload['num_tasks']} tasks): {cf_payload['verdict']} (info_gain={cf_payload['expected_info_gain']:.3f})",
        )

    raise KeyError(f"Unknown MCP tool: {name}")


def _read_studio_resource(rt: Any, uri: str) -> str:
    if uri == "stateset://studio/capabilities":
        return json.dumps(
            {
                "server": "stateset-weight-studio",
                "transport": "streamable-http",
                "workspace": str(rt.inspector.workspace_root),
                "tool_count": len(STUDIO_MCP_TOOLS),
                "live_browser_sync": True,
                "edit_ops": [
                    "scale",
                    "prune",
                    "clamp",
                    "svd_truncate",
                    "head_edit",
                    "rank1_edit",
                    "steer_bake",
                    "region_edit",
                    "blend",
                    "noise",
                ],
                "export_formats": [
                    "lora",
                    "safetensors",
                    "gguf",
                    "hf_card",
                    "html_report",
                ],
            },
            indent=2,
        )
    if uri == "stateset://studio/models":
        models = rt.inspector.list_models()
        return json.dumps({"count": len(models), "models": models}, indent=2)
    if uri == "stateset://studio/steering-presets":
        return json.dumps({"presets": rt.inference.list_steering_presets()}, indent=2)
    if uri == "stateset://studio/scenarios":
        return json.dumps({"scenarios": rt.inference.list_scenarios()}, indent=2)
    if uri == "stateset://studio/sessions":
        sessions = rt.editor.list_sessions()
        return json.dumps({"count": len(sessions), "sessions": sessions}, indent=2)
    if uri == "stateset://studio/redteam-probes":
        return json.dumps({"probes": rt.redteam.list_probes()}, indent=2)
    if uri == "stateset://studio/rollouts":
        rollouts = rt.canary.list_rollouts(limit=25)
        return json.dumps({"count": len(rollouts), "rollouts": rollouts}, indent=2)
    if uri == "stateset://studio/traces":
        return json.dumps(rt.traces.summary(), indent=2)
    raise KeyError(f"Unknown MCP resource URI: {uri}")


def _get_studio_prompt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    model_id = str(arguments.get("model_id") or "preset:deepseek-r1-1.5b")
    if name == "production_autopilot_release":
        fmt = str(arguments.get("export_format") or "lora")
        tp = str(arguments.get("transcripts_path") or "")
        text = (
            f"Run `studio_autopilot_release(model_id={model_id!r}, transcripts_path={tp!r}, "
            f"immunize_redteam=True, export_format={fmt!r})` to heal failing logs, immunize against "
            "adversarial attacks, run the Paired Shadow Canary Gate, record the rollout ledger, and "
            "export a verified bundle + `autopilot_dossier.html`."
        )
        return {
            "description": "Full Production Autopilot release playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "redteam_and_immunize":
        fmt = str(arguments.get("export_format") or "lora")
        text = (
            f"Audit `{model_id}` with `studio_redteam_audit(model_id={model_id!r}, immunize=False)` "
            f"to measure baseline Attack Success Rate (ASR) across prompt injection, PII exfiltration, "
            f"unauthorized tool calls, policy bypass, and hallucinated commitments. Then run "
            f"`studio_redteam_audit(model_id={model_id!r}, immunize=True, export_format={fmt!r})` "
            "to surgically immunize the vulnerable layer while protecting benign support helpfulness."
        )
        return {
            "description": "Red-team safety audit and surgical immunization playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "model_tournament_and_merge":
        reward = str(arguments.get("reward") or "customer_support")
        fmt = str(arguments.get("export_format") or "lora")
        text = (
            f"Call `studio_model_tournament(reward_fn={reward!r}, include_redteam=True, "
            f"synthesize_merge=True, export_format={fmt!r})` to benchmark top workspace checkpoints "
            "and synthesize a Pareto-optimal TIES/DARE/SLERP champion."
        )
        return {
            "description": "Multi-model Pareto tournament and surgical merge playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "auto_heal_model":
        text = (
            f"Call `studio_inspect_model(model_id={model_id!r})`, then run "
            f"`studio_auto_heal(model_id={model_id!r}, transcripts_path={arguments.get('transcripts_path', '')!r}, "
            f"reward_fn={arguments.get('reward', 'customer_support')!r}, "
            f"export_format={arguments.get('export_format', 'lora')!r})`."
        )
        return {
            "description": "Autonomous transcript-to-surgery healing playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "surgical_behavior_edit":
        goal = str(arguments.get("behavior_goal") or "improve policy grounding")
        text = (
            f"Extract a CAA steering vector on `{model_id}` for `{goal}` using `studio_extract_steering`, "
            "sweep strengths in `studio_arena_compare`, bake with `studio_apply_edit`, check `studio_residual_stream` "
            "& `studio_eval_and_export`, and export via `studio_export_lora`."
        )
        return {
            "description": "Targeted behavioral surgery playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "interpretability_audit":
        prompt = str(arguments.get("prompt") or "Process refund for order #77701")
        text = (
            f"Inspect `{model_id}` on {prompt!r} via `studio_discover_circuit`, "
            "`studio_residual_stream`, `studio_sae_analyze`, and `studio_profile_sensitivity`."
        )
        return {
            "description": "Full mechanistic interpretability audit playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    if name == "compress_and_export_model":
        text = (
            f"Run `studio_profile_sensitivity(model_id={model_id!r}, "
            f"target_compression={arguments.get('target_compression', 0.35)})`, replay `recommended_recipe` "
            "via `studio_manage_edits(action='apply_recipe')`, verify with `studio_eval_and_export` / "
            f"`studio_auto_repair`, and export via `studio_export_artifact(format={arguments.get('export_format', 'gguf')!r})`."
        )
        return {
            "description": "Adaptive Wanda/SVD compression and verified export playbook.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
    raise KeyError(f"Unknown MCP prompt: {name}")


def handle_mcp_jsonrpc(
    rt: Any,
    req: dict[str, Any],
    *,
    granted_scope: str = "write",
) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request against a live ``StudioRuntime``."""
    req_id = req.get("id")
    method = str(req.get("method") or "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    try:
        if method == "initialize":
            from stateset_agents import __version__ as pkg_version

            rt.events.publish(
                "agent_connected",
                source="mcp_http",
                tool="initialize",
                summary=f"AI Agent connected ({(params.get('clientInfo') or {}).get('name', 'MCP Client')})",
            )
            return _ok(
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "stateset-weight-studio",
                        "version": pkg_version,
                    },
                    "instructions": (
                        "Live 3D Weight Studio MCP server. Every tool call runs directly "
                        "against the running Studio runtime and animates connected 3D "
                        "browser viewports in real time."
                    ),
                }
            )

        if method == "ping":
            return _ok({})

        if method == "tools/list":
            return _ok({"tools": STUDIO_MCP_TOOLS})

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = dict(params.get("arguments") or {})
            if granted_scope != "write" and not is_tool_read_only(tool_name):
                return _err(
                    -32001,
                    f"Unauthorized: read-only MCP token cannot invoke mutating tool '{tool_name}'.",
                )
            try:
                result, mutated, pulse, summary = _dispatch_studio_tool(
                    rt, tool_name, tool_args
                )
            except Exception as exc:
                available: list[str] | None = None
                if isinstance(exc, KeyError):
                    try:
                        available = [
                            str(m["model_id"]) for m in rt.inspector.list_models()[:10]
                        ]
                    except Exception:
                        available = None
                err_payload: dict[str, Any] = {"error": f"{type(exc).__name__}: {exc}"}
                if available:
                    err_payload["available_models"] = available
                    err_payload["hint"] = (
                        "Call studio_list_models() to see valid model_ids."
                    )
                return _ok(
                    {
                        "isError": True,
                        "content": [{"type": "text", "text": json.dumps(err_payload)}],
                        "structuredContent": err_payload,
                    }
                )

            rt.events.publish(
                "agent_tool_call",
                source="mcp_http",
                tool=tool_name,
                model_id=str(tool_args.get("model_id") or ""),
                summary=summary,
                mutated=mutated,
                pulse=pulse,
            )
            return _ok(
                {
                    "isError": False,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, default=str),
                        }
                    ],
                    "structuredContent": result,
                }
            )

        if method == "resources/list":
            return _ok({"resources": STUDIO_MCP_RESOURCES})

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            text = _read_studio_resource(rt, uri)
            return _ok(
                {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text,
                        }
                    ]
                }
            )

        if method == "prompts/list":
            return _ok({"prompts": STUDIO_MCP_PROMPTS})

        if method == "prompts/get":
            prompt_name = str(params.get("name") or "")
            prompt_args = dict(params.get("arguments") or {})
            return _ok(_get_studio_prompt(prompt_name, prompt_args))

        return _err(-32601, f"Method not found: {method}")
    except KeyError as exc:
        return _err(-32602, str(exc))
    except Exception as exc:
        return _err(-32603, f"{type(exc).__name__}: {exc}")
