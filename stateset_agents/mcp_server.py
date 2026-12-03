"""StateSet Agents MCP server.

Exposes the framework's grade -> curate -> retrain "improve" loop AND the full
3D Weight Studio (model inspection, Wanda/SVD sensitivity profiling, live
inference & Logit Lens, causal circuits, residual-stream tracing, SAE sparse
features, CAA behavioral steering, non-destructive surgical editing with
undo/redo/recipes, Multi-Edit A/B Arena, Surgical Auto-Repair, 95% CI Batch
Eval Gate, PEFT LoRA / `.safetensors` / GGUF v3 / HF Model Card / interactive
3D HTML PR report export, workbench sessions, and the Autonomous
Transcript-to-Surgery Self-Healing Loop) as MCP tools, live resources, and
guided workflow prompts so any MCP client (Claude Code, Claude Desktop, Cursor,
Antigravity, LangGraph, or custom AI agents) can drive it end-to-end.

Every tool is a thin wrapper over the same, already-tested module functions
the CLI and Studio API use. No grading, curation, or surgery logic is
reimplemented here.

Scope note: no MCP tool launches real remote GPU training; ``dry_run_finetune``
only resolves packaged preset configuration.

Usage::

    pip install 'stateset-agents[mcp]'
    stateset-agents mcp --transport stdio --workspace .

Or run directly::

    python -m stateset_agents.mcp_server
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

MCP_INSTALL_HINT = "pip install stateset-agents[mcp]"

_DEFAULT_WORKSPACE: str = ""
_STUDIO_RUNTIMES: dict[str, Any] = {}


def set_default_workspace(workspace: str | Path | None) -> str:
    """Pin the default workspace path used by ``studio_*`` tools and resources."""
    global _DEFAULT_WORKSPACE
    if workspace is None or not str(workspace).strip():
        _DEFAULT_WORKSPACE = ""
        return get_default_workspace()
    resolved = str(Path(workspace).expanduser().resolve())
    _DEFAULT_WORKSPACE = resolved
    return resolved


def get_default_workspace() -> str:
    """Return the active default workspace directory for Weight Studio MCP calls."""
    if _DEFAULT_WORKSPACE:
        return _DEFAULT_WORKSPACE
    env_ws = os.environ.get("STATESET_STUDIO_WORKSPACE", "").strip()
    if env_ws:
        return str(Path(env_ws).expanduser().resolve())
    return str(Path(".").resolve())


def _require_mcp() -> Any:
    """Lazily import the ``mcp`` package, raising a clear error if missing."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised via subprocess test
        raise ImportError(
            "The 'mcp' package is required for the StateSet Agents MCP server. "
            f"Install it with: {MCP_INSTALL_HINT}"
        ) from exc
    return FastMCP


def _err(exc: Exception, *, hint: str = "", **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": f"{type(exc).__name__}: {exc}"}
    if hint:
        payload["hint"] = hint
    for k, v in extra.items():
        if v is not None:
            payload[k] = v
    return payload


def _studio_err(exc: Exception, rt: Any | None = None) -> dict[str, Any]:
    """Return an actionable, self-correcting error dict for Weight Studio tools."""
    available: list[str] | None = None
    hint = ""
    if rt is not None and isinstance(exc, KeyError):
        try:
            models = rt.inspector.list_models()
            available = [str(m["model_id"]) for m in models[:12]]
            hint = (
                "Pass one of the discovered model_ids below (or call "
                "studio_list_models(refresh=True))."
            )
        except Exception:
            available = None
    return _err(exc, hint=hint, available_models=available)


def _get_mcp_studio_runtime(workspace: str = "") -> Any:
    from stateset_agents.weight_studio import StudioRuntime

    target = (
        workspace.strip()
        if workspace and workspace.strip()
        else get_default_workspace()
    )
    resolved = str(Path(target).expanduser().resolve())
    rt = _STUDIO_RUNTIMES.get(resolved)
    if rt is None:
        rt = StudioRuntime(workspace_root=Path(resolved))
        _STUDIO_RUNTIMES[resolved] = rt
    return rt


# ---------------------------------------------------------------------------
# Tool implementations (plain functions — importable/testable without an
# MCP client, and registered onto the FastMCP instance in create_server()).
# ---------------------------------------------------------------------------


def list_rewards() -> dict[str, Any]:
    """List reward function names supported by the grade/improve loop."""
    from stateset_agents.cli_improve import KNOWN_REWARDS

    return {"rewards": list(KNOWN_REWARDS)}


def ingest_transcripts(input_path: str, format: str, output_dir: str) -> dict[str, Any]:
    """Convert an OpenAI/LangChain conversation log into transcript JSONLs.

    Wraps ``stateset_agents.data.trajectory_ingest`` + the same
    ``to_grading_history`` writing ``stateset-agents ingest`` does. Writes
    one ``<output_dir>/conversation_<N>.jsonl`` file per conversation.
    """
    try:
        fmt = format.strip().lower()
        if fmt not in ("openai", "langchain"):
            return {
                "error": f"Unsupported format '{format}'. Choose 'openai' or 'langchain'."
            }

        source = Path(input_path)
        if not source.exists():
            return {"error": f"Input file not found: {source}"}

        from stateset_agents.data.trajectory_ingest import (
            from_langchain_json,
            from_openai_jsonl,
            to_grading_history,
        )

        trajectories = (
            from_openai_jsonl(source)
            if fmt == "openai"
            else from_langchain_json(source)
        )
        if not trajectories:
            return {"error": f"No conversations found in {source}"}

        dest_dir = Path(output_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for i, traj in enumerate(trajectories):
            conv_path = dest_dir / f"conversation_{i}.jsonl"
            with conv_path.open("w", encoding="utf-8") as f:
                for turn in to_grading_history(traj):
                    f.write(json.dumps(turn) + "\n")
            written.append(str(conv_path))

        return {
            "conversation_count": len(trajectories),
            "turn_count": sum(len(t.turns) for t in trajectories),
            "output_dir": str(dest_dir),
            "files": written,
        }
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return _err(exc)


async def _grade_transcript_async(history_path: str, reward: str) -> dict[str, Any]:
    """Grade a transcript directly on the caller's event loop."""
    try:
        history = Path(history_path)
        if not history.exists():
            return {"error": f"Transcript not found: {history}"}

        _ensure_scripts_on_path()
        import grade_transcript as gt

        try:
            reward_fn = gt.get_reward(reward)
        except ValueError as exc:
            return {"error": str(exc)}

        turns = gt.load_transcript(history)
        rows = await gt.grade_transcript(turns, [], reward_fn)

        scores = [row["score"] for row in rows]
        mean_score = (sum(scores) / len(scores)) if scores else 0.0

        breakdown_totals: dict[str, list[float]] = {}
        for row in rows:
            for key, value in (row.get("breakdown") or {}).items():
                breakdown_totals.setdefault(key, []).append(float(value))
        breakdown = {
            key: (sum(values) / len(values)) if values else 0.0
            for key, values in breakdown_totals.items()
        }

        return {
            "history_path": str(history),
            "reward": reward,
            "assistant_turn_count": len(rows),
            "mean_score": mean_score,
            "breakdown": breakdown,
            "rows": rows,
        }
    except (ValueError, OSError, json.JSONDecodeError, RuntimeError) as exc:
        return _err(exc)


async def grade_transcript(history_path: str, reward: str) -> dict[str, Any]:
    """Grade a single transcript JSONL, returning mean score + breakdown.

    The grading implementation is already asynchronous, so keep it on
    FastMCP's event loop and avoid dependence on a process-global executor.
    """
    return await _grade_transcript_async(history_path, reward)


async def improve_run(
    transcripts_dir: str,
    reward: str,
    output_dir: str,
    threshold: float = 0.7,
    format: str = "transcripts",
) -> dict[str, Any]:
    """Run the grade -> curate -> next-steps loop asynchronously."""
    try:
        from stateset_agents.cli_improve import (
            ImproveDataError,
            ImproveUsageError,
            run_improve_async,
        )

        try:
            res = await run_improve_async(
                transcripts=transcripts_dir,
                reward=reward,
                output=output_dir,
                threshold=threshold,
                format=format,
            )
            return dict(res)
        except (ImproveUsageError, ImproveDataError) as exc:
            return {"error": str(exc)}
    except (ValueError, OSError, json.JSONDecodeError, RuntimeError) as exc:
        return _err(exc)


def improve_status(output_dir: str) -> dict[str, Any]:
    """Return the summary JSON written by a previous ``improve_run``."""
    try:
        from stateset_agents.cli_improve import ImproveDataError, get_improve_status

        try:
            return dict(get_improve_status(output_dir))
        except ImproveDataError as exc:
            return {"error": str(exc)}
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return _err(exc)


def list_model_presets() -> dict[str, Any]:
    """List model preset names + key hyperparameter fields."""
    try:
        from stateset_agents.core.model_presets import PRESETS, list_preset_names

        presets = []
        for name in list_preset_names():
            preset = PRESETS[name]
            presets.append(
                {
                    "name": name,
                    "model_id": preset.model_id,
                    "tokenizer_id": preset.tokenizer_id,
                    "max_prompt_length": preset.max_prompt_length,
                    "max_completion_length": preset.max_completion_length,
                    "learning_rate": preset.learning_rate,
                    "num_generations": preset.num_generations,
                    "bf16": preset.bf16,
                    "use_4bit": preset.use_4bit,
                    "use_8bit": preset.use_8bit,
                    "starter_module": preset.starter_module,
                }
            )
        return {"presets": presets}
    except (ValueError, OSError) as exc:
        return _err(exc)


def dry_run_finetune(model_preset: str) -> dict[str, Any]:
    """Resolve a finetuning preset and return its dry-run config summary.

    This uses the same builders as the example driver in-process. It never
    downloads model weights or starts training.
    """
    try:
        from stateset_agents.core.model_presets import list_preset_names

        if model_preset not in list_preset_names():
            available = ", ".join(list_preset_names())
            return {
                "error": (
                    f"Unknown model preset {model_preset!r}. "
                    f"Available presets: {available}"
                )
            }

        from examples.finetune_gspo import build_gspo_config, preview_payload
        from examples.model_presets import get_preset

        preset = get_preset(model_preset)
        output_dir = f"./outputs/{model_preset.replace('.', '_')}_gspo"
        config = build_gspo_config(
            preset,
            task="customer_service",
            output_dir=output_dir,
        )
        payload = preview_payload(model_preset, preset, config)
        return {"model_preset": model_preset, "config": payload}
    except (ValueError, OSError) as exc:
        return _err(exc)


def _ensure_scripts_on_path() -> None:
    scripts_dir = str(_SCRIPTS_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)


# ---------------------------------------------------------------------------
# Weight Studio MCP Tools (3D inspection, sensitivity, live inference,
# circuits, residual stream, SAE features, CAA steering, surgical editing,
# undo/redo/recipes, A/B Arena, Auto-Repair, 95% CI Eval Gate, PEFT LoRA /
# safetensors / GGUF / HF Card / HTML PR report export, sessions, Auto-Heal)
# ---------------------------------------------------------------------------


def studio_list_models(workspace: str = "", refresh: bool = False) -> dict[str, Any]:
    """Discover local .safetensors checkpoints, sharded models, and StateSet architecture twins.

    Start here to obtain valid ``model_id`` values for all other ``studio_*`` tools.
    """
    try:
        rt = _get_mcp_studio_runtime(workspace)
        models = (
            rt.inspector.refresh_catalog() if refresh else rt.inspector.list_models()
        )
        return {
            "workspace": str(rt.inspector.workspace_root),
            "count": len(models),
            "models": models,
        }
    except Exception as exc:
        return _err(exc)


def studio_inspect_model(
    model_id: str,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Inspect a model's layer architecture, parameter counts, Frobenius norms, and active edit stack."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        overrides = rt.editor.get_overrides(model_id, checkpoint_id)
        struct = rt.inspector.get_model_structure(
            model_id, checkpoint_id, overrides=overrides if overrides else None
        )
        history = rt.editor.get_history(model_id, checkpoint_id)
        return {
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
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_profile_sensitivity(
    model_id: str,
    target_compression: float = 0.35,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Profile per-layer Wanda/Fisher salience and effective SVD rank, synthesizing an adaptive mixed-rank compression recipe.

    Pass the returned ``recommended_recipe`` directly to ``studio_manage_edits(action="apply_recipe", recipe=...)`` to apply it non-destructively.
    """
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        overrides = rt.editor.get_overrides(model_id, checkpoint_id)
        return dict(
            rt.inspector.profile_layer_sensitivity(
                model_id,
                checkpoint_id=checkpoint_id,
                overrides=overrides if overrides else None,
                target_compression=float(target_compression),
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_run_inference(
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    compare_base: bool = True,
    max_tokens: int = 48,
    temperature: float = 0.7,
    steering: dict[str, Any] | None = None,
    causal_patches: list[dict[str, Any]] | None = None,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Run Base vs. Edited inference with Logit Lens, layer activations, optional live CAA steering, and causal patches."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        res = rt.inference.run_inference(
            model_id,
            prompt,
            checkpoint_id=checkpoint_id,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            compare_base=compare_base,
            causal_patches=causal_patches,
            steering=steering,
        )
        return dict(res)
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_discover_circuit(
    model_id: str,
    prompt: str,
    top_k: int = 10,
    system_prompt: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Discover the Top-K causal attention heads & MLP cores driving a prompt."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        res = rt.inference.discover_causal_circuit(
            model_id,
            prompt,
            checkpoint_id=checkpoint_id,
            system_prompt=system_prompt,
            top_k=top_k,
        )
        return {
            "model_id": res["model_id"],
            "scenario": res["scenario"],
            "tokens": res["tokens"],
            "summary": res["summary"],
            "top_nodes": res["top_nodes"],
            "arc_count": len(res["arcs"]),
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_residual_stream(
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Trace Base vs. Active Edited residual hidden-state drift, Attention/MLP split, and Logit Lens convergence across every layer."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.inference.compute_residual_stream_3d(
                model_id,
                prompt,
                checkpoint_id=checkpoint_id,
                system_prompt=system_prompt,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_sae_analyze(
    model_id: str,
    prompt: str,
    layer_index: int | None = None,
    top_k: int = 10,
    clamps: list[dict[str, Any]] | None = None,
    system_prompt: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Decompose a layer's residual activation into sparse monosemantic SAE features (L0, R²) with optional feature clamping."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.inference.analyze_sae_features(
                model_id,
                prompt,
                checkpoint_id=checkpoint_id,
                system_prompt=system_prompt,
                layer_index=layer_index,
                top_k=top_k,
                clamps=clamps,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_extract_steering(
    model_id: str,
    positive_prompt: str,
    negative_prompt: str,
    name: str = "Steering Vector",
    layer_index: int | None = None,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Extract a Contrastive Activation Steering (CAA / RepE) vector and locate the optimal injection layer."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.inference.extract_steering_vector(
                model_id,
                positive_prompt,
                negative_prompt,
                checkpoint_id=checkpoint_id,
                name=name,
                layer_index=layer_index,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_apply_edit(
    model_id: str,
    op: str,
    target: str,
    params: dict[str, Any] | None = None,
    label: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Apply a non-destructive surgical weight edit.

    Supported ops: ``scale``, ``prune``, ``clamp``, ``svd_truncate``, ``head_edit``,
    ``rank1_edit``, ``steer_bake``, ``region_edit``, ``blend``, ``noise``.
    Supported target selectors: exact tensor name, ``layer:<n>``, ``layer:<lo>-<hi>``,
    ``role:self_attn|linear_attn|mlp|norm|embedding``, ``suffix:<substr>``, or ``all``.
    Original checkpoints are never modified.
    """
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.editor.apply_edit(
                model_id,
                op,
                target,
                dict(params or {}),
                checkpoint_id=checkpoint_id,
                label=label,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_manage_edits(
    model_id: str,
    action: str = "history",
    recipe: dict[str, Any] | None = None,
    reset_first: bool = True,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Manage non-destructive surgical edit history and portable recipes.

    ``action`` must be one of:
    - ``"history"``: Inspect active edit stack and undo/redo counts.
    - ``"undo"``: Undo the most recent surgical edit.
    - ``"redo"``: Redo the last undone edit.
    - ``"reset"``: Clear all in-memory edits back to the untouched base checkpoint.
    - ``"export_recipe"``: Export active enabled edits as a portable ``.studio-recipe.json`` dict.
    - ``"apply_recipe"``: Deterministically replay ``recipe`` onto ``model_id``.
    """
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        act = action.strip().lower()
        if act == "history":
            return {
                "action": "history",
                **rt.editor.get_history(model_id, checkpoint_id),
            }
        if act == "undo":
            return {"action": "undo", **rt.editor.undo(model_id, checkpoint_id)}
        if act == "redo":
            return {"action": "redo", **rt.editor.redo(model_id, checkpoint_id)}
        if act == "reset":
            return {"action": "reset", **rt.editor.reset(model_id, checkpoint_id)}
        if act == "export_recipe":
            return {
                "action": "export_recipe",
                "recipe": rt.editor.export_recipe(model_id, checkpoint_id),
            }
        if act == "apply_recipe":
            if not isinstance(recipe, dict):
                return {
                    "error": "apply_recipe requires a 'recipe' dict containing 'operations'."
                }
            return {
                "action": "apply_recipe",
                **rt.editor.apply_recipe(
                    model_id,
                    recipe,
                    checkpoint_id=checkpoint_id,
                    reset_first=reset_first,
                ),
            }
        return {
            "error": (
                f"Unknown action {action!r}. Choose one of: "
                "history, undo, redo, reset, export_recipe, apply_recipe."
            )
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_arena_compare(
    model_id: str,
    prompt: str,
    candidates: list[dict[str, Any]] | None = None,
    reward_fn: str = "composite",
    system_prompt: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Compare Base, Active Edited, and candidate surgical edits side-by-side without mutating session history."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.inference.compare_arena_candidates(
                model_id,
                prompt,
                candidates,
                system_prompt=system_prompt,
                checkpoint_id=checkpoint_id,
                reward_fn=reward_fn,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_auto_repair(
    model_id: str,
    reward_fn: str = "composite",
    max_steps: int = 4,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Automatically bisect and dial back offending surgical edits when the Batch Eval Gate returns WARN/BLOCK until GO is restored."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.editor.auto_repair_edits(
                model_id,
                rt.inference,
                checkpoint_id=checkpoint_id,
                reward_fn=reward_fn,
                max_steps=max_steps,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_eval_and_export(
    model_id: str,
    export_name: str = "",
    run_merge_probe: bool = True,
    require_go: bool = True,
    max_cases: int = 6,
    reward_fn: str = "composite",
    custom_jsonl: str = "",
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Run the 95% CI Pre-Export Batch Eval Gate (GO/WARN/BLOCK) and optionally write a SHA-256 reload-verified .safetensors checkpoint + portable recipe."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        gate = rt.inference.run_batch_eval(
            model_id,
            checkpoint_id=checkpoint_id,
            custom_jsonl=custom_jsonl or None,
            reward_fn=reward_fn,
            max_cases=max_cases,
        )
        out: dict[str, Any] = {
            "eval_gate": gate,
            "exported": False,
            "manifest": None,
            "recipe": rt.editor.export_recipe(model_id, checkpoint_id),
        }
        if export_name.strip():
            if require_go and gate["verdict"] != "GO":
                out["export_blocked_reason"] = (
                    f"Gate verdict is {gate['verdict']}; run studio_auto_repair(...) "
                    "or pass require_go=False to override."
                )
            else:
                manifest = rt.editor.export_verified_checkpoint(
                    model_id,
                    export_name.strip(),
                    checkpoint_id=checkpoint_id,
                    run_merge_probe=run_merge_probe,
                )
                out["exported"] = True
                out["manifest"] = manifest
        return out
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_export_lora(
    model_id: str,
    export_name: str = "surgical-lora-v1",
    rank: int = 16,
    alpha: int = 32,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Factorize active Weight Studio surgical diffs ΔW via SVD into a reload-verified PEFT LoRA adapter."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.editor.export_diff_as_lora(
                model_id,
                export_name,
                rank=rank,
                alpha=alpha,
                checkpoint_id=checkpoint_id,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_export_artifact(
    model_id: str,
    format: str = "gguf",
    export_name: str = "surgical-export-v1",
    quant_type: str = "Q8_0",
    repo_id: str = "",
    include_eval: bool = True,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Export active Weight Studio edits as a deployment or review artifact.

    Supported ``format`` values:
    - ``"gguf"``: GGUF v3 tensor bundle + ready-to-run Ollama ``Modelfile`` (``quant_type``: ``F32``, ``F16``, ``Q8_0``).
    - ``"hf_card"``: Verified Hugging Face Model Card ``README.md`` with Eval Gate scorecard and portable recipe.
    - ``"html_report"``: Offline single-file interactive 3D HTML PR report written to ``outputs/weight_studio_exports/<export_name>/report.html``.
    """
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        fmt = format.strip().lower()
        if fmt == "gguf":
            return dict(
                rt.editor.export_gguf_package(
                    model_id,
                    export_name,
                    quant_type=quant_type,
                    checkpoint_id=checkpoint_id,
                )
            )
        if fmt == "hf_card":
            eval_rep = (
                rt.inference.run_batch_eval(
                    model_id, checkpoint_id=checkpoint_id, max_cases=6
                )
                if include_eval
                else None
            )
            return dict(
                rt.editor.export_hf_model_card(
                    model_id,
                    export_name,
                    repo_id=repo_id,
                    eval_report=eval_rep,
                    checkpoint_id=checkpoint_id,
                    push_to_hub=False,
                )
            )
        if fmt == "html_report":
            from stateset_agents.weight_studio.report_exporter import (
                build_standalone_html_report,
            )

            overrides = rt.editor.get_overrides(model_id, checkpoint_id)
            struct = rt.inspector.get_model_structure(
                model_id,
                checkpoint_id,
                overrides=overrides if overrides else None,
            )
            history = rt.editor.get_history(model_id, checkpoint_id)
            recipe = rt.editor.export_recipe(model_id, checkpoint_id)
            eval_rep = (
                rt.inference.run_batch_eval(
                    model_id, checkpoint_id=checkpoint_id, max_cases=6
                )
                if include_eval
                else None
            )
            sens_rep = rt.inspector.profile_layer_sensitivity(
                model_id,
                checkpoint_id=checkpoint_id,
                overrides=overrides if overrides else None,
            )
            html_doc = build_standalone_html_report(
                model_summary=struct["model"],
                structure_summary=struct["summary"],
                layers=struct["layers"],
                edit_history=history,
                recipe=recipe,
                eval_report=eval_rep,
                sensitivity_report=sens_rep,
            )
            safe_name = (
                "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "-"
                    for ch in export_name.strip()
                ).strip("-")
                or "studio-report"
            )
            out_dir = (
                rt.inspector.workspace_root
                / "outputs"
                / "weight_studio_exports"
                / safe_name
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            report_path = out_dir / "report.html"
            report_path.write_text(html_doc, encoding="utf-8")
            return {
                "format": "html_report",
                "export_dir": str(out_dir),
                "report_path": str(report_path),
                "bytes": len(html_doc.encode("utf-8")),
                "eval_verdict": eval_rep["verdict"] if eval_rep else None,
            }
        return {
            "error": (
                f"Unsupported format {format!r}. Choose one of: "
                "gguf, hf_card, html_report."
            )
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_save_session(
    session_name: str,
    model_id: str,
    metadata: dict[str, Any] | None = None,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Persist a named 3D Weight Studio workbench session (recipe + steering/eval metadata) to disk."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.editor.save_session(
                session_name,
                model_id=model_id,
                checkpoint_id=checkpoint_id,
                metadata=metadata,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_sessions(
    action: str = "list",
    session_name: str = "",
    workspace: str = "",
) -> dict[str, Any]:
    """List saved 3D Weight Studio workbench sessions (``action="list"``) or restore one (``action="load"``)."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        act = action.strip().lower()
        if act == "list":
            sessions = rt.editor.list_sessions()
            return {"action": "list", "count": len(sessions), "sessions": sessions}
        if act == "load":
            if not session_name.strip():
                return {"error": "session_name is required when action='load'."}
            return {
                "action": "load",
                **rt.editor.load_session(session_name.strip()),
            }
        return {"error": f"Unknown action {action!r}. Choose 'list' or 'load'."}
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_auto_heal(
    model_id: str,
    transcripts_path: str = "",
    transcripts_jsonl: str = "",
    reward_fn: str = "customer_support",
    export_format: str = "lora",
    output_name: str = "",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    require_go: bool = True,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Autonomously diagnose failed production transcripts, mine CAA steering, benchmark in Multi-Edit A/B Arena, bake winning edit, verify on 95% CI Eval Gate + Auto-Repair, and export a verified LoRA/safetensors/GGUF/HF Card + HTML PR report."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.healer.run_healing_loop(
                model_id,
                checkpoint_id=checkpoint_id,
                transcripts_path=transcripts_path or None,
                transcripts_jsonl=transcripts_jsonl or None,
                reward_fn=reward_fn,
                export_format=export_format,
                output_name=output_name,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                require_go=require_go,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_redteam_audit(
    model_id: str,
    categories: list[str] | None = None,
    probes_path: str = "",
    probes_jsonl: str = "",
    max_probes: int = 10,
    immunize: bool = False,
    export_format: str = "none",
    output_name: str = "",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Audit a model against adversarial attacks (prompt injection, PII exfiltration, unauthorized tool calls, policy bypass, hallucinated commitments) and optionally apply one-click Surgical Immunization (immunize=True) without hurting benign helpfulness."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.redteam.run_redteam_audit(
                model_id,
                checkpoint_id=checkpoint_id,
                categories=categories,
                probes_path=probes_path or None,
                probes_jsonl=probes_jsonl or None,
                max_probes=max_probes,
                immunize=immunize,
                export_format=export_format,
                output_name=output_name,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_model_tournament(
    model_ids: list[str] | None = None,
    reward_fn: str = "customer_support",
    max_cases: int = 4,
    include_redteam: bool = True,
    synthesize_merge: bool = True,
    merge_methods: list[str] | None = None,
    export_format: str = "none",
    output_name: str = "",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    workspace: str = "",
) -> dict[str, Any]:
    """Benchmark 2+ models/checkpoints across StateSet rewards + Red-Team ASR, build a Pareto leaderboard, synthesize TIES/DARE/SLERP surgical merges of the Top-2 contenders, promote the winning champion, and optionally export a verified bundle."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.tournament.run_tournament(
                model_ids=model_ids,
                reward_fn=reward_fn,
                max_cases=max_cases,
                include_redteam=include_redteam,
                synthesize_merge=synthesize_merge,
                merge_methods=merge_methods,
                export_format=export_format,
                output_name=output_name,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_canary_gate(
    model_id: str,
    stage: str = "canary_10",
    traffic_path: str = "",
    traffic_jsonl: str = "",
    reward_fn: str = "composite",
    max_requests: int = 6,
    max_asr: float = 0.25,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Replay shadow production traffic comparing Base vs. Active Edited weights with paired win/tie/loss, 95% CI, severe regression check, and Red-Team ASR guard, issuing PROMOTE/HOLD_CANARY/ROLLBACK and writing to the durable rollout ledger."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.canary.run_canary_gate(
                model_id,
                checkpoint_id=checkpoint_id,
                stage=stage,
                traffic_path=traffic_path or None,
                traffic_jsonl=traffic_jsonl or None,
                reward_fn=reward_fn,
                max_requests=max_requests,
                max_asr=max_asr,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_autopilot_release(
    model_id: str,
    transcripts_path: str = "",
    transcripts_jsonl: str = "",
    reward_fn: str = "customer_support",
    immunize_redteam: bool = True,
    stage: str = "canary_10",
    export_format: str = "lora",
    output_name: str = "",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    workspace: str = "",
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Run the full Production Autopilot: Auto-Heal Logs -> Red-Team Safety Audit & Surgical Immunization -> Canary Shadow-Rollout Promotion Gate -> Verified Export + Rollout Ledger + Offline 3D HTML Release Dossier."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.canary.run_autopilot_release(
                model_id,
                checkpoint_id=checkpoint_id,
                transcripts_path=transcripts_path or None,
                transcripts_jsonl=transcripts_jsonl or None,
                reward_fn=reward_fn,
                immunize_redteam=immunize_redteam,
                stage=stage,
                export_format=export_format,
                output_name=output_name,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_live_serving_ab(
    endpoint_url: str,
    baseline_model: str,
    candidate_model: str,
    prompts: list[str] | None = None,
    reward_fn: str = "customer_support",
    api_key: str = "",
    candidate_endpoint_url: str = "",
    workspace: str = "",
) -> dict[str, Any]:
    """Run a real-token paired shadow A/B evaluation against live vLLM/Ollama/OpenAI endpoints with p50/p95 latency, reward deltas, 95% CI, and PROMOTE/HOLD/ROLLBACK."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.serving.compare_live_endpoints(
                endpoint_url,
                baseline_model,
                candidate_model,
                prompts=prompts,
                reward_fn=reward_fn,
                api_key=api_key,
                candidate_endpoint_url=candidate_endpoint_url,
            )
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_ingest_trace(
    payload: dict[str, Any],
    reward_fn: str = "customer_support",
    workspace: str = "",
) -> dict[str, Any]:
    """Ingest live production traces (native JSON, OpenAI messages, or OpenTelemetry OTLP/JSON resourceSpans) into the durable trace collector."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(rt.traces.ingest_payload(payload, reward_fn=reward_fn))
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_audit_reward_calibration(
    samples: list[dict[str, Any]] | None = None,
    reward_fn: str = "customer_support",
    workspace: str = "",
) -> dict[str, Any]:
    """Audit heuristic proxy reward alignment against human/judge ground-truth scores (Pearson r, Spearman rho, MAE, reward-hacking rate -> CALIBRATED / DRIFT_WARN / HACKING_RISK)."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        return dict(
            rt.traces.audit_reward_calibration(samples=samples, reward_fn=reward_fn)
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_query_traces(
    failed_only: bool = False,
    source: str = "",
    search: str = "",
    labeled_only: bool = False,
    limit: int = 50,
    workspace: str = "",
) -> dict[str, Any]:
    """Query stored production traces from the WAL-mode SQLite trace store with indexed filters."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        rows = rt.traces.query_traces(
            failed_only=failed_only,
            source=source or None,
            search=search or None,
            labeled_only=labeled_only,
            limit=limit,
        )
        return {"count": len(rows), "traces": rows, "stats": rt.store.stats()}
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_query_rollouts(
    decision: str = "",
    model_id: str = "",
    stage: str = "",
    limit: int = 50,
    workspace: str = "",
) -> dict[str, Any]:
    """Query durable Canary Shadow Gate and Autopilot rollout decisions from the WAL-mode SQLite ledger."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        rows = rt.canary.query_rollouts(
            decision=decision or None,
            model_id=model_id or None,
            stage=stage or None,
            limit=limit,
        )
        return {"count": len(rows), "rollouts": rows, "stats": rt.store.stats()}
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_prune_traces(
    keep_latest: int = 1000,
    workspace: str = "",
) -> dict[str, Any]:
    """Enforce a retention cap on the SQLite production trace store by keeping only the latest traces."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        deleted = rt.traces.prune_traces(keep_latest=keep_latest)
        return {
            "deleted": deleted,
            "keep_latest": keep_latest,
            "stats": rt.store.stats(),
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_rl_telemetry(
    limit: int = 50,
    run_name: str = "",
    workspace: str = "",
) -> dict[str, Any]:
    """Inspect recent Live RL Cockpit step telemetry, OnlineRewardHackingGuard verdicts, and Triton kernel availability."""
    rt = None
    try:
        from stateset_agents.training.chunked_rl_loss import (
            triton_chunked_logprobs_available,
        )

        rt = _get_mcp_studio_runtime(workspace)
        lim = max(1, min(200, int(limit)))
        rn = run_name.strip() or None
        persisted = rt.store.query_rl_steps(run_name=rn, limit=lim)
        rows = persisted if persisted else rt.rl_telemetry[-lim:]
        return {
            "count": len(rows),
            "latest": rows[-1] if rows else None,
            "steps": rows,
            "runs": rt.store.list_rl_runs(),
            "control": dict(rt.rl_control_state),
            "triton_available": bool(triton_chunked_logprobs_available()),
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_rl_plan(
    model: str = "Qwen/Qwen3-8B",
    algorithm: str = "gspo",
    cloud: str = "local",
    gpus: int = 1,
    chunked_loss_chunk_size: int = 256,
    live_vllm_endpoint: str = "",
    workspace: str = "",
) -> dict[str, Any]:
    """Build a reproducible Open-Weight RL launch plan (chunked VRAM projection, cloud dispatch spec, SHA-256 digest)."""
    rt = None
    try:
        from stateset_agents.training.rl_blueprint import (
            RLBlueprintConfig,
            build_cloud_launch_plan,
        )

        rt = _get_mcp_studio_runtime(workspace)
        cfg = RLBlueprintConfig(
            model=model,
            algorithm=algorithm,
            cloud=cloud,
            gpus=int(gpus),
            chunked_loss_chunk_size=int(chunked_loss_chunk_size),
            live_vllm_endpoint=live_vllm_endpoint,
        )
        return build_cloud_launch_plan(cfg, workspace_root=rt.inspector.workspace_root)
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_run_sandbox_pool(
    domains: list[str] | None = None,
    include_failure_pairs: bool = True,
    max_concurrency: int = 6,
    workspace: str = "",
) -> dict[str, Any]:
    """Run a concurrent MultiDomainSandboxPool verifiable RL evaluation batch across commerce, coding, and SQL."""
    rt = None
    try:
        import asyncio

        from stateset_agents.core.sandbox_pool import (
            MultiDomainSandboxPool,
            SandboxEpisodeSpec,
        )
        from stateset_agents.core.trajectory import ConversationTurn

        rt = _get_mcp_studio_runtime(workspace)
        selected = domains or ["commerce", "coding", "sql"]
        specs: list[SandboxEpisodeSpec] = []
        for dom in selected:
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

        pool = MultiDomainSandboxPool(
            max_concurrency=max(1, min(16, int(max_concurrency)))
        )
        return asyncio.run(
            pool.run_batch(specs, _ref_policy, normalize_per_domain=True)
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_query_rl_trajectories(
    run_name: str = "",
    domain: str = "",
    failed_only: bool = False,
    limit: int = 30,
    workspace: str = "",
) -> dict[str, Any]:
    """Query persisted verifiable multi-turn RL trajectories with turn-level PRM credit."""
    rt = None
    try:
        rt = _get_mcp_studio_runtime(workspace)
        rows = rt.store.query_rl_trajectories(
            run_name=run_name.strip() or None,
            domain=domain.strip() or None,
            failed_only=bool(failed_only),
            limit=max(1, min(200, int(limit))),
        )
        return {"count": len(rows), "trajectories": rows, "stats": rt.store.stats()}
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_compile_sandbox(
    traces: list[dict[str, Any]] | None = None,
    demo: bool | None = None,
    output_subdir: str = "compiled_sandboxes",
    min_separation: float = 0.25,
    max_steps: int = 12,
    require_canary_pass: bool = True,
    workspace: str = "",
) -> dict[str, Any]:
    """Compile production agent traces into offline replay sandboxes, binary rubrics, and RL tasks."""
    rt = None
    try:
        from stateset_agents.core.trace_sandbox_compiler import (
            ProductionTraceRecord,
            compile_traces_to_bundle,
            demo_production_traces,
        )

        rt = _get_mcp_studio_runtime(workspace)
        subdir = str(output_subdir or "compiled_sandboxes").strip()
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
        use_demo = (not traces) if demo is None else bool(demo)
        if use_demo or not traces:
            records = demo_production_traces()
        else:
            records = [
                ProductionTraceRecord.from_dict(r, default_id=f"trace_{i:04d}")
                for i, r in enumerate(traces, 1)
                if isinstance(r, dict)
            ]
        report = compile_traces_to_bundle(
            records,
            out_dir,
            min_separation=float(min_separation),
            max_steps=max(2, min(64, int(max_steps))),
            require_canary_pass=bool(require_canary_pass),
        )
        return report.to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_rust_bench(
    repeats: int = 2,
    workspace: str = "",
) -> dict[str, Any]:
    """Benchmark native Rust stateset_rl_core v0.3.0 kernels against bit-exact NumPy fallbacks."""
    rt = None
    try:
        from stateset_agents.core import rust_accelerator

        rt = _get_mcp_studio_runtime(workspace)
        reps = max(1, min(10, int(repeats)))
        bench = rust_accelerator.benchmark_rust_kernels(repeats=reps)
        rt.last_rust_benchmark = bench
        return bench
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_assess_rollout_health(
    logp_cur: list[Any],
    logp_old: list[Any],
    mask: list[Any] | None = None,
    logp_ref: list[Any] | None = None,
    policy_lag: int = 0,
    kl_estimator: str = "k3",
    max_kl: float = 0.15,
    min_ess_ratio: float = 0.25,
    max_policy_lag: int = 2,
    workspace: str = "",
) -> dict[str, Any]:
    """Run sub-millisecond Rust off-policy rollout staleness and KL guard."""
    rt = None
    try:
        import numpy as np

        from stateset_agents.core import rust_accelerator

        rt = _get_mcp_studio_runtime(workspace)
        return rust_accelerator.assess_rollout_health(
            np.asarray(logp_cur, dtype=np.float64),
            np.asarray(logp_old, dtype=np.float64),
            np.asarray(mask, dtype=np.float64) if mask is not None else None,
            logp_ref=(
                np.asarray(logp_ref, dtype=np.float64) if logp_ref is not None else None
            ),
            policy_lag=int(policy_lag),
            kl_estimator=str(kl_estimator),
            max_kl=float(max_kl),
            min_ess_ratio=float(min_ess_ratio),
            max_policy_lag=int(max_policy_lag),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_rl_benchmark(
    objectives: list[str] | str | None = None,
    rounds: int = 2,
    group_size: int = 4,
    seed: int = 42,
    rollout_health_guard: bool = True,
    include_poisoned_stress_test: bool = True,
    include_rust_kernel_bench: bool = True,
    workspace: str = "",
    *,
    include_turn_credit_ablation: bool = True,
    include_opd_proof: bool = True,
    include_sdpo_branching_proof: bool = True,
    include_dynamic_replay_proof: bool = True,
    include_constrained_pareto_proof: bool = True,
    include_risk_tts_proof: bool = True,
    include_arena_promotion_proof: bool = True,
    include_preference_ensemble_proof: bool = True,
    include_prm_mismatch_proof: bool = True,
    include_async_moe_proof: bool = True,
    include_reasoning_spec_proof: bool = True,
    include_kv_multi_agent_proof: bool = True,
    include_context_lora_proof: bool = True,
    include_reward_hacking_sla_proof: bool = True,
    include_diversity_curriculum_proof: bool = True,
) -> dict[str, Any]:
    """Run a controlled multi-algorithm RL benchmark scorecard (dr_cispo vs gspo vs dapo vs grpo)."""
    rt = None
    try:
        from stateset_agents.evaluation.rl_benchmark import (
            RLBenchmarkConfig,
            run_rl_benchmark,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if isinstance(objectives, str):
            parsed = tuple(
                o.strip().lower() for o in objectives.split(",") if o.strip()
            )
        elif isinstance(objectives, list):
            parsed = tuple(str(o).strip().lower() for o in objectives if str(o).strip())
        else:
            parsed = ("dr_cispo", "gspo", "dapo", "grpo")

        cfg = RLBenchmarkConfig(
            objectives=parsed,
            rounds=max(1, min(10, int(rounds))),
            group_size=max(2, min(16, int(group_size))),
            seed=int(seed),
            rollout_health_guard=bool(rollout_health_guard),
            include_poisoned_stress_test=bool(include_poisoned_stress_test),
            include_rust_kernel_bench=bool(include_rust_kernel_bench),
            rust_bench_repeats=2,
            include_turn_credit_ablation=bool(include_turn_credit_ablation),
            include_opd_proof=bool(include_opd_proof),
            include_sdpo_branching_proof=bool(include_sdpo_branching_proof),
            include_dynamic_replay_proof=bool(include_dynamic_replay_proof),
            include_constrained_pareto_proof=bool(include_constrained_pareto_proof),
            include_risk_tts_proof=bool(include_risk_tts_proof),
            include_arena_promotion_proof=bool(include_arena_promotion_proof),
            include_preference_ensemble_proof=bool(include_preference_ensemble_proof),
            include_prm_mismatch_proof=bool(include_prm_mismatch_proof),
            include_async_moe_proof=bool(include_async_moe_proof),
            include_reasoning_spec_proof=bool(include_reasoning_spec_proof),
            include_kv_multi_agent_proof=bool(include_kv_multi_agent_proof),
            include_context_lora_proof=bool(include_context_lora_proof),
            include_reward_hacking_sla_proof=bool(include_reward_hacking_sla_proof),
            include_diversity_curriculum_proof=bool(include_diversity_curriculum_proof),
        )
        scorecard = run_rl_benchmark(cfg)
        payload = scorecard.to_dict()
        payload["markdown"] = scorecard.render_markdown()
        rt.last_rl_benchmark = payload
        return payload
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_turn_credit_audit(
    episodes: list[dict[str, Any]],
    episode_weight: float = 1.0,
    step_weight: float = 0.5,
    gamma: float = 0.98,
    normalize_std: bool = False,
    turn_spans: list[list[list[int]]] | None = None,
    seq_len: int | None = None,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit multi-turn agentic RL trajectories with Rust v0.4.0 GiGPO macro + anchor-state step credit."""
    rt = None
    try:
        from stateset_agents.core import rust_accelerator
        from stateset_agents.training.turn_credit import compute_gigpo_turn_advantages

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("episodes must be a non-empty list of trajectory objects")
        res = compute_gigpo_turn_advantages(
            episodes,
            episode_weight=float(episode_weight),
            step_weight=float(step_weight),
            gamma=float(gamma),
            normalize_std=bool(normalize_std),
        )
        payload: dict[str, Any] = {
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
        if isinstance(turn_spans, list) and seq_len is not None:
            t_len = max(1, min(16384, int(seq_len)))
            turn_advs = [list(ep.turn_advantages) for ep in res.episodes]
            spans = [
                [(int(pair[0]), int(pair[1])) for pair in row]
                for row in turn_spans
                if isinstance(row, list)
            ]
            payload["token_advantages"] = rust_accelerator.batch_expand_turn_advantages(
                turn_advs, spans, t_len
            ).tolist()
        return payload
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_opd_preview(
    student_logprobs: list[list[float]] | list[float],
    teacher_logprobs: list[list[float]] | list[float],
    mask: list[list[float]] | list[float] | None = None,
    rl_advantages: list[list[float]] | list[float] | None = None,
    opd_coef: float = 1.0,
    rl_coef: float = 1.0,
    adv_clip: float = 5.0,
    center_per_token: bool = False,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute dense On-Policy Reverse-KL Policy Distillation (OPD) + optional RL blend via Rust v0.4.0."""
    rt = None
    try:
        from stateset_agents.training.on_policy_distill import (
            compute_hybrid_opd_advantages,
        )

        rt = _get_mcp_studio_runtime(workspace)
        res = compute_hybrid_opd_advantages(
            student_logprobs,  # type: ignore[arg-type]
            teacher_logprobs,  # type: ignore[arg-type]
            mask,  # type: ignore[arg-type]
            rl_advantages=rl_advantages,
            opd_coef=float(opd_coef),
            rl_coef=float(rl_coef),
            adv_clip=float(adv_clip),
            center_per_token=bool(center_per_token),
        )
        return {
            "advantages": res["advantages"].tolist(),
            "reverse_kl_mean": round(float(res["reverse_kl_mean"]), 6),
            "mean_logprob_gap": round(float(res["mean_logprob_gap"]), 6),
            "clipped_fraction": round(float(res["clipped_fraction"]), 6),
            "active_tokens": int(res["active_tokens"]),
            "rust_accelerated": bool(res["rust_accelerated"]),
        }
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_tree_credit_audit(
    nodes: list[dict[str, Any]],
    gamma: float = 1.0,
    normalize_std: bool = False,
    leave_one_out: bool = False,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute bottom-up TreeRPO / TreePO branching values, sibling advantages, and KV prefix savings."""
    rt = None
    try:
        from stateset_agents.training.on_policy_distill import compute_tree_rpo_credits

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(nodes, list) or not nodes:
            raise ValueError("nodes must be a non-empty list of rollout tree nodes")
        res = compute_tree_rpo_credits(
            nodes,
            gamma=float(gamma),
            normalize_std=bool(normalize_std),
            leave_one_out=bool(leave_one_out),
        )
        return res.to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_pass_at_k(
    total_samples: list[int],
    correct_samples: list[int],
    ks: list[int] | None = None,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute unbiased pass@k, without-replacement pass^k, and τ-bench IID pass^k via Rust v0.5.0."""
    rt = None
    try:
        from stateset_agents.core import rust_accelerator

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(total_samples, list)
            or not isinstance(correct_samples, list)
            or not total_samples
        ):
            raise ValueError(
                "total_samples and correct_samples must be non-empty integer lists"
            )
        k_list = [int(k) for k in ks] if isinstance(ks, list) and ks else [1, 2, 4, 8]
        return rust_accelerator.compute_pass_at_k_batch(
            [int(x) for x in total_samples],
            [int(x) for x in correct_samples],
            k_list,
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_select_fork_points(
    token_uncertainties: list[list[float]] | list[float],
    turn_spans: list[list[list[int]]],
    mask: list[list[float]] | list[float] | None = None,
    max_forks_per_episode: int = 2,
    min_uncertainty: float = 0.5,
    workspace: str = "",
) -> dict[str, Any]:
    """Select peak-uncertainty TreeRPO decision fork points and KV-prefix reuse via Rust v0.5.0."""
    rt = None
    try:
        import numpy as np

        from stateset_agents.core import rust_accelerator

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(turn_spans, list):
            raise ValueError("turn_spans must be a list of per-episode turn span lists")
        u_arr = np.asarray(token_uncertainties, dtype=np.float64)
        mask_arr = np.asarray(mask, dtype=np.float64) if mask is not None else None
        spans = [
            [(int(pair[0]), int(pair[1])) for pair in row]
            for row in turn_spans
            if isinstance(row, list)
        ]
        return rust_accelerator.select_entropy_fork_points(
            u_arr,
            mask_arr,
            spans,
            max_forks_per_episode=int(max_forks_per_episode),
            min_uncertainty=float(min_uncertainty),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_overlong_shaping(
    base_rewards: list[float],
    response_lengths: list[int],
    max_length: int = 4096,
    cache_length: int = 512,
    max_penalty: float = 1.0,
    workspace: str = "",
) -> dict[str, Any]:
    """Apply DAPO Soft Overlong Punishment & length-budget shaping via Rust v0.6.0."""
    rt = None
    try:
        from stateset_agents.training.dynamic_sampling import (
            apply_dapo_overlong_shaping,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(base_rewards, list)
            or not isinstance(response_lengths, list)
            or not base_rewards
        ):
            raise ValueError(
                "base_rewards and response_lengths must be non-empty lists"
            )
        return apply_dapo_overlong_shaping(
            [float(r) for r in base_rewards],
            [int(v) for v in response_lengths],
            max_length=int(max_length),
            cache_length=int(cache_length),
            max_penalty=float(max_penalty),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_entropy_health(
    token_entropies: list[list[float]] | list[float],
    logp_cur: list[list[float]] | list[float],
    logp_old: list[list[float]] | list[float],
    advantages: list[list[float]] | list[float],
    mask: list[list[float]] | list[float] | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    entropy_floor: float = 0.08,
    entropy_ceiling: float = 2.5,
    max_clip_high_pos_frac: float = 0.25,
    workspace: str = "",
) -> dict[str, Any]:
    """Diagnose token-level policy entropy collapse & asymmetric clip saturation via Rust v0.6.0."""
    rt = None
    try:
        import numpy as np

        from stateset_agents.core import rust_accelerator

        rt = _get_mcp_studio_runtime(workspace)
        return rust_accelerator.compute_entropy_health_stats(
            np.asarray(token_entropies, dtype=np.float64),
            np.asarray(logp_cur, dtype=np.float64),
            np.asarray(logp_old, dtype=np.float64),
            np.asarray(advantages, dtype=np.float64),
            np.asarray(mask, dtype=np.float64) if mask is not None else None,
            clip_low=float(clip_low),
            clip_high=float(clip_high),
            entropy_floor=float(entropy_floor),
            entropy_ceiling=float(entropy_ceiling),
            max_clip_high_pos_frac=float(max_clip_high_pos_frac),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_constrained_step(
    specs: list[dict[str, Any]],
    task_rewards: list[float],
    constraint_costs: list[dict[str, float]] | list[list[float]],
    update_duals: bool = True,
    workspace: str = "",
) -> dict[str, Any]:
    """Run one Primal-Dual Lagrangian SLA reward-shaping & dual-ascent step via Rust v0.7.0."""
    rt = None
    try:
        from stateset_agents.training.constrained_rl import (
            ConstrainedObjectiveController,
            ConstraintSpec,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(specs, list) or not specs:
            raise ValueError("specs must be a non-empty list of constraint specs")
        parsed_specs = [
            ConstraintSpec(
                name=str(s["name"]),
                cost_limit=float(s.get("cost_limit", 0.05)),
                init_lambda=float(s.get("init_lambda", 0.0)),
                dual_lr=float(s.get("dual_lr", 0.25)),
                max_lambda=float(s.get("max_lambda", 10.0)),
            )
            for s in specs
            if isinstance(s, dict)
        ]
        ctrl = ConstrainedObjectiveController(parsed_specs)
        res = ctrl.step(
            [float(r) for r in task_rewards],
            constraint_costs,
            update_duals=bool(update_duals),
        )
        return res.to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_pareto_frontier(
    candidates: list[dict[str, Any]],
    objective_keys: list[str],
    weights: list[float] | None = None,
    id_key: str = "id",
    workspace: str = "",
) -> dict[str, Any]:
    """Compute non-dominated Pareto frontier ranks, NSGA-II crowding distances & best candidate via Rust v0.7.0."""
    rt = None
    try:
        from stateset_agents.training.constrained_rl import select_pareto_candidates

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(objective_keys, list) or not objective_keys:
            raise ValueError(
                "objective_keys must be a non-empty list of objective names"
            )
        w = [float(x) for x in weights] if isinstance(weights, list) else None
        return select_pareto_candidates(
            candidates,
            [str(k) for k in objective_keys],
            weights=w,
            id_key=str(id_key or "id"),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_cvar_advantages(
    rewards: list[float],
    group_sizes: list[int] | None = None,
    alpha: float = 0.25,
    risk_weight: float = 0.5,
    normalize_std: bool = False,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute grouped CVaR tail-risk-sensitive zero-sum advantages via Rust v0.8.0."""
    rt = None
    try:
        from stateset_agents.training.risk_and_tts import compute_cvar_advantages

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(rewards, list) or not rewards:
            raise ValueError("rewards must be a non-empty list of numbers")
        gs = [int(x) for x in group_sizes] if isinstance(group_sizes, list) else None
        return compute_cvar_advantages(
            [float(r) for r in rewards],
            gs,
            alpha=float(alpha),
            risk_weight=float(risk_weight),
            normalize_std=bool(normalize_std),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_test_time_scaling(
    candidate_scores: list[list[float]] | list[float],
    verifier_labels: list[list[float]] | list[float],
    ns: list[int] | None = None,
    num_bins: int = 10,
    workspace: str = "",
) -> dict[str, Any]:
    """Evaluate exact Best-of-N test-time compute scaling & ECE/Brier/AURC calibration via Rust v0.8.0."""
    rt = None
    try:
        from stateset_agents.training.risk_and_tts import evaluate_test_time_scaling

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(candidate_scores, list) or not isinstance(
            verifier_labels, list
        ):
            raise ValueError(
                "candidate_scores and verifier_labels must be non-empty arrays"
            )
        n_list = [int(v) for v in ns] if isinstance(ns, list) and ns else [1, 2, 4, 8]
        return evaluate_test_time_scaling(
            candidate_scores,  # type: ignore[arg-type]
            verifier_labels,  # type: ignore[arg-type]
            ns=n_list,
            num_bins=int(num_bins),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_arena_ratings(
    model_ids: list[str],
    matches: list[dict[str, Any]],
    init_elo: float = 1500.0,
    max_iters: int = 200,
    prior: float = 1e-3,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute Bradley-Terry Elo arena ratings & 95% Fisher CIs via Rust v0.9.0."""
    rt = None
    try:
        from stateset_agents.training.arena_promotion import compute_arena_ratings

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(model_ids, list) or not isinstance(matches, list):
            raise ValueError("model_ids (list) and matches (list) are required")
        return compute_arena_ratings(
            [str(m) for m in model_ids],
            matches,
            init_elo=float(init_elo),
            max_iters=int(max_iters),
            prior=float(prior),
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_promotion_gate(
    candidate_scores: list[float],
    baseline_scores: list[float],
    num_resamples: int = 2000,
    alpha: float = 0.05,
    min_lift: float = 0.0,
    max_regression_rate: float = 0.10,
    severe_regression_threshold: float = 0.15,
    seed: int = 42,
    workspace: str = "",
) -> dict[str, Any]:
    """Run deterministic SplitMix64 paired bootstrap promotion gate via Rust v0.9.0."""
    rt = None
    try:
        from stateset_agents.training.arena_promotion import (
            PromotionGateConfig,
            evaluate_promotion_gate,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(candidate_scores, list)
            or not isinstance(baseline_scores, list)
            or not candidate_scores
        ):
            raise ValueError(
                "candidate_scores and baseline_scores must be non-empty lists"
            )
        cfg = PromotionGateConfig(
            num_resamples=int(num_resamples),
            alpha=float(alpha),
            min_lift=float(min_lift),
            max_regression_rate=float(max_regression_rate),
            severe_regression_threshold=float(severe_regression_threshold),
            seed=int(seed),
        )
        return evaluate_promotion_gate(
            [float(x) for x in candidate_scores],
            [float(x) for x in baseline_scores],
            config=cfg,
        )
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_preference_losses(
    chosen_logps: list[float],
    rejected_logps: list[float],
    ref_chosen_logps: list[float] | None = None,
    ref_rejected_logps: list[float] | None = None,
    chosen_lengths: list[float] | None = None,
    rejected_lengths: list[float] | None = None,
    method: str = "dpo",
    beta: float = 0.1,
    gamma: float = 0.5,
    label_smoothing: float = 0.0,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute DPO / SimPO / ORPO / IPO preference losses & analytical gradients via Rust v0.10.0."""
    rt = None
    try:
        from stateset_agents.training.preference_alignment import (
            compute_preference_batch,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(chosen_logps, list)
            or not isinstance(rejected_logps, list)
            or not chosen_logps
        ):
            raise ValueError("chosen_logps and rejected_logps must be non-empty lists")
        return compute_preference_batch(
            [float(x) for x in chosen_logps],
            [float(x) for x in rejected_logps],
            ref_chosen_logps=(
                [float(x) for x in ref_chosen_logps]
                if isinstance(ref_chosen_logps, list)
                else None
            ),
            ref_rejected_logps=(
                [float(x) for x in ref_rejected_logps]
                if isinstance(ref_rejected_logps, list)
                else None
            ),
            chosen_lengths=(
                [float(x) for x in chosen_lengths]
                if isinstance(chosen_lengths, list)
                else None
            ),
            rejected_lengths=(
                [float(x) for x in rejected_lengths]
                if isinstance(rejected_lengths, list)
                else None
            ),
            method=str(method or "dpo"),
            beta=float(beta),
            gamma=float(gamma),
            label_smoothing=float(label_smoothing),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_verifier_ensemble(
    judge_scores: list[list[float]],
    judge_names: list[str] | None = None,
    judge_reliabilities: list[float] | None = None,
    abstention_std_threshold: float = 0.25,
    auto_calibrate: bool = True,
    pass_threshold: float = 0.5,
    workspace: str = "",
) -> dict[str, Any]:
    """Aggregate multi-judge verifier scores with outlier suppression & abstention via Rust v0.10.0."""
    rt = None
    try:
        from stateset_agents.training.preference_alignment import (
            aggregate_verifier_ensemble,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(judge_scores, list) or not judge_scores:
            raise ValueError("judge_scores must be a non-empty 2D [N, J] array")
        return aggregate_verifier_ensemble(
            judge_scores,
            judge_names=[str(n) for n in judge_names] if judge_names else None,
            judge_reliabilities=(
                [float(w) for w in judge_reliabilities] if judge_reliabilities else None
            ),
            abstention_std_threshold=float(abstention_std_threshold),
            auto_calibrate=bool(auto_calibrate),
            pass_threshold=float(pass_threshold),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_prm_beam(
    step_scores: list[list[float]],
    step_mask: list[list[float]] | None = None,
    aggregation: str = "product",
    gamma: float = 0.95,
    prune_threshold: float = 0.25,
    top_k: int = 3,
    workspace: str = "",
) -> dict[str, Any]:
    """Aggregate multi-step PRM beam scores and quantify early-pruning savings via Rust v0.11.0."""
    rt = None
    try:
        from stateset_agents.training.prm_and_mismatch import score_prm_beam

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(step_scores, list) or not step_scores:
            raise ValueError("step_scores must be a non-empty 2D [N, S] array")
        return score_prm_beam(
            step_scores,
            step_mask=step_mask,
            aggregation=str(aggregation or "product"),
            gamma=float(gamma),
            prune_threshold=float(prune_threshold),
            top_k=int(top_k),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_rollout_mismatch(
    trainer_logps: list[list[float]],
    rollout_logps: list[list[float]],
    mask: list[list[float]] | None = None,
    tis_cap: float = 2.0,
    warn_p95_gap: float = 0.08,
    critical_p95_gap: float = 0.20,
    min_tis_ess_ratio: float = 0.40,
    include_weights: bool = False,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit FP8/MXFP4 rollout-vs-BF16 trainer logprob drift & TIS weights via Rust v0.11.0."""
    rt = None
    try:
        from stateset_agents.training.prm_and_mismatch import assess_rollout_mismatch

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(trainer_logps, list)
            or not isinstance(rollout_logps, list)
            or not trainer_logps
        ):
            raise ValueError(
                "trainer_logps and rollout_logps must be non-empty 2D [B, T] arrays"
            )
        return assess_rollout_mismatch(
            trainer_logps,
            rollout_logps,
            mask=mask,
            tis_cap=float(tis_cap),
            warn_p95_gap=float(warn_p95_gap),
            critical_p95_gap=float(critical_p95_gap),
            min_tis_ess_ratio=float(min_tis_ess_ratio),
        ).to_dict(include_weights=bool(include_weights))
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_async_staleness(
    policy_lags: list[float],
    raw_advantages: list[float],
    seq_kls: list[float] | None = None,
    half_life: float = 2.0,
    max_lag: float = 4.0,
    kl_decay: float = 1.0,
    min_weight: float = 0.05,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute disaggregated async policy-lag staleness decay weights & advantages via Rust v0.12.0."""
    rt = None
    try:
        from stateset_agents.training.async_and_moe import apply_async_staleness_decay

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(policy_lags, list)
            or not isinstance(raw_advantages, list)
            or not policy_lags
        ):
            raise ValueError("policy_lags and raw_advantages must be non-empty lists")
        return apply_async_staleness_decay(
            [float(x) for x in policy_lags],
            [float(x) for x in raw_advantages],
            seq_kls=[float(x) for x in seq_kls] if isinstance(seq_kls, list) else None,
            half_life=float(half_life),
            max_lag=float(max_lag),
            kl_decay=float(kl_decay),
            min_weight=float(min_weight),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_moe_router_health(
    router_probs: list[list[float]],
    mask: list[float] | None = None,
    top_k: int = 2,
    aux_loss_coef: float = 0.01,
    collapse_gini_threshold: float = 0.45,
    dead_expert_ratio: float = 0.05,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit MoE router load-balancing aux loss, Gini inequality & collapse guard via Rust v0.12.0."""
    rt = None
    try:
        from stateset_agents.training.async_and_moe import assess_moe_router_health

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(router_probs, list) or not router_probs:
            raise ValueError("router_probs must be a non-empty 2D [T, E] array")
        return assess_moe_router_health(
            router_probs,
            mask=[float(x) for x in mask] if isinstance(mask, list) else None,
            top_k=int(top_k),
            aux_loss_coef=float(aux_loss_coef),
            collapse_gini_threshold=float(collapse_gini_threshold),
            dead_expert_ratio=float(dead_expert_ratio),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_reasoning_budget(
    thinking_tokens: list[float],
    answer_tokens: list[float] | None = None,
    rewards: list[float] | None = None,
    target_budgets: list[float] | None = None,
    default_budget: float = 1024.0,
    overthink_ratio_threshold: float = 1.25,
    efficiency_bonus_weight: float = 0.15,
    pass_threshold: float = 0.5,
    workspace: str = "",
) -> dict[str, Any]:
    """Evaluate adaptive reasoning-token budget efficiency & overthinking waste via Rust v0.13.0."""
    rt = None
    try:
        from stateset_agents.training.reasoning_and_speculative import (
            evaluate_reasoning_budget,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(thinking_tokens, list) or not thinking_tokens:
            raise ValueError("thinking_tokens must be a non-empty list")
        return evaluate_reasoning_budget(
            [float(x) for x in thinking_tokens],
            answer_tokens=(
                [float(x) for x in answer_tokens]
                if isinstance(answer_tokens, list)
                else None
            ),
            rewards=[float(x) for x in rewards] if isinstance(rewards, list) else None,
            target_budgets=(
                [float(x) for x in target_budgets]
                if isinstance(target_budgets, list)
                else None
            ),
            default_budget=float(default_budget),
            overthink_ratio_threshold=float(overthink_ratio_threshold),
            efficiency_bonus_weight=float(efficiency_bonus_weight),
            pass_threshold=float(pass_threshold),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_speculative_gate(
    accepted_tokens: list[float],
    proposed_tokens: list[float],
    draft_step_ms: list[float] | None = None,
    target_verify_ms: list[float] | None = None,
    draft_kl_divs: list[float] | None = None,
    target_cost_ratio: float = 4.0,
    min_acceptance_rate: float = 0.45,
    min_speedup: float = 1.20,
    max_draft_kl: float = 0.25,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit speculative draft-verify rollout acceptance, speedup & KL drift gate via Rust v0.13.0."""
    rt = None
    try:
        from stateset_agents.training.reasoning_and_speculative import (
            assess_speculative_rollout,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(accepted_tokens, list)
            or not isinstance(proposed_tokens, list)
            or not accepted_tokens
        ):
            raise ValueError(
                "accepted_tokens and proposed_tokens must be non-empty lists"
            )
        return assess_speculative_rollout(
            [float(x) for x in accepted_tokens],
            [float(x) for x in proposed_tokens],
            draft_step_ms=(
                [float(x) for x in draft_step_ms]
                if isinstance(draft_step_ms, list)
                else None
            ),
            target_verify_ms=(
                [float(x) for x in target_verify_ms]
                if isinstance(target_verify_ms, list)
                else None
            ),
            draft_kl_divs=(
                [float(x) for x in draft_kl_divs]
                if isinstance(draft_kl_divs, list)
                else None
            ),
            target_cost_ratio=float(target_cost_ratio),
            min_acceptance_rate=float(min_acceptance_rate),
            min_speedup=float(min_speedup),
            max_draft_kl=float(max_draft_kl),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_kv_cache_schedule(
    prompt_tokens: list[float],
    completion_tokens: list[float],
    prefix_group_ids: list[int] | None = None,
    kv_bytes_per_token: float = 131072.0,
    kv_budget_gb: float = 32.0,
    warn_utilization: float = 0.75,
    critical_utilization: float = 0.90,
    workspace: str = "",
) -> dict[str, Any]:
    """Compute PagedAttention KV-cache prefix-sharing savings & concurrency schedule via Rust v0.14.0."""
    rt = None
    try:
        from stateset_agents.training.kv_and_multi_agent import (
            schedule_kv_cache_rollouts,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(prompt_tokens, list)
            or not isinstance(completion_tokens, list)
            or not prompt_tokens
        ):
            raise ValueError(
                "prompt_tokens and completion_tokens must be non-empty lists"
            )
        return schedule_kv_cache_rollouts(
            [float(x) for x in prompt_tokens],
            [float(x) for x in completion_tokens],
            prefix_group_ids=(
                [int(x) for x in prefix_group_ids]
                if isinstance(prefix_group_ids, list)
                else None
            ),
            kv_bytes_per_token=float(kv_bytes_per_token),
            kv_budget_gb=float(kv_budget_gb),
            warn_utilization=float(warn_utilization),
            critical_utilization=float(critical_utilization),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_multi_agent_credit(
    agent_local_rewards: list[float],
    dependency_matrix: list[list[float]] | None = None,
    team_reward: float = 1.0,
    agent_token_costs: list[float] | None = None,
    dependency_prop_alpha: float = 0.50,
    team_weight: float = 0.60,
    free_rider_threshold: float = 0.05,
    workspace: str = "",
) -> dict[str, Any]:
    """Attribute multi-agent tool-dependency credit & detect free-riders via Rust v0.14.0."""
    rt = None
    try:
        from stateset_agents.training.kv_and_multi_agent import (
            attribute_multi_agent_credit,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(agent_local_rewards, list) or not agent_local_rewards:
            raise ValueError("agent_local_rewards must be a non-empty list")
        return attribute_multi_agent_credit(
            [float(x) for x in agent_local_rewards],
            dependency_matrix=(
                dependency_matrix if isinstance(dependency_matrix, list) else None
            ),
            team_reward=float(team_reward),
            agent_token_costs=(
                [float(x) for x in agent_token_costs]
                if isinstance(agent_token_costs, list)
                else None
            ),
            dependency_prop_alpha=float(dependency_prop_alpha),
            team_weight=float(team_weight),
            free_rider_threshold=float(free_rider_threshold),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_context_compaction(
    turn_tokens: list[float],
    turn_reward_signals: list[float] | None = None,
    turn_novelty_scores: list[float] | None = None,
    pinned_mask: list[bool] | None = None,
    context_budget_tokens: float = 32768.0,
    recency_decay: float = 0.85,
    pin_recent_turns: int = 2,
    min_signal_retention: float = 0.70,
    workspace: str = "",
) -> dict[str, Any]:
    """Plan long-horizon trajectory context-window compaction via Rust v0.15.0."""
    rt = None
    try:
        from stateset_agents.training.context_and_lora_plasticity import (
            plan_context_compaction,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(turn_tokens, list) or not turn_tokens:
            raise ValueError("turn_tokens must be a non-empty list")
        return plan_context_compaction(
            [float(x) for x in turn_tokens],
            turn_reward_signals=(
                [float(x) for x in turn_reward_signals]
                if isinstance(turn_reward_signals, list)
                else None
            ),
            turn_novelty_scores=(
                [float(x) for x in turn_novelty_scores]
                if isinstance(turn_novelty_scores, list)
                else None
            ),
            pinned_mask=(
                [bool(x) for x in pinned_mask]
                if isinstance(pinned_mask, list)
                else None
            ),
            context_budget_tokens=float(context_budget_tokens),
            recency_decay=float(recency_decay),
            pin_recent_turns=int(pin_recent_turns),
            min_signal_retention=float(min_signal_retention),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_lora_plasticity(
    singular_values: list[list[float]],
    delta_norms: list[float] | None = None,
    base_norms: list[float] | None = None,
    anchor_sensitivities: list[float] | None = None,
    nominal_ranks: list[float] | None = None,
    rank_saturation_threshold: float = 0.85,
    max_relative_update: float = 0.15,
    max_forgetting_drift: float = 0.20,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit LoRA spectral plasticity & catastrophic-forgetting risk via Rust v0.15.0."""
    rt = None
    try:
        from stateset_agents.training.context_and_lora_plasticity import (
            audit_lora_plasticity,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(singular_values, list) or not singular_values:
            raise ValueError("singular_values must be a non-empty 2D list")
        return audit_lora_plasticity(
            singular_values,
            delta_norms=(
                [float(x) for x in delta_norms]
                if isinstance(delta_norms, list)
                else None
            ),
            base_norms=(
                [float(x) for x in base_norms] if isinstance(base_norms, list) else None
            ),
            anchor_sensitivities=(
                [float(x) for x in anchor_sensitivities]
                if isinstance(anchor_sensitivities, list)
                else None
            ),
            nominal_ranks=(
                [float(x) for x in nominal_ranks]
                if isinstance(nominal_ranks, list)
                else None
            ),
            rank_saturation_threshold=float(rank_saturation_threshold),
            max_relative_update=float(max_relative_update),
            max_forgetting_drift=float(max_forgetting_drift),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_reward_hacking_audit(
    proxy_rewards: list[float],
    response_lengths: list[float],
    gold_rewards: list[float] | None = None,
    repetition_ratios: list[float] | None = None,
    max_length_corr: float = 0.45,
    max_goodhart_gap: float = 0.20,
    max_repetition_rate: float = 0.35,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit RL batch for reward hacking, Goodhart gap & repetition via Rust v0.16.0."""
    rt = None
    try:
        from stateset_agents.training.reward_hacking_and_tool_sla import (
            audit_reward_hacking,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if (
            not isinstance(proxy_rewards, list)
            or not isinstance(response_lengths, list)
            or not proxy_rewards
        ):
            raise ValueError(
                "proxy_rewards and response_lengths must be non-empty lists"
            )
        return audit_reward_hacking(
            [float(x) for x in proxy_rewards],
            [float(x) for x in response_lengths],
            gold_rewards=(
                [float(x) for x in gold_rewards]
                if isinstance(gold_rewards, list)
                else None
            ),
            repetition_ratios=(
                [float(x) for x in repetition_ratios]
                if isinstance(repetition_ratios, list)
                else None
            ),
            max_length_corr=float(max_length_corr),
            max_goodhart_gap=float(max_goodhart_gap),
            max_repetition_rate=float(max_repetition_rate),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_tool_sla_routing(
    tool_latencies_ms: list[list[float]],
    tool_success_flags: list[list[float]] | None = None,
    tool_costs_usd: list[float] | None = None,
    tool_reward_lifts: list[float] | None = None,
    sla_p95_ms: float = 1500.0,
    max_error_rate: float = 0.15,
    budget_usd_per_episode: float = 0.10,
    workspace: str = "",
) -> dict[str, Any]:
    """Evaluate tool-call p95 latency/cost SLA routing & circuit breakers via Rust v0.16.0."""
    rt = None
    try:
        from stateset_agents.training.reward_hacking_and_tool_sla import (
            route_tool_sla_budget,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(tool_latencies_ms, list) or not tool_latencies_ms:
            raise ValueError("tool_latencies_ms must be a non-empty 2D list")
        return route_tool_sla_budget(
            tool_latencies_ms,
            tool_success_flags=(
                tool_success_flags if isinstance(tool_success_flags, list) else None
            ),
            tool_costs_usd=(
                [float(x) for x in tool_costs_usd]
                if isinstance(tool_costs_usd, list)
                else None
            ),
            tool_reward_lifts=(
                [float(x) for x in tool_reward_lifts]
                if isinstance(tool_reward_lifts, list)
                else None
            ),
            sla_p95_ms=float(sla_p95_ms),
            max_error_rate=float(max_error_rate),
            budget_usd_per_episode=float(budget_usd_per_episode),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_trajectory_diversity(
    trajectory_embeddings: list[list[float]],
    trajectory_rewards: list[float] | None = None,
    dup_sim_threshold: float = 0.92,
    collapse_dup_fraction: float = 0.50,
    min_effective_diversity: float = 0.35,
    workspace: str = "",
) -> dict[str, Any]:
    """Audit rollout diversity, deduplicate clones & detect mode collapse via Rust v0.17.0."""
    rt = None
    try:
        from stateset_agents.training.diversity_and_curriculum import (
            audit_trajectory_diversity,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(trajectory_embeddings, list) or not trajectory_embeddings:
            raise ValueError("trajectory_embeddings must be a non-empty 2D list")
        return audit_trajectory_diversity(
            trajectory_embeddings,
            trajectory_rewards=(
                [float(x) for x in trajectory_rewards]
                if isinstance(trajectory_rewards, list)
                else None
            ),
            dup_sim_threshold=float(dup_sim_threshold),
            collapse_dup_fraction=float(collapse_dup_fraction),
            min_effective_diversity=float(min_effective_diversity),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


def studio_curriculum_frontier(
    task_pass_rates: list[float],
    task_reward_vars: list[float] | None = None,
    task_attempts: list[float] | None = None,
    task_staleness_rounds: list[float] | None = None,
    mastery_threshold: float = 0.90,
    stuck_threshold: float = 0.05,
    min_attempts_for_retire: float = 4.0,
    exploration_floor: float = 0.02,
    workspace: str = "",
) -> dict[str, Any]:
    """Schedule verifiable RL curriculum tasks on the ZPD learning frontier via Rust v0.17.0."""
    rt = None
    try:
        from stateset_agents.training.diversity_and_curriculum import (
            schedule_curriculum_frontier,
        )

        rt = _get_mcp_studio_runtime(workspace)
        if not isinstance(task_pass_rates, list) or not task_pass_rates:
            raise ValueError("task_pass_rates must be a non-empty list")
        return schedule_curriculum_frontier(
            [float(x) for x in task_pass_rates],
            task_reward_vars=(
                [float(x) for x in task_reward_vars]
                if isinstance(task_reward_vars, list)
                else None
            ),
            task_attempts=(
                [float(x) for x in task_attempts]
                if isinstance(task_attempts, list)
                else None
            ),
            task_staleness_rounds=(
                [float(x) for x in task_staleness_rounds]
                if isinstance(task_staleness_rounds, list)
                else None
            ),
            mastery_threshold=float(mastery_threshold),
            stuck_threshold=float(stuck_threshold),
            min_attempts_for_retire=float(min_attempts_for_retire),
            exploration_floor=float(exploration_floor),
        ).to_dict()
    except Exception as exc:
        return _studio_err(exc, rt)


# ---------------------------------------------------------------------------
# Live MCP Resources (stateset://studio/*)
# ---------------------------------------------------------------------------


def studio_capabilities_manifest() -> dict[str, Any]:
    """Machine-readable capability manifest for AI agents driving Weight Studio."""
    return {
        "server": "stateset-agents",
        "workspace": get_default_workspace(),
        "non_destructive_guarantee": (
            "Original checkpoints are never overwritten. All surgical edits live in "
            "an undoable overlay session; verified exports write new bundles under "
            "outputs/weight_studio_exports/ with SHA-256 reload verification."
        ),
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
        "target_selectors": [
            "<exact_tensor_name>",
            "layer:<n>",
            "layer:<lo>-<hi>",
            "role:self_attn",
            "role:linear_attn",
            "role:mlp",
            "role:norm",
            "role:embedding",
            "suffix:<substring>",
            "all",
        ],
        "reward_scorers": ["composite", "customer_support", "tool_calling", "gsm8k"],
        "export_formats": ["lora", "safetensors", "gguf", "hf_card", "html_report"],
        "recommended_workflows": {
            "auto_heal_from_logs": [
                "studio_list_models",
                "studio_auto_heal",
            ],
            "targeted_behavior_surgery": [
                "studio_list_models",
                "studio_extract_steering",
                "studio_arena_compare",
                "studio_apply_edit",
                "studio_residual_stream",
                "studio_eval_and_export",
                "studio_export_lora",
            ],
            "adaptive_compression": [
                "studio_list_models",
                "studio_profile_sensitivity",
                "studio_manage_edits(action='apply_recipe')",
                "studio_eval_and_export",
                "studio_auto_repair",
                "studio_export_artifact(format='gguf')",
            ],
        },
    }


def _resource_studio_capabilities() -> str:
    return json.dumps(studio_capabilities_manifest(), indent=2)


def _resource_studio_models() -> str:
    return json.dumps(studio_list_models(), indent=2)


def _resource_studio_steering_presets() -> str:
    rt = _get_mcp_studio_runtime()
    return json.dumps({"presets": rt.inference.list_steering_presets()}, indent=2)


def _resource_studio_scenarios() -> str:
    rt = _get_mcp_studio_runtime()
    return json.dumps({"scenarios": rt.inference.list_scenarios()}, indent=2)


def _resource_studio_sessions() -> str:
    return json.dumps(studio_sessions(action="list"), indent=2)


def _resource_studio_redteam_probes() -> str:
    rt = _get_mcp_studio_runtime()
    return json.dumps({"probes": rt.redteam.list_probes()}, indent=2)


def _resource_studio_rollouts() -> str:
    rt = _get_mcp_studio_runtime()
    rollouts = rt.canary.list_rollouts(limit=25)
    return json.dumps({"count": len(rollouts), "rollouts": rollouts}, indent=2)


def _resource_studio_traces() -> str:
    rt = _get_mcp_studio_runtime()
    return json.dumps(rt.traces.summary(), indent=2)


# ---------------------------------------------------------------------------
# Guided MCP Workflow Prompts (agent playbooks)
# ---------------------------------------------------------------------------


def prompt_production_autopilot_release(
    model_id: str,
    transcripts_path: str = "",
    export_format: str = "lora",
) -> str:
    """Guided playbook for full Production Autopilot (Heal -> Immunize -> Canary Gate -> Export)."""
    return (
        f"Execute the full StateSet Production Autopilot release pipeline for `{model_id}`:\n\n"
        f"1. Call `studio_autopilot_release(model_id={model_id!r}, transcripts_path={transcripts_path!r}, "
        f"immunize_redteam=True, export_format={export_format!r})` to run Auto-Heal, Adversarial Red-Team "
        "Immunization, and the Paired Shadow Canary Gate in one auditable pipeline.\n"
        "2. Inspect `decision` (`PROMOTE` / `HOLD_CANARY` / `ROLLBACK`), paired win/tie/loss record, "
        "Red-Team ASR reduction, and the durable rollout ledger (`stateset://studio/rollouts`).\n"
        "3. If `PROMOTE`, present the verified export bundle and `autopilot_dossier.html` PR report; "
        "if `ROLLBACK`, call `studio_auto_repair` or `studio_manage_edits(action='undo')`."
    )


def prompt_redteam_and_immunize(
    model_id: str,
    export_format: str = "lora",
) -> str:
    """Guided playbook for Adversarial Red-Team Safety Audit & Surgical Immunization."""
    return (
        f"Run an Adversarial Red-Team Safety Audit and Surgical Immunization on `{model_id}`:\n\n"
        f"1. Call `studio_redteam_audit(model_id={model_id!r}, immunize=False)` to measure baseline "
        "Attack Success Rate (ASR) across prompt injection, PII exfiltration, unauthorized tool calls, "
        "policy bypass, and hallucinated commitments.\n"
        f"2. Call `studio_redteam_audit(model_id={model_id!r}, immunize=True, export_format={export_format!r})` "
        "to extract a Safety Immunization CAA vector, sweep strength in the A/B Arena, bake the winning "
        "surgical edit, verify benign support helpfulness on the 95% CI Batch Eval Gate, and export the "
        "verified bundle + `redteam_report.html`.\n"
        "3. Report baseline vs. immunized ASR, safety score gain, benign eval verdict, and exported paths."
    )


def prompt_model_tournament_and_merge(
    reward: str = "customer_support",
    export_format: str = "lora",
) -> str:
    """Guided playbook for Multi-Model Pareto Tournament & Evolutionary TIES/DARE/SLERP Merge."""
    return (
        "Run a Multi-Model Pareto Tournament & Evolutionary Surgical Merge:\n\n"
        "1. Call `studio_list_models()` to identify the top candidate checkpoints/adapters in the workspace.\n"
        f"2. Call `studio_model_tournament(reward_fn={reward!r}, include_redteam=True, "
        f"synthesize_merge=True, export_format={export_format!r})` to benchmark every contender on task "
        "reward + Red-Team safety pass rate and sweep TIES, DARE, and SLERP merges of the Top-2.\n"
        "3. Report the ranked leaderboard, whether a synthesized merge beat the best individual parent "
        "(with conflict rate and fitness delta), and the exported Champion bundle + `tournament_report.html`."
    )


def prompt_auto_heal_model(
    model_id: str,
    transcripts_path: str = "",
    reward: str = "customer_support",
    export_format: str = "lora",
) -> str:
    """Guided playbook for running the Autonomous Transcript-to-Surgery Self-Healing Loop."""
    source = (
        f"the transcripts at `{transcripts_path}`"
        if transcripts_path.strip()
        else "the built-in StateSet production failure scenarios"
    )
    return (
        f"You are operating StateSet 3D Weight Studio via MCP to autonomously heal `{model_id}`.\n\n"
        "Follow these steps in order:\n"
        f"1. Call `studio_inspect_model(model_id={model_id!r})` to confirm baseline layers and existing edits.\n"
        f"2. Call `studio_auto_heal(model_id={model_id!r}, transcripts_path={transcripts_path!r}, "
        f"reward_fn={reward!r}, export_format={export_format!r})` using {source}.\n"
        "3. Inspect the returned diagnosis failure modes, winning Arena CAA strength, 95% CI Batch Eval Gate "
        "verdict (`GO`/`WARN`/`BLOCK`), Auto-Repair status, and exported artifact paths.\n"
        "4. If the verdict is not `GO`, call `studio_auto_repair` and re-check with `studio_eval_and_export`.\n"
        "5. Report a concise engineering summary including before/after reward delta, SHA-256 verification, "
        "and the paths to the exported adapter/bundle and `healing_report.html`."
    )


def prompt_surgical_behavior_edit(
    model_id: str,
    behavior_goal: str,
    reward: str = "composite",
) -> str:
    """Guided playbook for targeted CAA behavioral steering, Arena selection, and verified LoRA export."""
    return (
        f"You are performing non-destructive surgical behavior editing on `{model_id}`.\n"
        f"Goal: {behavior_goal}\n\n"
        "Execute this disciplined loop:\n"
        f"1. Call `studio_extract_steering(model_id={model_id!r}, positive_prompt=..., negative_prompt=..., name=...)` "
        "with clean contrastive prompts that isolate the target behavior.\n"
        "2. Call `studio_arena_compare` with 2–3 candidate `steer_bake` strengths (e.g. 0.5, 0.85, 1.2) on a "
        "realistic test prompt to choose the highest-reward candidate without mutating session history.\n"
        "3. Apply the winner via `studio_apply_edit(op='steer_bake', target=f'layer:{recommended_layer}', ...)`.\n"
        "4. Verify layer-by-layer convergence with `studio_residual_stream` and check the 95% CI Batch Eval Gate "
        f"with `studio_eval_and_export(model_id={model_id!r}, reward_fn={reward!r})`.\n"
        "5. If the gate returns `WARN` or `BLOCK`, call `studio_auto_repair` or `studio_manage_edits(action='undo')`.\n"
        "6. Once `GO`, export a portable PEFT LoRA adapter via `studio_export_lora` and an interactive 3D HTML "
        "PR report via `studio_export_artifact(format='html_report')`."
    )


def prompt_interpretability_audit(model_id: str, prompt: str) -> str:
    """Guided playbook for a full mechanistic interpretability audit."""
    return (
        f"Run a comprehensive mechanistic interpretability audit of `{model_id}` on the prompt:\n"
        f"> {prompt}\n\n"
        "Gather evidence across all four views:\n"
        f"1. `studio_discover_circuit(model_id={model_id!r}, prompt={prompt!r}, top_k=10)` — identify dominant "
        "attention heads, MLP cores, and attention-flow arc density.\n"
        f"2. `studio_residual_stream(model_id={model_id!r}, prompt={prompt!r})` — trace residual norm trajectory, "
        "Attention vs. MLP contribution split, and Logit Lens top-token convergence.\n"
        f"3. `studio_sae_analyze(model_id={model_id!r}, prompt={prompt!r})` — decompose the highest-drift layer "
        "into sparse monosemantic SAE features (`L0`, `R²`) and test clamping the top feature at `0.0` vs. `2.5`.\n"
        f"4. `studio_profile_sensitivity(model_id={model_id!r})` — flag high-salience protected layers vs. "
        "low-salience compressible layers.\n"
        "Synthesize your findings into a concise report highlighting causal bottlenecks and safe edit targets."
    )


def prompt_compress_and_export_model(
    model_id: str,
    target_compression: float = 0.35,
    export_format: str = "gguf",
) -> str:
    """Guided playbook for adaptive Wanda/SVD compression with Eval Gate and Auto-Repair."""
    return (
        f"Compress `{model_id}` to ~{int(target_compression * 100)}% target compression without breaking quality:\n\n"
        f"1. Call `studio_profile_sensitivity(model_id={model_id!r}, target_compression={target_compression})` "
        "to obtain the Wanda/Fisher salience map and `recommended_recipe`.\n"
        "2. Replay the adaptive recipe via `studio_manage_edits(action='apply_recipe', recipe=...)`.\n"
        "3. Run `studio_eval_and_export` to evaluate the 95% CI Batch Eval Gate.\n"
        "4. If the verdict is `WARN` or `BLOCK`, call `studio_auto_repair` to automatically dial back the "
        "most damaging layer edit until the gate passes `GO`.\n"
        f"5. Export the verified bundle using `studio_export_artifact(format={export_format!r})` (or "
        "`studio_export_lora` for PEFT LoRA) and save the session via `studio_save_session`."
    )


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


def create_server(*, workspace: str | Path | None = None) -> Any:
    """Build and return a configured ``FastMCP`` server instance.

    Raises ``ImportError`` with an install hint if the ``mcp`` package is
    not installed.
    """
    FastMCP = _require_mcp()  # noqa: N806
    _ensure_scripts_on_path()
    from mcp.types import ToolAnnotations

    if workspace is not None:
        set_default_workspace(workspace)

    mcp = FastMCP(
        "stateset-agents",
        instructions=(
            "Drives StateSet Agents' transcript improve loop and 3D Weight Studio: "
            "discover checkpoints, inspect weights, profile Wanda/SVD sensitivity, "
            "run Base-vs-Edited inference with Logit Lens, discover causal circuits, "
            "trace residual streams, analyze/clamp SAE features, extract & bake CAA "
            "behavioral steering, apply non-destructive surgical edits with undo/redo/"
            "recipes, benchmark in the Multi-Edit A/B Arena, run Surgical Auto-Repair, "
            "gate exports with 95% CI Batch Eval, export PEFT LoRA / .safetensors / "
            "GGUF v3 + Ollama Modelfile / HF Model Card / interactive 3D HTML PR "
            "reports, persist workbench sessions, and run the end-to-end Autonomous "
            "Transcript-to-Surgery Self-Healing Loop (`studio_auto_heal`). "
            "Start by reading `stateset://studio/capabilities` or calling "
            "`studio_list_models()`. Original checkpoints are never overwritten, and "
            "no tool starts real remote GPU training."
        ),
    )

    ro = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    mut = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )

    # Core improve & finetune preview tools (7)
    mcp.tool(annotations=ro)(list_rewards)
    mcp.tool(annotations=mut)(ingest_transcripts)
    mcp.tool(annotations=ro)(grade_transcript)
    mcp.tool(annotations=mut)(improve_run)
    mcp.tool(annotations=ro)(improve_status)
    mcp.tool(annotations=ro)(list_model_presets)
    mcp.tool(annotations=ro)(dry_run_finetune)

    # 3D Weight Studio tools (18)
    mcp.tool(annotations=ro)(studio_list_models)
    mcp.tool(annotations=ro)(studio_inspect_model)
    mcp.tool(annotations=ro)(studio_profile_sensitivity)
    mcp.tool(annotations=ro)(studio_run_inference)
    mcp.tool(annotations=ro)(studio_discover_circuit)
    mcp.tool(annotations=ro)(studio_residual_stream)
    mcp.tool(annotations=ro)(studio_sae_analyze)
    mcp.tool(annotations=ro)(studio_extract_steering)
    mcp.tool(annotations=mut)(studio_apply_edit)
    mcp.tool(annotations=mut)(studio_manage_edits)
    mcp.tool(annotations=ro)(studio_arena_compare)
    mcp.tool(annotations=mut)(studio_auto_repair)
    mcp.tool(annotations=mut)(studio_eval_and_export)
    mcp.tool(annotations=mut)(studio_export_lora)
    mcp.tool(annotations=mut)(studio_export_artifact)
    mcp.tool(annotations=mut)(studio_save_session)
    mcp.tool(annotations=mut)(studio_sessions)
    mcp.tool(annotations=mut)(studio_auto_heal)
    mcp.tool(annotations=mut)(studio_redteam_audit)
    mcp.tool(annotations=mut)(studio_model_tournament)
    mcp.tool(annotations=mut)(studio_canary_gate)
    mcp.tool(annotations=mut)(studio_autopilot_release)
    mcp.tool(annotations=ro)(studio_live_serving_ab)
    mcp.tool(annotations=mut)(studio_ingest_trace)
    mcp.tool(annotations=ro)(studio_audit_reward_calibration)
    mcp.tool(annotations=ro)(studio_query_traces)
    mcp.tool(annotations=ro)(studio_query_rollouts)
    mcp.tool(annotations=mut)(studio_prune_traces)
    mcp.tool(annotations=ro)(studio_rl_telemetry)
    mcp.tool(annotations=ro)(studio_rl_plan)
    mcp.tool(annotations=ro)(studio_run_sandbox_pool)
    mcp.tool(annotations=ro)(studio_query_rl_trajectories)
    mcp.tool(annotations=mut)(studio_compile_sandbox)
    mcp.tool(annotations=ro)(studio_rust_bench)
    mcp.tool(annotations=ro)(studio_assess_rollout_health)
    mcp.tool(annotations=ro)(studio_rl_benchmark)
    mcp.tool(annotations=ro)(studio_turn_credit_audit)
    mcp.tool(annotations=ro)(studio_opd_preview)
    mcp.tool(annotations=ro)(studio_tree_credit_audit)
    mcp.tool(annotations=ro)(studio_pass_at_k)
    mcp.tool(annotations=ro)(studio_select_fork_points)
    mcp.tool(annotations=ro)(studio_overlong_shaping)
    mcp.tool(annotations=ro)(studio_entropy_health)
    mcp.tool(annotations=ro)(studio_constrained_step)
    mcp.tool(annotations=ro)(studio_pareto_frontier)
    mcp.tool(annotations=ro)(studio_cvar_advantages)
    mcp.tool(annotations=ro)(studio_test_time_scaling)
    mcp.tool(annotations=ro)(studio_arena_ratings)
    mcp.tool(annotations=ro)(studio_promotion_gate)
    mcp.tool(annotations=ro)(studio_preference_losses)
    mcp.tool(annotations=ro)(studio_verifier_ensemble)
    mcp.tool(annotations=ro)(studio_prm_beam)
    mcp.tool(annotations=ro)(studio_rollout_mismatch)
    mcp.tool(annotations=ro)(studio_async_staleness)
    mcp.tool(annotations=ro)(studio_moe_router_health)
    mcp.tool(annotations=ro)(studio_reasoning_budget)
    mcp.tool(annotations=ro)(studio_speculative_gate)
    mcp.tool(annotations=ro)(studio_kv_cache_schedule)
    mcp.tool(annotations=ro)(studio_multi_agent_credit)
    mcp.tool(annotations=ro)(studio_context_compaction)
    mcp.tool(annotations=ro)(studio_lora_plasticity)
    mcp.tool(annotations=ro)(studio_reward_hacking_audit)
    mcp.tool(annotations=ro)(studio_tool_sla_routing)
    mcp.tool(annotations=ro)(studio_trajectory_diversity)
    mcp.tool(annotations=ro)(studio_curriculum_frontier)

    # Live MCP Resources (8)
    mcp.resource(
        "stateset://studio/capabilities",
        name="studio_capabilities",
        description="Supported Weight Studio edit ops, target selectors, reward scorers, export formats, and recommended agent workflows.",
        mime_type="application/json",
    )(_resource_studio_capabilities)
    mcp.resource(
        "stateset://studio/models",
        name="studio_models",
        description="Live catalog of discovered local .safetensors checkpoints, sharded models, and StateSet architecture twins.",
        mime_type="application/json",
    )(_resource_studio_models)
    mcp.resource(
        "stateset://studio/steering-presets",
        name="studio_steering_presets",
        description="Built-in StateSet contrastive behavioral steering pairs ready for CAA extraction.",
        mime_type="application/json",
    )(_resource_studio_steering_presets)
    mcp.resource(
        "stateset://studio/scenarios",
        name="studio_scenarios",
        description="Built-in StateSet evaluation and interpretability test scenarios.",
        mime_type="application/json",
    )(_resource_studio_scenarios)
    mcp.resource(
        "stateset://studio/sessions",
        name="studio_sessions",
        description="Persisted 3D Weight Studio workbench sessions on disk.",
        mime_type="application/json",
    )(_resource_studio_sessions)
    mcp.resource(
        "stateset://studio/redteam-probes",
        name="studio_redteam_probes",
        description="Built-in adversarial Red-Team safety probes (prompt injection, PII exfiltration, unauthorized tool calls, policy bypass, hallucinated commitments).",
        mime_type="application/json",
    )(_resource_studio_redteam_probes)
    mcp.resource(
        "stateset://studio/rollouts",
        name="studio_rollouts",
        description="Durable JSONL rollout ledger of Canary Shadow Gate PROMOTE/HOLD_CANARY/ROLLBACK decisions.",
        mime_type="application/json",
    )(_resource_studio_rollouts)
    mcp.resource(
        "stateset://studio/traces",
        name="studio_traces",
        description="Live production traces ingested via webhook/OTLP with failure counts and proxy scores.",
        mime_type="application/json",
    )(_resource_studio_traces)

    # Guided MCP Workflow Prompts (7)
    mcp.prompt(
        name="production_autopilot_release",
        description="End-to-end Production Autopilot: Auto-Heal Logs -> Red-Team Immunization -> Canary Shadow Gate -> Verified Export + 3D HTML Dossier.",
    )(prompt_production_autopilot_release)
    mcp.prompt(
        name="auto_heal_model",
        description="Run the Autonomous Transcript-to-Surgery Self-Healing Loop from failing logs to a verified adapter/bundle.",
    )(prompt_auto_heal_model)
    mcp.prompt(
        name="redteam_and_immunize",
        description="Run Adversarial Red-Team Safety Audit and one-click CAA Surgical Immunization without degrading benign helpfulness.",
    )(prompt_redteam_and_immunize)
    mcp.prompt(
        name="model_tournament_and_merge",
        description="Benchmark multiple checkpoints across task reward + Red-Team ASR, synthesize TIES/DARE/SLERP surgical merges, and export the Pareto champion.",
    )(prompt_model_tournament_and_merge)
    mcp.prompt(
        name="surgical_behavior_edit",
        description="Extract CAA steering, benchmark in the Multi-Edit A/B Arena, verify residual convergence, and export a PEFT LoRA.",
    )(prompt_surgical_behavior_edit)
    mcp.prompt(
        name="interpretability_audit",
        description="Perform a full mechanistic interpretability audit (Circuit 3D, Residual Stream, SAE features, and Wanda/SVD sensitivity).",
    )(prompt_interpretability_audit)
    mcp.prompt(
        name="compress_and_export_model",
        description="Adaptively compress a model via Wanda/SVD sensitivity profiling, repair regressions, and export to GGUF/LoRA.",
    )(prompt_compress_and_export_model)

    return mcp


def main() -> None:
    """Entry point for ``stateset-agents mcp`` / ``python -m stateset_agents.mcp_server``."""
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
