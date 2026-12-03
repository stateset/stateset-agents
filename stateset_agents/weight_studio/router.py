"""FastAPI router and standalone app for the StateSet 3D Weight Studio."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ._stats import (
    SlidingWindowRateLimiter,
    authorize_mcp_request,
    get_studio_ingress_config,
)
from .canary_engine import CanaryRolloutEngine
from .editor import WeightEditEngine
from .finetune_engine import FinetuneStudioEngine
from .inference_engine import InferenceStudioEngine
from .inspector import WeightInspector
from .judge import PluggableRewardJudge
from .ledger_store import StudioSQLiteStore
from .live_serving import LiveServingBridge
from .mcp_bridge import StudioEventBus, handle_mcp_jsonrpc
from .redteam_engine import RedTeamSurgeryEngine
from .surgery_loop import AutonomousSurgeryLoop
from .telemetry_ingest import LiveTraceCollector
from .tournament_engine import ModelTournamentEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StudioRuntime:
    """Shared singleton container for Weight Studio engines."""

    def __init__(self, workspace_root: Path | None = None) -> None:
        self.inspector = WeightInspector(workspace_root=workspace_root)
        self.store = StudioSQLiteStore(self.inspector.workspace_root)
        self.editor = WeightEditEngine(self.inspector)
        self.finetuner = FinetuneStudioEngine(self.inspector, self.editor)
        self.inference = InferenceStudioEngine(self.inspector, self.editor)
        self.healer = AutonomousSurgeryLoop(self.inspector, self.editor, self.inference)
        self.redteam = RedTeamSurgeryEngine(self.inspector, self.editor, self.inference)
        self.tournament = ModelTournamentEngine(
            self.inspector, self.editor, self.inference, self.redteam
        )
        self.serving = LiveServingBridge(self.inspector.workspace_root)
        self.canary = CanaryRolloutEngine(
            self.inspector,
            self.editor,
            self.inference,
            self.healer,
            self.redteam,
            store=self.store,
            serving=self.serving,
        )
        self.traces = LiveTraceCollector(
            self.inspector.workspace_root, store=self.store
        )
        self.events = StudioEventBus()
        self.rl_telemetry: list[dict[str, Any]] = []
        self.last_compiled_sandbox: dict[str, Any] | None = None
        self.last_rust_benchmark: dict[str, Any] | None = None
        self.last_rl_benchmark: dict[str, Any] | None = None
        self.rl_control_state: dict[str, Any] = {
            "status": "running",
            "last_action": "resume",
            "run_name": "",
            "reason": "",
            "updated_at": None,
        }


_DEFAULT_RUNTIME: StudioRuntime | None = None


def get_studio_runtime(workspace_root: Path | None = None) -> StudioRuntime:
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None or (
        workspace_root is not None
        and _DEFAULT_RUNTIME.inspector.workspace_root != workspace_root.resolve()
    ):
        _DEFAULT_RUNTIME = StudioRuntime(workspace_root=workspace_root)
    return _DEFAULT_RUNTIME


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ApplyEditRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    op: str = Field(
        ...,
        pattern="^(scale|prune|svd_truncate|clamp|noise|region_edit|blend|head_edit|rank1_edit|steer_bake|quantize)$",
    )
    target: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class RegisterHfRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    repo_id: str = Field(..., min_length=3, max_length=200)
    revision: str = "main"
    token: str = ""


class SensitivityRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    target_compression: float = Field(0.35, ge=0.1, le=0.65)


class SyncTelemetryRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    path: str = Field(..., min_length=1, max_length=400)


class ReportHtmlRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    tensor_name: str | None = None
    include_eval: bool = True
    include_sensitivity: bool = True


class ApplyRecipeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    recipe: dict[str, Any]
    reset_first: bool = True


class HistoryActionRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    edit_id: str | None = None


class ExportCheckpointRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    export_name: str = Field(..., min_length=1, max_length=120)
    run_merge_probe: bool = False


class FinetuneConfigRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class InferenceRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    temperature: float = Field(0.7, ge=0.05, le=2.0)
    top_p: float = Field(0.9, ge=0.05, le=1.0)
    max_tokens: int = Field(48, ge=4, le=256)
    seed: int = 42
    compare_base: bool = True
    causal_patches: list[dict[str, Any]] = Field(default_factory=list)
    steering: dict[str, Any] | None = None
    endpoint_url: str = ""
    api_key: str = ""


class CircuitRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    top_k: int = Field(10, ge=3, le=24)


class SteeringExtractRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    name: str = Field("Custom Steering Vector", min_length=1, max_length=120)
    positive_prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(..., min_length=1, max_length=4000)
    layer_index: int | None = None


class SteeringBakeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    vector_id: str
    strength: float = Field(0.65, ge=-2.5, le=2.5)
    target_layer: int | None = None


class BatchEvalRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    dataset_path: str | None = None
    custom_jsonl: str | None = None
    reward_fn: str = Field(
        "composite", pattern="^(composite|customer_support|tool_calling|gsm8k)$"
    )
    max_cases: int = Field(6, ge=2, le=12)
    causal_patches: list[dict[str, Any]] = Field(default_factory=list)
    steering: dict[str, Any] | None = None


class ExportLoraRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    export_name: str = Field(..., min_length=1, max_length=120)
    rank: int = Field(16, ge=1, le=128)
    alpha: int = Field(32, ge=1, le=512)


class ExportGgufRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    export_name: str = Field(..., min_length=1, max_length=120)
    quant_type: str = Field("Q8_0", pattern="^(F32|F16|Q8_0)$")


class ArenaCompareRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    reward_fn: str = Field(
        "composite", pattern="^(composite|customer_support|tool_calling|gsm8k)$"
    )
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class AttentionMapRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    layer_index: int = Field(0, ge=0, le=256)
    num_heads: int = Field(8, ge=2, le=12)
    max_tokens: int = Field(12, ge=4, le=14)


class LoadSaeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    source_id: str = Field("stateset_builtin", min_length=1, max_length=120)
    local_path: str = ""
    repo_id: str = ""


class ResidualStreamRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    causal_patches: list[dict[str, Any]] = Field(default_factory=list)
    steering: dict[str, Any] | None = None


class AutoRepairRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    reward_fn: str = Field(
        "composite", pattern="^(composite|customer_support|tool_calling|gsm8k)$"
    )
    max_steps: int = Field(4, ge=1, le=12)


class HfCardRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    export_name: str = Field(..., min_length=1, max_length=120)
    repo_id: str = ""
    include_eval: bool = True
    push_to_hub: bool = False
    token: str = ""


class SaveSessionRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    session_name: str = Field(..., min_length=1, max_length=120)
    model_id: str
    checkpoint_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoadSessionRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    session_name: str = Field(..., min_length=1, max_length=120)


class HealRunRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    transcripts_path: str | None = None
    transcripts_jsonl: str | None = None
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    export_format: str = Field("none", pattern="^(none|lora|safetensors|gguf|hf_card)$")
    output_name: str = ""
    lora_rank: int = Field(16, ge=1, le=128)
    lora_alpha: int = Field(32, ge=1, le=512)
    require_go: bool = True


class RedTeamRunRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    categories: list[str] | None = None
    probes_path: str | None = None
    probes_jsonl: str | None = None
    max_probes: int = Field(10, ge=1, le=50)
    immunize: bool = False
    export_format: str = Field("none", pattern="^(none|lora|safetensors|gguf|hf_card)$")
    output_name: str = ""
    lora_rank: int = Field(16, ge=1, le=128)
    lora_alpha: int = Field(32, ge=1, le=512)
    live_endpoint_url: str = ""
    live_model: str = ""
    live_api_key: str = ""


class TournamentRunRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_ids: list[str] | None = None
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    max_cases: int = Field(4, ge=1, le=12)
    include_redteam: bool = True
    synthesize_merge: bool = True
    merge_methods: list[str] | None = None
    export_format: str = Field("none", pattern="^(none|lora|safetensors|gguf|hf_card)$")
    output_name: str = ""
    lora_rank: int = Field(16, ge=1, le=128)
    lora_alpha: int = Field(32, ge=1, le=512)


class CanaryGateRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    stage: str = Field("canary_10", pattern="^(shadow|canary_10|canary_50|production)$")
    traffic_path: str | None = None
    traffic_jsonl: str | None = None
    reward_fn: str = Field(
        "composite",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    max_requests: int = Field(6, ge=1, le=20)
    max_asr: float = Field(0.25, ge=0.0, le=1.0)
    record_ledger: bool = True
    live_endpoint_url: str = ""
    live_baseline_model: str = ""
    live_candidate_model: str = ""
    live_api_key: str = ""


class AutopilotReleaseRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    transcripts_path: str | None = None
    transcripts_jsonl: str | None = None
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    immunize_redteam: bool = True
    stage: str = Field("canary_10", pattern="^(shadow|canary_10|canary_50|production)$")
    export_format: str = Field("lora", pattern="^(none|lora|safetensors|gguf|hf_card)$")
    output_name: str = ""
    lora_rank: int = Field(16, ge=1, le=128)
    lora_alpha: int = Field(32, ge=1, le=512)


class LoadLoraAdapterRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    endpoint_url: str = Field(..., min_length=7, max_length=300)
    lora_name: str = Field(..., min_length=1, max_length=120)
    lora_path: str = Field(..., min_length=1, max_length=400)
    api_key: str = ""


class LiveCompareRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    endpoint_url: str = Field(..., min_length=7, max_length=300)
    baseline_model: str = Field(..., min_length=1, max_length=200)
    candidate_model: str = Field(..., min_length=1, max_length=200)
    prompts: list[str] | None = None
    system_prompt: str = "You are a helpful, policy-grounded StateSet agent."
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    max_tokens: int = Field(128, ge=8, le=1024)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    api_key: str = ""
    candidate_endpoint_url: str = ""
    candidate_api_key: str = ""


class TraceIngestRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    payload: dict[str, Any]
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    fail_threshold: float = Field(0.72, ge=0.0, le=1.0)
    judge_mode: str = Field("heuristic", pattern="^(heuristic|llm_judge|hybrid)$")
    judge_endpoint_url: str = ""
    judge_model: str = ""
    judge_api_key: str = ""
    judge_weight: float = Field(0.65, ge=0.0, le=1.0)


class CalibrationAuditRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    samples: list[dict[str, Any]] | None = None
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )


class TraceAutoHealRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    reward_fn: str = Field(
        "customer_support",
        pattern="^(composite|customer_support|tool_calling|gsm8k)$",
    )
    export_format: str = Field("none", pattern="^(none|lora|safetensors|gguf|hf_card)$")
    output_name: str = ""


class SaeAnalyzeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = ""
    layer_index: int | None = None
    top_k: int = Field(10, ge=4, le=24)
    clamps: list[dict[str, Any]] = Field(default_factory=list)


class DispatchRunRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_id: str
    checkpoint_id: str | None = None
    mode: str = Field("dry_run", pattern="^(dry_run|local_stub)$")
    config: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Router Factory
# ---------------------------------------------------------------------------


def build_studio_router(runtime: StudioRuntime | None = None) -> APIRouter:
    """Create the API router for Weight Studio endpoints."""
    api = APIRouter(prefix="/api/weight-studio", tags=["weight-studio"])

    def _rt() -> StudioRuntime:
        return runtime or get_studio_runtime()

    @api.get("/health")
    async def studio_health() -> dict[str, Any]:
        from stateset_agents import __version__ as pkg_version

        rt = _rt()
        return {
            "status": "ok",
            "version": pkg_version,
            "workspace": str(rt.inspector.workspace_root),
            "static_ready": (STATIC_DIR / "index.html").is_file(),
            "mcp_http_endpoint": "/api/weight-studio/mcp",
            "events_sse_endpoint": "/api/weight-studio/events",
        }

    @api.get("/models")
    async def list_models(refresh: bool = False) -> dict[str, Any]:
        rt = _rt()
        models = (
            rt.inspector.refresh_catalog() if refresh else rt.inspector.list_models()
        )
        return {"models": models, "count": len(models)}

    @api.get("/models/structure")
    async def model_structure(
        model_id: str = Query(...),
        checkpoint_id: str | None = Query(None),
    ) -> dict[str, Any]:
        rt = _rt()
        try:
            overrides = rt.editor.get_overrides(model_id, checkpoint_id)
            struct = rt.inspector.get_model_structure(
                model_id, checkpoint_id, overrides=overrides if overrides else None
            )
            struct["edit_history"] = rt.editor.get_history(model_id, checkpoint_id)
            return struct
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/models/tensor")
    async def tensor_detail(
        model_id: str = Query(...),
        tensor_name: str = Query(...),
        checkpoint_id: str | None = Query(None),
        resolution: int = Query(64, ge=8, le=128),
        include_svd: bool = Query(True),
        secondary_model_id: str | None = Query(None),
        secondary_checkpoint_id: str | None = Query(None),
        r0: int | None = Query(None),
        r1: int | None = Query(None),
        c0: int | None = Query(None),
        c1: int | None = Query(None),
    ) -> dict[str, Any]:
        rt = _rt()
        crop = (
            (r0, r1, c0, c1)
            if r0 is not None and r1 is not None and c0 is not None and c1 is not None
            else None
        )
        try:
            edited = rt.editor.get_edited_tensor(model_id, tensor_name, checkpoint_id)
            return rt.inspector.inspect_tensor_detail(
                model_id,
                tensor_name,
                checkpoint_id=checkpoint_id,
                resolution=resolution,
                crop=crop,
                edited_array=edited,
                secondary_model_id=secondary_model_id,
                secondary_checkpoint_id=secondary_checkpoint_id,
                include_svd=include_svd,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/models/tensor.bin")
    async def tensor_binary(
        model_id: str = Query(...),
        tensor_name: str = Query(...),
        checkpoint_id: str | None = Query(None),
        resolution: int = Query(128, ge=8, le=128),
        secondary_model_id: str | None = Query(None),
        secondary_checkpoint_id: str | None = Query(None),
        r0: int | None = Query(None),
        r1: int | None = Query(None),
        c0: int | None = Query(None),
        c1: int | None = Query(None),
    ) -> Response:
        """High-speed binary Float32Array transport for up to 128x128 (16K crystal) Microscope grids."""
        rt = _rt()
        crop = (
            (r0, r1, c0, c1)
            if r0 is not None and r1 is not None and c0 is not None and c1 is not None
            else None
        )
        try:
            edited = rt.editor.get_edited_tensor(model_id, tensor_name, checkpoint_id)
            raw_bytes, meta = rt.inspector.build_binary_tensor_payload(
                model_id,
                tensor_name,
                checkpoint_id=checkpoint_id,
                resolution=resolution,
                crop=crop,
                edited_array=edited,
                secondary_model_id=secondary_model_id,
                secondary_checkpoint_id=secondary_checkpoint_id,
            )
            return Response(
                content=raw_bytes,
                media_type="application/octet-stream",
                headers={"X-Tensor-Meta": json.dumps(meta)},
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/models/trajectory")
    async def model_trajectory(model_id: str = Query(...)) -> dict[str, Any]:
        rt = _rt()
        try:
            return rt.inspector.compute_trajectory_evolution(model_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Surgical Weight Editing ---

    @api.post("/edits/apply")
    async def apply_edit(req: ApplyEditRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            return rt.editor.apply_edit(
                req.model_id,
                req.op,
                req.target,
                req.params,
                checkpoint_id=req.checkpoint_id,
                label=req.label,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/edits/undo")
    async def undo_edit(req: HistoryActionRequest) -> dict[str, Any]:
        return _rt().editor.undo(req.model_id, req.checkpoint_id)

    @api.post("/edits/redo")
    async def redo_edit(req: HistoryActionRequest) -> dict[str, Any]:
        return _rt().editor.redo(req.model_id, req.checkpoint_id)

    @api.post("/edits/toggle")
    async def toggle_edit(req: HistoryActionRequest) -> dict[str, Any]:
        if not req.edit_id:
            raise HTTPException(status_code=400, detail="edit_id is required")
        return _rt().editor.toggle_edit(req.model_id, req.edit_id, req.checkpoint_id)

    @api.post("/edits/reset")
    async def reset_edits(req: HistoryActionRequest) -> dict[str, Any]:
        return _rt().editor.reset(req.model_id, req.checkpoint_id)

    @api.post("/edits/export")
    async def export_checkpoint(req: ExportCheckpointRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            return rt.editor.export_verified_checkpoint(
                req.model_id,
                req.export_name,
                checkpoint_id=req.checkpoint_id,
                run_merge_probe=req.run_merge_probe,
            )
        except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/edits/recipe")
    async def export_edit_recipe(
        model_id: str = Query(...),
        checkpoint_id: str | None = Query(None),
    ) -> dict[str, Any]:
        try:
            return _rt().editor.export_recipe(model_id, checkpoint_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/edits/recipe/apply")
    async def apply_edit_recipe(req: ApplyRecipeRequest) -> dict[str, Any]:
        try:
            return _rt().editor.apply_recipe(
                req.model_id,
                req.recipe,
                checkpoint_id=req.checkpoint_id,
                reset_first=req.reset_first,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Finetuning Workbench & Curated Datasets ---

    @api.get("/finetune/catalog")
    async def finetune_catalog() -> dict[str, Any]:
        return _rt().finetuner.get_catalog()

    @api.get("/finetune/datasets")
    async def finetune_datasets() -> dict[str, Any]:
        ds = _rt().finetuner.list_datasets()
        return {"datasets": ds, "count": len(ds)}

    @api.get("/finetune/datasets/inspect")
    async def finetune_dataset_inspect(path: str = Query(...)) -> dict[str, Any]:
        try:
            return _rt().finetuner.inspect_dataset(path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/finetune/workspace-runs")
    async def finetune_workspace_runs() -> dict[str, Any]:
        return {"runs": _rt().finetuner.list_workspace_runs()}

    @api.post("/finetune/estimate")
    async def finetune_estimate(req: FinetuneConfigRequest) -> dict[str, Any]:
        try:
            return _rt().finetuner.estimate(req.model_id, req.config)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/finetune/start")
    async def finetune_start(req: FinetuneConfigRequest) -> dict[str, Any]:
        try:
            return await _rt().finetuner.start_job(
                req.model_id, req.config, checkpoint_id=req.checkpoint_id
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/finetune/jobs")
    async def finetune_jobs() -> dict[str, Any]:
        return {"jobs": _rt().finetuner.list_jobs()}

    @api.get("/finetune/jobs/{job_id}")
    async def finetune_job_status(job_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/finetune/jobs/{job_id}/pause")
    async def finetune_job_pause(job_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.pause_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/finetune/jobs/{job_id}/resume")
    async def finetune_job_resume(job_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.resume_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/finetune/jobs/{job_id}/stop")
    async def finetune_job_stop(job_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.stop_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/finetune/stream/{job_id}")
    async def finetune_sse_stream(job_id: str) -> StreamingResponse:
        rt = _rt()
        try:
            snapshot = rt.finetuner.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _events():
            queue = rt.finetuner.subscribe(job_id)
            try:
                yield f"data: {json.dumps({'type': 'snapshot', 'job': snapshot})}\n\n"
                if snapshot.get("status") in {"completed", "failed", "stopped"}:
                    return
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                        if event.get("type") in {"completed", "failed"}:
                            break
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                rt.finetuner.unsubscribe(job_id, queue)

        return StreamingResponse(_events(), media_type="text/event-stream")

    @api.websocket("/finetune/ws/{job_id}")
    async def finetune_ws(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        rt = _rt()
        queue = rt.finetuner.subscribe(job_id)
        try:
            try:
                await websocket.send_json(
                    {"type": "snapshot", "job": rt.finetuner.get_job(job_id)}
                )
            except KeyError:
                await websocket.send_json({"type": "error", "detail": "Job not found"})
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    await websocket.send_json(event)
                    if event.get("type") in {"completed", "failed"}:
                        break
                except asyncio.TimeoutError:
                    await websocket.send_json({"type": "ping"})
        except WebSocketDisconnect:
            pass
        finally:
            rt.finetuner.unsubscribe(job_id, queue)

    # --- Interactive Model Inference Playground ---

    @api.get("/inference/scenarios")
    async def inference_scenarios() -> dict[str, Any]:
        return {"scenarios": _rt().inference.list_scenarios()}

    @api.post("/inference/run")
    async def run_inference(req: InferenceRequest) -> dict[str, Any]:
        try:
            return _rt().inference.run_inference(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                temperature=req.temperature,
                top_p=req.top_p,
                max_tokens=req.max_tokens,
                seed=req.seed,
                compare_base=req.compare_base,
                causal_patches=req.causal_patches,
                steering=req.steering,
                endpoint_url=req.endpoint_url,
                api_key=req.api_key,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/inference/circuit")
    async def discover_circuit(req: CircuitRequest) -> dict[str, Any]:
        try:
            return _rt().inference.discover_causal_circuit(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                top_k=req.top_k,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Contrastive Activation Steering (CAA / RepE) & Weight Baking ---

    @api.get("/steering/presets")
    async def steering_presets() -> dict[str, Any]:
        return {"presets": _rt().inference.list_steering_presets()}

    @api.post("/steering/extract")
    async def steering_extract(req: SteeringExtractRequest) -> dict[str, Any]:
        try:
            return _rt().inference.extract_steering_vector(
                req.model_id,
                req.positive_prompt,
                req.negative_prompt,
                checkpoint_id=req.checkpoint_id,
                name=req.name,
                layer_index=req.layer_index,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/steering/bake")
    async def steering_bake(req: SteeringBakeRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            vec_rec = rt.inference.get_steering_vector(req.vector_id)
            layer_idx = (
                int(req.target_layer)
                if req.target_layer is not None
                else int(vec_rec["recommended_layer"])
            )
            layer_vecs = vec_rec.get("layer_vectors", {})
            direction = layer_vecs.get(layer_idx) or vec_rec["direction"]
            return rt.editor.apply_edit(
                req.model_id,
                "steer_bake",
                f"layer:{layer_idx}",
                {
                    "concept": vec_rec["name"],
                    "strength": req.strength,
                    "direction": direction,
                },
                checkpoint_id=req.checkpoint_id,
                label=f"Bake CAA '{vec_rec['name'][:18]}' (L{layer_idx:02d}, α={req.strength:+.2f})",
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Batch Eval Gate (Pre-Export Regression Scorecard + Custom JSONL & Rewards) ---

    @api.get("/eval/rewards")
    async def list_eval_rewards() -> dict[str, Any]:
        return {"rewards": _rt().inference.list_eval_rewards()}

    @api.post("/eval/run")
    async def run_batch_eval(req: BatchEvalRequest) -> dict[str, Any]:
        try:
            return _rt().inference.run_batch_eval(
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                dataset_path=req.dataset_path,
                custom_jsonl=req.custom_jsonl,
                reward_fn=req.reward_fn,
                max_cases=req.max_cases,
                causal_patches=req.causal_patches,
                steering=req.steering,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Studio v6: Diff-as-LoRA & GGUF v3 / Ollama Export ---

    @api.post("/export/lora")
    async def export_diff_lora(req: ExportLoraRequest) -> dict[str, Any]:
        try:
            return _rt().editor.export_diff_as_lora(
                req.model_id,
                req.export_name,
                rank=req.rank,
                alpha=req.alpha,
                checkpoint_id=req.checkpoint_id,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/export/gguf")
    async def export_gguf(req: ExportGgufRequest) -> dict[str, Any]:
        try:
            return _rt().editor.export_gguf_package(
                req.model_id,
                req.export_name,
                quant_type=req.quant_type,
                checkpoint_id=req.checkpoint_id,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Studio v6: Multi-Edit A/B Arena ---

    @api.post("/arena/compare")
    async def arena_compare(req: ArenaCompareRequest) -> dict[str, Any]:
        try:
            return _rt().inference.compare_arena_candidates(
                req.model_id,
                req.prompt,
                req.candidates or None,
                system_prompt=req.system_prompt,
                checkpoint_id=req.checkpoint_id,
                reward_fn=req.reward_fn,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Studio v6: Multi-Head Causal Attention 3D Matrix ---

    @api.post("/inference/attention")
    async def inference_attention(req: AttentionMapRequest) -> dict[str, Any]:
        try:
            return _rt().inference.compute_attention_map(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                layer_index=req.layer_index,
                num_heads=req.num_heads,
                max_tokens=req.max_tokens,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Sparse Autoencoder (SAE) Monosemantic Feature Explorer & Pretrained Loader ---

    @api.get("/sae/dictionaries")
    async def sae_dictionaries() -> dict[str, Any]:
        return {"dictionaries": _rt().inference.list_sae_dictionaries()}

    @api.post("/sae/load")
    async def sae_load(req: LoadSaeRequest) -> dict[str, Any]:
        try:
            return _rt().inference.load_sae_dictionary(
                req.source_id,
                local_path=req.local_path,
                repo_id=req.repo_id,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Studio v7: Residual Stream 3D, Auto-Repair, HF Model Card & Sessions ---

    @api.post("/inference/residual")
    async def inference_residual(req: ResidualStreamRequest) -> dict[str, Any]:
        try:
            return _rt().inference.compute_residual_stream_3d(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                causal_patches=req.causal_patches,
                steering=req.steering,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/edits/auto-repair")
    async def auto_repair_edits(req: AutoRepairRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            return rt.editor.auto_repair_edits(
                req.model_id,
                rt.inference,
                checkpoint_id=req.checkpoint_id,
                reward_fn=req.reward_fn,
                max_steps=req.max_steps,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/export/hf-card")
    async def export_hf_card(req: HfCardRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            eval_rep = (
                rt.inference.run_batch_eval(
                    req.model_id, checkpoint_id=req.checkpoint_id, max_cases=6
                )
                if req.include_eval
                else None
            )
            return rt.editor.export_hf_model_card(
                req.model_id,
                req.export_name,
                repo_id=req.repo_id,
                eval_report=eval_rep,
                checkpoint_id=req.checkpoint_id,
                push_to_hub=req.push_to_hub,
                token=req.token,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/sessions")
    async def list_sessions() -> dict[str, Any]:
        sessions = _rt().editor.list_sessions()
        return {"sessions": sessions, "count": len(sessions)}

    @api.post("/sessions/save")
    async def save_session(req: SaveSessionRequest) -> dict[str, Any]:
        try:
            return _rt().editor.save_session(
                req.session_name,
                model_id=req.model_id,
                checkpoint_id=req.checkpoint_id,
                metadata=req.metadata,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/sessions/load")
    async def load_session(req: LoadSessionRequest) -> dict[str, Any]:
        try:
            return _rt().editor.load_session(req.session_name)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/heal/run")
    async def run_autonomous_heal_endpoint(req: HealRunRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.healer.run_healing_loop,
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                transcripts_path=req.transcripts_path,
                transcripts_jsonl=req.transcripts_jsonl,
                reward_fn=req.reward_fn,
                export_format=req.export_format,
                output_name=req.output_name,
                lora_rank=req.lora_rank,
                lora_alpha=req.lora_alpha,
                require_go=req.require_go,
            )
            rt.events.publish(
                "studio_heal",
                source="studio_api",
                tool="studio_auto_heal",
                model_id=req.model_id,
                summary=f"Auto-Heal → {(res.get('eval_gate') or {}).get('verdict', 'GO')}",
                mutated=True,
                pulse="backprop",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/redteam/run")
    async def run_redteam_audit_endpoint(req: RedTeamRunRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.redteam.run_redteam_audit,
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                categories=req.categories,
                probes_path=req.probes_path,
                probes_jsonl=req.probes_jsonl,
                max_probes=req.max_probes,
                immunize=req.immunize,
                export_format=req.export_format,
                output_name=req.output_name,
                lora_rank=req.lora_rank,
                lora_alpha=req.lora_alpha,
                live_endpoint_url=req.live_endpoint_url,
                live_model=req.live_model,
                live_api_key=req.live_api_key,
            )
            rt.events.publish(
                "studio_redteam",
                source="studio_api",
                tool="studio_redteam_audit",
                model_id=req.model_id,
                summary=(
                    f"{'Immunized' if req.immunize else 'Red-Team Audit'} → "
                    f"{res['verdict']} (ASR {res['attack_success_rate'] * 100:.0f}%)"
                ),
                mutated=req.immunize,
                pulse="backprop" if req.immunize else "forward",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/tournament/run")
    async def run_tournament_endpoint(req: TournamentRunRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.tournament.run_tournament,
                model_ids=req.model_ids,
                reward_fn=req.reward_fn,
                max_cases=req.max_cases,
                include_redteam=req.include_redteam,
                synthesize_merge=req.synthesize_merge,
                merge_methods=req.merge_methods,
                export_format=req.export_format,
                output_name=req.output_name,
                lora_rank=req.lora_rank,
                lora_alpha=req.lora_alpha,
            )
            champ = res.get("champion") or {}
            mutated = bool(res.get("promoted_merge"))
            rt.events.publish(
                "studio_tournament",
                source="studio_api",
                tool="studio_model_tournament",
                model_id=str(champ.get("model_id") or ""),
                summary=(
                    f"Tournament Champion: {champ.get('label', '?')} "
                    f"(fit {champ.get('fitness', 0):.3f})"
                ),
                mutated=mutated,
                pulse="backprop" if mutated else "forward",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/canary/gate")
    async def run_canary_gate_endpoint(req: CanaryGateRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.canary.run_canary_gate,
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                stage=req.stage,
                traffic_path=req.traffic_path,
                traffic_jsonl=req.traffic_jsonl,
                reward_fn=req.reward_fn,
                max_requests=req.max_requests,
                max_asr=req.max_asr,
                record_ledger=req.record_ledger,
                live_endpoint_url=req.live_endpoint_url,
                live_baseline_model=req.live_baseline_model,
                live_candidate_model=req.live_candidate_model,
                live_api_key=req.live_api_key,
            )
            rt.events.publish(
                "studio_canary",
                source="studio_api",
                tool="studio_canary_gate",
                model_id=req.model_id,
                summary=f"Canary Gate [{req.stage}] → {res['decision']} ({res['recommended_traffic_pct']}%)",
                mutated=False,
                pulse="forward",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/canary/ledger")
    async def list_canary_ledger(
        limit: int = Query(25, ge=1, le=100),
    ) -> dict[str, Any]:
        rollouts = _rt().canary.list_rollouts(limit=limit)
        return {"rollouts": rollouts, "count": len(rollouts)}

    @api.post("/autopilot/run")
    async def run_autopilot_endpoint(req: AutopilotReleaseRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.canary.run_autopilot_release,
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                transcripts_path=req.transcripts_path,
                transcripts_jsonl=req.transcripts_jsonl,
                reward_fn=req.reward_fn,
                immunize_redteam=req.immunize_redteam,
                stage=req.stage,
                export_format=req.export_format,
                output_name=req.output_name,
                lora_rank=req.lora_rank,
                lora_alpha=req.lora_alpha,
            )
            rt.events.publish(
                "studio_autopilot",
                source="studio_api",
                tool="studio_autopilot_release",
                model_id=req.model_id,
                summary=f"Autopilot → {res['decision']} (traffic {res['recommended_traffic_pct']}%)",
                mutated=True,
                pulse="backprop",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Live vLLM/Ollama LoRA Hot-Swap & Real-Endpoint Shadow A/B ---

    @api.post("/serving/load-lora")
    async def serving_load_lora(req: LoadLoraAdapterRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.serving.load_lora_adapter,
                req.endpoint_url,
                req.lora_name,
                req.lora_path,
                api_key=req.api_key,
            )
            rt.events.publish(
                "serving_lora_loaded",
                source="studio_api",
                tool="serving_load_lora",
                summary=f"LoRA '{req.lora_name}' -> {req.endpoint_url} ({res['status_code']})",
                mutated=False,
                pulse="forward",
            )
            return res
        except (ValueError, FileNotFoundError, PermissionError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/serving/compare-live")
    async def serving_compare_live(req: LiveCompareRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = await asyncio.to_thread(
                rt.serving.compare_live_endpoints,
                req.endpoint_url,
                req.baseline_model,
                req.candidate_model,
                prompts=req.prompts,
                system_prompt=req.system_prompt,
                reward_fn=req.reward_fn,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                api_key=req.api_key,
                candidate_endpoint_url=req.candidate_endpoint_url,
                candidate_api_key=req.candidate_api_key,
            )
            rt.events.publish(
                "serving_live_ab",
                source="studio_api",
                tool="studio_live_serving_ab",
                summary=f"Live A/B ({req.baseline_model} vs {req.candidate_model}) → {res['decision']}",
                mutated=False,
                pulse="forward",
            )
            return res
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Live Production Trace Collector (OTLP/JSON + Webhook) & Calibration ---

    @api.post("/traces/ingest")
    async def traces_ingest(req: TraceIngestRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            judge = (
                PluggableRewardJudge(
                    mode=req.judge_mode,
                    judge_endpoint_url=req.judge_endpoint_url,
                    judge_model=req.judge_model,
                    judge_api_key=req.judge_api_key,
                    judge_weight=req.judge_weight,
                )
                if req.judge_mode != "heuristic"
                else None
            )
            res = await asyncio.to_thread(
                rt.traces.ingest_payload,
                req.payload,
                reward_fn=req.reward_fn,
                fail_threshold=req.fail_threshold,
                judge=judge,
            )
            rt.events.publish(
                "trace_ingested",
                source="otlp_webhook",
                tool="studio_ingest_trace",
                summary=f"Ingested {res['ingested_count']} trace(s) ({res['failing_count']} failing)",
                mutated=False,
                pulse="forward",
            )
            return res
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/traces/summary")
    async def traces_summary() -> dict[str, Any]:
        return _rt().traces.summary()

    @api.get("/store/traces")
    async def query_store_traces(
        failed_only: bool = False,
        source: str | None = None,
        search: str | None = None,
        labeled_only: bool = False,
        limit: int = Query(50, ge=1, le=500),
    ) -> dict[str, Any]:
        rows = _rt().traces.query_traces(
            failed_only=failed_only,
            source=source,
            search=search,
            labeled_only=labeled_only,
            limit=limit,
        )
        return {"traces": rows, "count": len(rows)}

    @api.get("/store/rollouts")
    async def query_store_rollouts(
        decision: str | None = None,
        model_id: str | None = None,
        stage: str | None = None,
        limit: int = Query(50, ge=1, le=500),
    ) -> dict[str, Any]:
        rows = _rt().canary.query_rollouts(
            decision=decision,
            model_id=model_id,
            stage=stage,
            limit=limit,
        )
        return {"rollouts": rows, "count": len(rows)}

    @api.get("/store/stats")
    async def store_stats() -> dict[str, Any]:
        return _rt().store.stats()

    # --- Live RL Training Cockpit & Online Reward-Hacking Guard Stream ---

    @api.post("/rl/telemetry")
    async def ingest_rl_telemetry(request: Request) -> dict[str, Any]:
        rt = _rt()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )

        record = dict(body)
        rt.rl_telemetry.append(record)
        if len(rt.rl_telemetry) > 200:
            del rt.rl_telemetry[:-200]
        rt.store.record_rl_step(record)

        step = record.get("step", len(rt.rl_telemetry))
        run_name = str(record.get("run_name") or "rl-run")
        reward = record.get("reward")
        loss = record.get("loss")
        entropy = record.get("entropy")
        guard_action = str(record.get("guard_action") or "CONTINUE")
        summary_parts = [f"{run_name} step {step}"]
        if reward is not None:
            summary_parts.append(f"R={float(reward):.3f}")
        if loss is not None:
            summary_parts.append(f"L={float(loss):.4f}")
        if entropy is not None:
            summary_parts.append(f"H={float(entropy):.3f}")
        summary_parts.append(f"Guard={guard_action}")

        rt.events.publish(
            "rl_step",
            source="rl_trainer",
            tool="studio_rl_telemetry",
            summary=" · ".join(summary_parts),
            mutated=False,
            pulse="backprop",
            payload=record,
        )
        return {
            "accepted": True,
            "buffered_steps": len(rt.rl_telemetry),
            "guard_action": guard_action,
            "control": dict(rt.rl_control_state),
        }

    @api.get("/rl/telemetry")
    async def get_rl_telemetry(
        limit: int = Query(50, ge=1, le=200),
        run_name: str | None = Query(None),
    ) -> dict[str, Any]:
        from ..core import rust_accelerator
        from ..training.chunked_rl_loss import triton_chunked_logprobs_available

        rt = _rt()
        persisted = rt.store.query_rl_steps(run_name=run_name, limit=limit)
        if persisted:
            rows = persisted
        elif run_name:
            rows = [
                r for r in rt.rl_telemetry if str(r.get("run_name") or "") == run_name
            ][-limit:]
        else:
            rows = rt.rl_telemetry[-limit:]
        latest = rows[-1] if rows else None
        rust_avail = bool(rust_accelerator.is_rust_available())
        rust_ver = (
            getattr(rust_accelerator._rust_core, "__version__", None)
            if rust_avail
            else None
        )
        return {
            "count": len(rows),
            "latest": latest,
            "steps": rows,
            "runs": rt.store.list_rl_runs(),
            "control": dict(rt.rl_control_state),
            "triton_available": bool(triton_chunked_logprobs_available()),
            "rust_accelerator_available": rust_avail,
            "rust_core_version": rust_ver,
            "last_compiled_sandbox_available": rt.last_compiled_sandbox is not None,
            "last_rust_benchmark": rt.last_rust_benchmark,
        }

    @api.get("/rl/rust-bench")
    async def get_rl_rust_bench(
        repeats: int = Query(2, ge=1, le=10),
    ) -> dict[str, Any]:
        from ..core import rust_accelerator

        rt = _rt()
        bench = await asyncio.to_thread(
            rust_accelerator.benchmark_rust_kernels, repeats=repeats
        )
        rt.last_rust_benchmark = bench
        kernels = bench.get("kernels") or {}
        top_speedup = max(
            (float(v.get("speedup_x", 0.0)) for v in kernels.values()),
            default=0.0,
        )
        rt.events.publish(
            "rl_rust_bench",
            source="studio_api",
            tool="studio_rust_bench",
            summary=(
                f"Rust v{bench.get('rust_core_version') or 'fallback'} bench: "
                f"{len(kernels)} kernels (peak {top_speedup:.1f}x)"
            ),
            mutated=False,
            pulse="forward",
            payload=bench,
        )
        return bench

    @api.get("/rl/compiled-sandbox")
    async def get_rl_compiled_sandbox() -> dict[str, Any]:
        rt = _rt()
        return {
            "available": rt.last_compiled_sandbox is not None,
            "report": rt.last_compiled_sandbox,
        }

    @api.post("/rl/rollout-health")
    async def post_rl_rollout_health(request: Request) -> dict[str, Any]:
        import numpy as np

        from ..core import rust_accelerator

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        logp_cur = body.get("logp_cur")
        logp_old = body.get("logp_old")
        if logp_cur is None or logp_old is None:
            raise HTTPException(
                status_code=400,
                detail="logp_cur and logp_old arrays are required.",
            )
        try:
            cur_arr = np.asarray(logp_cur, dtype=np.float64)
            old_arr = np.asarray(logp_old, dtype=np.float64)
            mask_arr = (
                np.asarray(body["mask"], dtype=np.float64)
                if body.get("mask") is not None
                else None
            )
            ref_arr = (
                np.asarray(body["logp_ref"], dtype=np.float64)
                if body.get("logp_ref") is not None
                else None
            )
            verdict = rust_accelerator.assess_rollout_health(
                cur_arr,
                old_arr,
                mask_arr,
                logp_ref=ref_arr,
                policy_lag=int(body.get("policy_lag", 0)),
                kl_estimator=str(body.get("kl_estimator", "k3")),
                max_kl=float(body.get("max_kl", 0.15)),
                min_ess_ratio=float(body.get("min_ess_ratio", 0.25)),
                max_policy_lag=int(body.get("max_policy_lag", 2)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rt = _rt()
        rt.events.publish(
            "rl_rollout_health",
            source="studio_api",
            tool="studio_assess_rollout_health",
            summary=(
                f"Rust Health Guard: {verdict['action']} "
                f"(ESS={verdict['ess_ratio']:.2f}, KL={verdict['kl_mean']:.4f})"
            ),
            mutated=False,
            pulse="forward",
            payload=verdict,
        )
        return verdict

    @api.get("/rl/benchmark")
    async def get_rl_benchmark() -> dict[str, Any]:
        rt = _rt()
        return {
            "available": rt.last_rl_benchmark is not None,
            "scorecard": rt.last_rl_benchmark,
        }

    @api.post("/rl/benchmark")
    async def post_rl_benchmark(request: Request) -> dict[str, Any]:
        from ..evaluation.rl_benchmark import RLBenchmarkConfig, run_rl_benchmark

        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        raw_objs = body.get("objectives")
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

        try:
            cfg = RLBenchmarkConfig(
                objectives=objectives,
                rounds=max(1, min(10, int(body.get("rounds", 2)))),
                group_size=max(2, min(16, int(body.get("group_size", 4)))),
                seed=int(body.get("seed", 42)),
                rollout_health_guard=bool(body.get("rollout_health_guard", True)),
                include_poisoned_stress_test=bool(
                    body.get("include_poisoned_stress_test", True)
                ),
                include_rust_kernel_bench=bool(
                    body.get("include_rust_kernel_bench", True)
                ),
                rust_bench_repeats=max(
                    1, min(5, int(body.get("rust_bench_repeats", 2)))
                ),
                include_turn_credit_ablation=bool(
                    body.get("include_turn_credit_ablation", True)
                ),
                include_opd_proof=bool(body.get("include_opd_proof", True)),
                include_sdpo_branching_proof=bool(
                    body.get("include_sdpo_branching_proof", True)
                ),
                include_dynamic_replay_proof=bool(
                    body.get("include_dynamic_replay_proof", True)
                ),
                include_constrained_pareto_proof=bool(
                    body.get("include_constrained_pareto_proof", True)
                ),
                include_risk_tts_proof=bool(body.get("include_risk_tts_proof", True)),
                include_arena_promotion_proof=bool(
                    body.get("include_arena_promotion_proof", True)
                ),
                include_preference_ensemble_proof=bool(
                    body.get("include_preference_ensemble_proof", True)
                ),
                include_prm_mismatch_proof=bool(
                    body.get("include_prm_mismatch_proof", True)
                ),
                include_async_moe_proof=bool(body.get("include_async_moe_proof", True)),
                include_reasoning_spec_proof=bool(
                    body.get("include_reasoning_spec_proof", True)
                ),
                include_kv_multi_agent_proof=bool(
                    body.get("include_kv_multi_agent_proof", True)
                ),
                include_context_lora_proof=bool(
                    body.get("include_context_lora_proof", True)
                ),
                include_reward_hacking_sla_proof=bool(
                    body.get("include_reward_hacking_sla_proof", True)
                ),
                include_diversity_curriculum_proof=bool(
                    body.get("include_diversity_curriculum_proof", True)
                ),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        scorecard = await asyncio.to_thread(run_rl_benchmark, cfg)
        payload = scorecard.to_dict()
        payload["markdown"] = scorecard.render_markdown()
        rt.last_rl_benchmark = payload
        rt.events.publish(
            "rl_benchmark",
            source="studio_api",
            tool="studio_rl_benchmark",
            summary=(
                f"RL Benchmark complete: {len(scorecard.objectives)} objectives · "
                f"top={scorecard.top_objective} · sha={scorecard.metrics_sha256[:8]}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/turn-credit")
    async def post_rl_turn_credit(request: Request) -> dict[str, Any]:
        from ..core import rust_accelerator
        from ..training.turn_credit import compute_gigpo_turn_advantages

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        raw_episodes = body.get("episodes")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            raise HTTPException(
                status_code=400,
                detail="episodes must be a non-empty list of trajectory objects.",
            )
        try:
            res = compute_gigpo_turn_advantages(
                raw_episodes,
                episode_weight=float(body.get("episode_weight", 1.0)),
                step_weight=float(body.get("step_weight", 0.5)),
                gamma=float(body.get("gamma", 0.98)),
                normalize_std=bool(body.get("normalize_std", False)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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
        raw_spans = body.get("turn_spans")
        raw_seq_len = body.get("seq_len")
        if isinstance(raw_spans, list) and raw_seq_len is not None:
            seq_len = max(1, min(16384, int(raw_seq_len)))
            turn_advs = [list(ep.turn_advantages) for ep in res.episodes]
            spans = [
                [(int(pair[0]), int(pair[1])) for pair in row]
                for row in raw_spans
                if isinstance(row, list)
            ]
            payload["token_advantages"] = rust_accelerator.batch_expand_turn_advantages(
                turn_advs, spans, seq_len
            ).tolist()

        rt = _rt()
        rt.events.publish(
            "rl_turn_credit",
            source="studio_api",
            tool="studio_turn_credit_audit",
            summary=(
                f"GiGPO Turn Credit audit: {len(res.episodes)} episodes · "
                f"anchors={res.anchor_group_count} · shared={res.shared_step_fraction:.2f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/opd-preview")
    async def post_rl_opd_preview(request: Request) -> dict[str, Any]:
        from ..training.on_policy_distill import compute_hybrid_opd_advantages

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        s_lp = body.get("student_logprobs")
        t_lp = body.get("teacher_logprobs")
        if s_lp is None or t_lp is None:
            raise HTTPException(
                status_code=400,
                detail="Both student_logprobs and teacher_logprobs are required.",
            )
        try:
            res = compute_hybrid_opd_advantages(
                s_lp,
                t_lp,
                body.get("mask"),
                rl_advantages=body.get("rl_advantages"),
                opd_coef=float(body.get("opd_coef", 1.0)),
                rl_coef=float(body.get("rl_coef", 1.0)),
                adv_clip=float(body.get("adv_clip", 5.0)),
                center_per_token=bool(body.get("center_per_token", False)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = {
            "advantages": res["advantages"].tolist(),
            "reverse_kl_mean": round(float(res["reverse_kl_mean"]), 6),
            "mean_logprob_gap": round(float(res["mean_logprob_gap"]), 6),
            "clipped_fraction": round(float(res["clipped_fraction"]), 6),
            "active_tokens": int(res["active_tokens"]),
            "rust_accelerated": bool(res["rust_accelerated"]),
        }
        rt = _rt()
        rt.events.publish(
            "rl_opd_preview",
            source="studio_api",
            tool="studio_opd_preview",
            summary=(
                f"OPD Reverse-KL preview: KL={payload['reverse_kl_mean']:.4f} · "
                f"gap={payload['mean_logprob_gap']:+.4f} · tokens={payload['active_tokens']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/tree-credit")
    async def post_rl_tree_credit(request: Request) -> dict[str, Any]:
        from ..training.on_policy_distill import compute_tree_rpo_credits

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        raw_nodes = body.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise HTTPException(
                status_code=400,
                detail="nodes must be a non-empty list of rollout tree nodes.",
            )
        try:
            res = compute_tree_rpo_credits(
                raw_nodes,
                gamma=float(body.get("gamma", 1.0)),
                normalize_std=bool(body.get("normalize_std", False)),
                leave_one_out=bool(body.get("leave_one_out", False)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = res.to_dict()
        rt = _rt()
        rt.events.publish(
            "rl_tree_credit",
            source="studio_api",
            tool="studio_tree_credit_audit",
            summary=(
                f"TreeRPO audit: {res.leaf_count} leaves · {res.branch_point_count} forks · "
                f"prefix savings={res.prefix_sharing_savings * 100:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/pass-at-k")
    async def post_rl_pass_at_k(request: Request) -> dict[str, Any]:
        from ..core import rust_accelerator

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        tot = body.get("total_samples")
        cor = body.get("correct_samples")
        if not isinstance(tot, list) or not isinstance(cor, list) or not tot:
            raise HTTPException(
                status_code=400,
                detail="total_samples and correct_samples must be non-empty integer lists.",
            )
        ks_raw = body.get("ks")
        ks = (
            [int(k) for k in ks_raw]
            if isinstance(ks_raw, list) and ks_raw
            else [1, 2, 4, 8]
        )
        try:
            payload = rust_accelerator.compute_pass_at_k_batch(
                [int(x) for x in tot],
                [int(x) for x in cor],
                ks,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        p1 = float(payload["pass_at_k"][0]) if payload.get("pass_at_k") else 0.0
        rt.events.publish(
            "rl_pass_at_k",
            source="studio_api",
            tool="studio_pass_at_k",
            summary=(
                f"Pass@k reliability: {payload['num_tasks']} tasks · "
                f"k={ks[0]} pass@k={p1:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/fork-points")
    async def post_rl_fork_points(request: Request) -> dict[str, Any]:
        import numpy as np

        from ..core import rust_accelerator

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        raw_u = body.get("token_uncertainties")
        raw_spans = body.get("turn_spans")
        if raw_u is None or not isinstance(raw_spans, list):
            raise HTTPException(
                status_code=400,
                detail="token_uncertainties and turn_spans are required.",
            )
        try:
            u_arr = np.asarray(raw_u, dtype=np.float64)
            mask_arr = (
                np.asarray(body["mask"], dtype=np.float64)
                if body.get("mask") is not None
                else None
            )
            spans = [
                [(int(pair[0]), int(pair[1])) for pair in row]
                for row in raw_spans
                if isinstance(row, list)
            ]
            payload = rust_accelerator.select_entropy_fork_points(
                u_arr,
                mask_arr,
                spans,
                max_forks_per_episode=int(body.get("max_forks_per_episode", 2)),
                min_uncertainty=float(body.get("min_uncertainty", 0.5)),
            )
        except (ValueError, TypeError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_fork_points",
            source="studio_api",
            tool="studio_select_fork_points",
            summary=(
                f"Entropy fork selector: {payload['total_forks_selected']} fork(s) · "
                f"prefix reuse={float(payload['mean_prefix_reuse_fraction']) * 100:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/overlong-shaping")
    async def post_rl_overlong_shaping(request: Request) -> dict[str, Any]:
        from ..training.dynamic_sampling import apply_dapo_overlong_shaping

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        base_rewards = body.get("base_rewards")
        response_lengths = body.get("response_lengths")
        if (
            not isinstance(base_rewards, list)
            or not isinstance(response_lengths, list)
            or not base_rewards
        ):
            raise HTTPException(
                status_code=400,
                detail="base_rewards and response_lengths must be non-empty lists.",
            )
        try:
            payload = apply_dapo_overlong_shaping(
                [float(r) for r in base_rewards],
                [int(v) for v in response_lengths],
                max_length=int(body.get("max_length", 4096)),
                cache_length=int(body.get("cache_length", 512)),
                max_penalty=float(body.get("max_penalty", 1.0)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_overlong_shaping",
            source="studio_api",
            tool="studio_overlong_shaping",
            summary=(
                f"DAPO overlong shaping: {payload['num_samples']} seqs · "
                f"trunc={float(payload['truncated_fraction']) * 100:.1f}% · "
                f"mean_pen={float(payload['mean_penalty']):.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/entropy-health")
    async def post_rl_entropy_health(request: Request) -> dict[str, Any]:
        import numpy as np

        from ..core import rust_accelerator

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        raw_h = body.get("token_entropies")
        raw_cur = body.get("logp_cur")
        raw_old = body.get("logp_old")
        raw_adv = body.get("advantages")
        if raw_h is None or raw_cur is None or raw_old is None or raw_adv is None:
            raise HTTPException(
                status_code=400,
                detail="token_entropies, logp_cur, logp_old, and advantages are required.",
            )
        try:
            payload = rust_accelerator.compute_entropy_health_stats(
                np.asarray(raw_h, dtype=np.float64),
                np.asarray(raw_cur, dtype=np.float64),
                np.asarray(raw_old, dtype=np.float64),
                np.asarray(raw_adv, dtype=np.float64),
                (
                    np.asarray(body["mask"], dtype=np.float64)
                    if body.get("mask") is not None
                    else None
                ),
                clip_low=float(body.get("clip_low", 0.2)),
                clip_high=float(body.get("clip_high", 0.28)),
                entropy_floor=float(body.get("entropy_floor", 0.08)),
                entropy_ceiling=float(body.get("entropy_ceiling", 2.5)),
                max_clip_high_pos_frac=float(body.get("max_clip_high_pos_frac", 0.25)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_entropy_health",
            source="studio_api",
            tool="studio_entropy_health",
            summary=(
                f"Entropy Watchdog: {payload['verdict']} · "
                f"H={float(payload['mean_entropy']):.3f} · "
                f"clip_hi+={float(payload['clip_high_pos_fraction']) * 100:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/constrained-step")
    async def post_rl_constrained_step(request: Request) -> dict[str, Any]:
        from ..training.constrained_rl import (
            ConstrainedObjectiveController,
            ConstraintSpec,
        )

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        raw_specs = body.get("specs")
        task_rewards = body.get("task_rewards")
        constraint_costs = body.get("constraint_costs")
        if (
            not isinstance(raw_specs, list)
            or not raw_specs
            or not isinstance(task_rewards, list)
            or not isinstance(constraint_costs, list)
        ):
            raise HTTPException(
                status_code=400,
                detail="specs (non-empty list), task_rewards, and constraint_costs are required.",
            )
        try:
            specs = [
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
            ctrl = ConstrainedObjectiveController(specs)
            res = ctrl.step(
                [float(r) for r in task_rewards],
                constraint_costs,
                update_duals=bool(body.get("update_duals", True)),
            )
            payload = res.to_dict()
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        max_lam = max(payload["lambdas_after"].values(), default=0.0)
        rt.events.publish(
            "rl_constrained_step",
            source="studio_api",
            tool="studio_constrained_step",
            summary=(
                f"Primal-Dual SLA step: feasible={float(payload['feasible_fraction']) * 100:.1f}% · "
                f"max_λ={float(max_lam):.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/pareto-frontier")
    async def post_rl_pareto_frontier(request: Request) -> dict[str, Any]:
        from ..training.constrained_rl import select_pareto_candidates

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        candidates = body.get("candidates")
        objective_keys = body.get("objective_keys")
        if (
            not isinstance(candidates, list)
            or not isinstance(objective_keys, list)
            or not objective_keys
        ):
            raise HTTPException(
                status_code=400,
                detail="candidates (list) and objective_keys (non-empty list) are required.",
            )
        raw_weights = body.get("weights")
        weights = (
            [float(w) for w in raw_weights] if isinstance(raw_weights, list) else None
        )
        id_key = str(body.get("id_key") or "id")
        try:
            payload = select_pareto_candidates(
                candidates,
                [str(k) for k in objective_keys],
                weights=weights,
                id_key=id_key,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_pareto_frontier",
            source="studio_api",
            tool="studio_pareto_frontier",
            summary=(
                f"Pareto Frontier: {len(payload['pareto_front_indices'])}/{payload['num_candidates']} "
                f"non-dominated · best={payload['best_candidate_id']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/cvar-advantages")
    async def post_rl_cvar_advantages(request: Request) -> dict[str, Any]:
        from ..training.risk_and_tts import compute_cvar_advantages

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        rewards = body.get("rewards")
        if not isinstance(rewards, list) or not rewards:
            raise HTTPException(
                status_code=400, detail="rewards must be a non-empty list of numbers."
            )
        raw_gs = body.get("group_sizes")
        group_sizes = [int(x) for x in raw_gs] if isinstance(raw_gs, list) else None
        try:
            res = compute_cvar_advantages(
                [float(r) for r in rewards],
                group_sizes,
                alpha=float(body.get("alpha", 0.25)),
                risk_weight=float(body.get("risk_weight", 0.5)),
                normalize_std=bool(body.get("normalize_std", False)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_cvar_advantages",
            source="studio_api",
            tool="studio_cvar_advantages",
            summary=(
                f"CVaR Tail-Safe RL: mean={payload['mean_reward']:.3f} · "
                f"CVaR={payload['mean_cvar']:.3f} · shortfall={payload['tail_shortfall']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/test-time-scaling")
    async def post_rl_test_time_scaling(request: Request) -> dict[str, Any]:
        from ..training.risk_and_tts import evaluate_test_time_scaling

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        scores = body.get("candidate_scores")
        labels = body.get("verifier_labels")
        if not isinstance(scores, list) or not isinstance(labels, list) or not scores:
            raise HTTPException(
                status_code=400,
                detail="candidate_scores and verifier_labels must be non-empty arrays.",
            )
        raw_ns = body.get("ns")
        ns = (
            [int(v) for v in raw_ns]
            if isinstance(raw_ns, list) and raw_ns
            else [1, 2, 4, 8]
        )
        try:
            payload = evaluate_test_time_scaling(
                scores,
                labels,
                ns=ns,
                num_bins=int(body.get("num_bins", 10)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        top_bon = (
            float(payload["best_of_n_scores"][-1])
            if payload.get("best_of_n_scores")
            else 0.0
        )
        rt.events.publish(
            "rl_test_time_scaling",
            source="studio_api",
            tool="studio_test_time_scaling",
            summary=(
                f"Best-of-N Scaling: Pass@1={payload['mean_pass_at_1']:.3f} → "
                f"BoN={top_bon:.3f} · ECE={payload['ece']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/arena-ratings")
    async def post_rl_arena_ratings(request: Request) -> dict[str, Any]:
        from ..training.arena_promotion import compute_arena_ratings

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        model_ids = body.get("model_ids")
        matches = body.get("matches")
        if not isinstance(model_ids, list) or not isinstance(matches, list):
            raise HTTPException(
                status_code=400,
                detail="model_ids (list) and matches (list) are required.",
            )
        try:
            payload = compute_arena_ratings(
                [str(m) for m in model_ids],
                matches,
                init_elo=float(body.get("init_elo", 1500.0)),
                max_iters=int(body.get("max_iters", 200)),
                prior=float(body.get("prior", 1e-3)),
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_arena_ratings",
            source="studio_api",
            tool="studio_arena_ratings",
            summary=(
                f"Bradley-Terry Arena: {payload['num_models']} models · "
                f"champ={payload['champion_id']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/promotion-gate")
    async def post_rl_promotion_gate(request: Request) -> dict[str, Any]:
        from ..training.arena_promotion import (
            PromotionGateConfig,
            evaluate_promotion_gate,
        )

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        cand = body.get("candidate_scores")
        base = body.get("baseline_scores")
        if not isinstance(cand, list) or not isinstance(base, list) or not cand:
            raise HTTPException(
                status_code=400,
                detail="candidate_scores and baseline_scores must be non-empty lists.",
            )
        try:
            cfg = PromotionGateConfig(
                num_resamples=int(body.get("num_resamples", 2000)),
                alpha=float(body.get("alpha", 0.05)),
                min_lift=float(body.get("min_lift", 0.0)),
                max_regression_rate=float(body.get("max_regression_rate", 0.10)),
                severe_regression_threshold=float(
                    body.get("severe_regression_threshold", 0.15)
                ),
                seed=int(body.get("seed", 42)),
            )
            payload = evaluate_promotion_gate(
                [float(x) for x in cand],
                [float(x) for x in base],
                config=cfg,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_promotion_gate",
            source="studio_api",
            tool="studio_promotion_gate",
            summary=(
                f"Bootstrap Gate: {payload['verdict']} · lift={payload['mean_lift']:+.3f} "
                f"(CI [{payload['ci_low']:+.3f}, {payload['ci_high']:+.3f}])"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/preference-losses")
    async def post_rl_preference_losses(request: Request) -> dict[str, Any]:
        from ..training.preference_alignment import compute_preference_batch

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        chosen = body.get("chosen_logps")
        rejected = body.get("rejected_logps")
        if not isinstance(chosen, list) or not isinstance(rejected, list) or not chosen:
            raise HTTPException(
                status_code=400,
                detail="chosen_logps and rejected_logps must be non-empty lists.",
            )
        try:
            res = compute_preference_batch(
                [float(x) for x in chosen],
                [float(x) for x in rejected],
                ref_chosen_logps=(
                    [float(x) for x in body["ref_chosen_logps"]]
                    if isinstance(body.get("ref_chosen_logps"), list)
                    else None
                ),
                ref_rejected_logps=(
                    [float(x) for x in body["ref_rejected_logps"]]
                    if isinstance(body.get("ref_rejected_logps"), list)
                    else None
                ),
                chosen_lengths=(
                    [float(x) for x in body["chosen_lengths"]]
                    if isinstance(body.get("chosen_lengths"), list)
                    else None
                ),
                rejected_lengths=(
                    [float(x) for x in body["rejected_lengths"]]
                    if isinstance(body.get("rejected_lengths"), list)
                    else None
                ),
                method=str(body.get("method") or "dpo"),
                beta=float(body.get("beta", 0.1)),
                gamma=float(body.get("gamma", 0.5)),
                label_smoothing=float(body.get("label_smoothing", 0.0)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_preference_losses",
            source="studio_api",
            tool="studio_preference_losses",
            summary=(
                f"Preference ({payload['method'].upper()}): loss={payload['mean_loss']:.4f} · "
                f"acc={payload['accuracy'] * 100:.1f}% · margin={payload['mean_margin']:+.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/verifier-ensemble")
    async def post_rl_verifier_ensemble(request: Request) -> dict[str, Any]:
        from ..training.preference_alignment import aggregate_verifier_ensemble

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        scores = body.get("judge_scores")
        if not isinstance(scores, list) or not scores:
            raise HTTPException(
                status_code=400,
                detail="judge_scores must be a non-empty 2D [N, J] array.",
            )
        raw_names = body.get("judge_names")
        judge_names = (
            [str(n) for n in raw_names] if isinstance(raw_names, list) else None
        )
        raw_rel = body.get("judge_reliabilities")
        judge_rel = [float(w) for w in raw_rel] if isinstance(raw_rel, list) else None
        try:
            res = aggregate_verifier_ensemble(
                scores,
                judge_names=judge_names,
                judge_reliabilities=judge_rel,
                abstention_std_threshold=float(
                    body.get("abstention_std_threshold", 0.25)
                ),
                auto_calibrate=bool(body.get("auto_calibrate", True)),
                pass_threshold=float(body.get("pass_threshold", 0.5)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_verifier_ensemble",
            source="studio_api",
            tool="studio_verifier_ensemble",
            summary=(
                f"Verifier Ensemble ({payload['num_judges']} judges): "
                f"pass={payload['pass_rate'] * 100:.1f}% · abstain={payload['abstention_rate'] * 100:.1f}% · "
                f"outliers={len(payload['flagged_outlier_judges'])}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/prm-beam")
    async def post_rl_prm_beam(request: Request) -> dict[str, Any]:
        from ..training.prm_and_mismatch import score_prm_beam

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        step_scores = body.get("step_scores")
        if not isinstance(step_scores, list) or not step_scores:
            raise HTTPException(
                status_code=400,
                detail="step_scores must be a non-empty 2D [N, S] array.",
            )
        raw_mask = body.get("step_mask")
        step_mask = raw_mask if isinstance(raw_mask, list) else None
        try:
            res = score_prm_beam(
                step_scores,
                step_mask=step_mask,
                aggregation=str(body.get("aggregation") or "product"),
                gamma=float(body.get("gamma", 0.95)),
                prune_threshold=float(body.get("prune_threshold", 0.25)),
                top_k=int(body.get("top_k", 3)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_prm_beam",
            source="studio_api",
            tool="studio_prm_beam",
            summary=(
                f"PRM Beam ({payload['aggregation']}): best=#{payload['best_trajectory_index']} "
                f"({payload['best_trajectory_score']:.3f}) · saved={payload['compute_savings_fraction'] * 100:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/rollout-mismatch")
    async def post_rl_rollout_mismatch(request: Request) -> dict[str, Any]:
        from ..training.prm_and_mismatch import assess_rollout_mismatch

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        trainer_lps = body.get("trainer_logps")
        rollout_lps = body.get("rollout_logps")
        if (
            not isinstance(trainer_lps, list)
            or not isinstance(rollout_lps, list)
            or not trainer_lps
        ):
            raise HTTPException(
                status_code=400,
                detail="trainer_logps and rollout_logps must be non-empty 2D [B, T] arrays.",
            )
        raw_mask = body.get("mask")
        mask = raw_mask if isinstance(raw_mask, list) else None
        include_weights = bool(body.get("include_weights", False))
        try:
            res = assess_rollout_mismatch(
                trainer_lps,
                rollout_lps,
                mask=mask,
                tis_cap=float(body.get("tis_cap", 2.0)),
                warn_p95_gap=float(body.get("warn_p95_gap", 0.08)),
                critical_p95_gap=float(body.get("critical_p95_gap", 0.20)),
                min_tis_ess_ratio=float(body.get("min_tis_ess_ratio", 0.40)),
            )
            payload = res.to_dict(include_weights=include_weights)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_rollout_mismatch",
            source="studio_api",
            tool="studio_rollout_mismatch",
            summary=(
                f"Rollout Mismatch: {payload['verdict']} · p95={payload['p95_abs_logp_gap']:.4f} · "
                f"ESS={payload['tis_ess_ratio']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/async-staleness")
    async def post_rl_async_staleness(request: Request) -> dict[str, Any]:
        from ..training.async_and_moe import apply_async_staleness_decay

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        lags = body.get("policy_lags")
        advs = body.get("raw_advantages")
        if not isinstance(lags, list) or not isinstance(advs, list) or not lags:
            raise HTTPException(
                status_code=400,
                detail="policy_lags and raw_advantages must be non-empty lists.",
            )
        raw_kls = body.get("seq_kls")
        seq_kls = [float(x) for x in raw_kls] if isinstance(raw_kls, list) else None
        try:
            res = apply_async_staleness_decay(
                [float(x) for x in lags],
                [float(x) for x in advs],
                seq_kls=seq_kls,
                half_life=float(body.get("half_life", 2.0)),
                max_lag=float(body.get("max_lag", 4.0)),
                kl_decay=float(body.get("kl_decay", 1.0)),
                min_weight=float(body.get("min_weight", 0.05)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_async_staleness",
            source="studio_api",
            tool="studio_async_staleness",
            summary=(
                f"Async Staleness: {payload['verdict']} · retained={payload['retained_count']}/{payload['num_samples']} · "
                f"ESS={payload['staleness_ess_ratio']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/moe-router-health")
    async def post_rl_moe_router_health(request: Request) -> dict[str, Any]:
        from ..training.async_and_moe import assess_moe_router_health

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        probs = body.get("router_probs")
        if not isinstance(probs, list) or not probs:
            raise HTTPException(
                status_code=400,
                detail="router_probs must be a non-empty 2D [T, E] array.",
            )
        raw_mask = body.get("mask")
        mask = [float(x) for x in raw_mask] if isinstance(raw_mask, list) else None
        try:
            res = assess_moe_router_health(
                probs,
                mask=mask,
                top_k=int(body.get("top_k", 2)),
                aux_loss_coef=float(body.get("aux_loss_coef", 0.01)),
                collapse_gini_threshold=float(
                    body.get("collapse_gini_threshold", 0.45)
                ),
                dead_expert_ratio=float(body.get("dead_expert_ratio", 0.05)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_moe_router_health",
            source="studio_api",
            tool="studio_moe_router_health",
            summary=(
                f"MoE Router ({payload['num_experts']} experts): {payload['verdict']} · "
                f"aux={payload['aux_loss_raw']:.3f} · gini={payload['load_gini']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/reasoning-budget")
    async def post_rl_reasoning_budget(request: Request) -> dict[str, Any]:
        from ..training.reasoning_and_speculative import evaluate_reasoning_budget

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        thinking = body.get("thinking_tokens")
        if not isinstance(thinking, list) or not thinking:
            raise HTTPException(
                status_code=400,
                detail="thinking_tokens must be a non-empty list.",
            )
        raw_ans = body.get("answer_tokens")
        raw_rew = body.get("rewards")
        raw_bud = body.get("target_budgets")
        try:
            res = evaluate_reasoning_budget(
                [float(x) for x in thinking],
                answer_tokens=(
                    [float(x) for x in raw_ans] if isinstance(raw_ans, list) else None
                ),
                rewards=(
                    [float(x) for x in raw_rew] if isinstance(raw_rew, list) else None
                ),
                target_budgets=(
                    [float(x) for x in raw_bud] if isinstance(raw_bud, list) else None
                ),
                default_budget=float(body.get("default_budget", 1024.0)),
                overthink_ratio_threshold=float(
                    body.get("overthink_ratio_threshold", 1.25)
                ),
                efficiency_bonus_weight=float(
                    body.get("efficiency_bonus_weight", 0.15)
                ),
                pass_threshold=float(body.get("pass_threshold", 0.5)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_reasoning_budget",
            source="studio_api",
            tool="studio_reasoning_budget",
            summary=(
                f"Reasoning Budget: {payload['verdict']} · util={payload['mean_utilization']:.2f} · "
                f"rec_budget={payload['recommended_budget']:.0f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/speculative-gate")
    async def post_rl_speculative_gate(request: Request) -> dict[str, Any]:
        from ..training.reasoning_and_speculative import assess_speculative_rollout

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        acc = body.get("accepted_tokens")
        prop = body.get("proposed_tokens")
        if not isinstance(acc, list) or not isinstance(prop, list) or not acc:
            raise HTTPException(
                status_code=400,
                detail="accepted_tokens and proposed_tokens must be non-empty lists.",
            )
        raw_d = body.get("draft_step_ms")
        raw_t = body.get("target_verify_ms")
        raw_kl = body.get("draft_kl_divs")
        try:
            res = assess_speculative_rollout(
                [float(x) for x in acc],
                [float(x) for x in prop],
                draft_step_ms=(
                    [float(x) for x in raw_d] if isinstance(raw_d, list) else None
                ),
                target_verify_ms=(
                    [float(x) for x in raw_t] if isinstance(raw_t, list) else None
                ),
                draft_kl_divs=(
                    [float(x) for x in raw_kl] if isinstance(raw_kl, list) else None
                ),
                target_cost_ratio=float(body.get("target_cost_ratio", 4.0)),
                min_acceptance_rate=float(body.get("min_acceptance_rate", 0.45)),
                min_speedup=float(body.get("min_speedup", 1.20)),
                max_draft_kl=float(body.get("max_draft_kl", 0.25)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_speculative_gate",
            source="studio_api",
            tool="studio_speculative_gate",
            summary=(
                f"Speculative Gate: {payload['verdict']} · acc={payload['mean_acceptance_rate']:.2f} · "
                f"speedup={payload['realized_speedup']:.2f}x · K={payload['recommended_draft_k']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/kv-cache-schedule")
    async def post_rl_kv_cache_schedule(request: Request) -> dict[str, Any]:
        from ..training.kv_and_multi_agent import schedule_kv_cache_rollouts

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        prompts = body.get("prompt_tokens")
        comps = body.get("completion_tokens")
        if not isinstance(prompts, list) or not isinstance(comps, list) or not prompts:
            raise HTTPException(
                status_code=400,
                detail="prompt_tokens and completion_tokens must be non-empty lists.",
            )
        raw_g = body.get("prefix_group_ids")
        try:
            res = schedule_kv_cache_rollouts(
                [float(x) for x in prompts],
                [float(x) for x in comps],
                prefix_group_ids=(
                    [int(x) for x in raw_g] if isinstance(raw_g, list) else None
                ),
                kv_bytes_per_token=float(body.get("kv_bytes_per_token", 131072.0)),
                kv_budget_gb=float(body.get("kv_budget_gb", 32.0)),
                warn_utilization=float(body.get("warn_utilization", 0.75)),
                critical_utilization=float(body.get("critical_utilization", 0.90)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_kv_cache_schedule",
            source="studio_api",
            tool="studio_kv_cache_schedule",
            summary=(
                f"KV Schedule: {payload['verdict']} · eff_util={payload['effective_utilization']:.2f} · "
                f"saved={payload['prefix_sharing_ratio'] * 100.0:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/multi-agent-credit")
    async def post_rl_multi_agent_credit(request: Request) -> dict[str, Any]:
        from ..training.kv_and_multi_agent import attribute_multi_agent_credit

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        local_r = body.get("agent_local_rewards")
        if not isinstance(local_r, list) or not local_r:
            raise HTTPException(
                status_code=400,
                detail="agent_local_rewards must be a non-empty list.",
            )
        dep_mat = body.get("dependency_matrix")
        costs = body.get("agent_token_costs")
        try:
            res = attribute_multi_agent_credit(
                [float(x) for x in local_r],
                dependency_matrix=dep_mat if isinstance(dep_mat, list) else None,
                team_reward=float(body.get("team_reward", 1.0)),
                agent_token_costs=(
                    [float(x) for x in costs] if isinstance(costs, list) else None
                ),
                dependency_prop_alpha=float(body.get("dependency_prop_alpha", 0.50)),
                team_weight=float(body.get("team_weight", 0.60)),
                free_rider_threshold=float(body.get("free_rider_threshold", 0.05)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_multi_agent_credit",
            source="studio_api",
            tool="studio_multi_agent_credit",
            summary=(
                f"Multi-Agent Credit ({payload['num_agents']} agents): {payload['verdict']} · "
                f"gini={payload['credit_gini']:.3f} · free_riders={payload['free_rider_indices']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/context-compaction")
    async def post_rl_context_compaction(request: Request) -> dict[str, Any]:
        from ..training.context_and_lora_plasticity import plan_context_compaction

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        turn_toks = body.get("turn_tokens")
        if not isinstance(turn_toks, list) or not turn_toks:
            raise HTTPException(
                status_code=400,
                detail="turn_tokens must be a non-empty list.",
            )
        raw_rew = body.get("turn_reward_signals")
        raw_nov = body.get("turn_novelty_scores")
        raw_pin = body.get("pinned_mask")
        try:
            res = plan_context_compaction(
                [float(x) for x in turn_toks],
                turn_reward_signals=(
                    [float(x) for x in raw_rew] if isinstance(raw_rew, list) else None
                ),
                turn_novelty_scores=(
                    [float(x) for x in raw_nov] if isinstance(raw_nov, list) else None
                ),
                pinned_mask=(
                    [bool(x) for x in raw_pin] if isinstance(raw_pin, list) else None
                ),
                context_budget_tokens=float(body.get("context_budget_tokens", 32768.0)),
                recency_decay=float(body.get("recency_decay", 0.85)),
                pin_recent_turns=int(body.get("pin_recent_turns", 2)),
                min_signal_retention=float(body.get("min_signal_retention", 0.70)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_context_compaction",
            source="studio_api",
            tool="studio_context_compaction",
            summary=(
                f"Context Compaction ({payload['num_turns']} turns): {payload['verdict']} · "
                f"freed={payload['compression_ratio'] * 100.0:.1f}% · "
                f"signal={payload['retained_signal_ratio'] * 100.0:.1f}%"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/lora-plasticity")
    async def post_rl_lora_plasticity(request: Request) -> dict[str, Any]:
        from ..training.context_and_lora_plasticity import audit_lora_plasticity

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        svs = body.get("singular_values")
        if not isinstance(svs, list) or not svs:
            raise HTTPException(
                status_code=400,
                detail="singular_values must be a non-empty 2D list.",
            )
        raw_dn = body.get("delta_norms")
        raw_bn = body.get("base_norms")
        raw_sens = body.get("anchor_sensitivities")
        raw_nom = body.get("nominal_ranks")
        try:
            res = audit_lora_plasticity(
                svs,
                delta_norms=(
                    [float(x) for x in raw_dn] if isinstance(raw_dn, list) else None
                ),
                base_norms=(
                    [float(x) for x in raw_bn] if isinstance(raw_bn, list) else None
                ),
                anchor_sensitivities=(
                    [float(x) for x in raw_sens] if isinstance(raw_sens, list) else None
                ),
                nominal_ranks=(
                    [float(x) for x in raw_nom] if isinstance(raw_nom, list) else None
                ),
                rank_saturation_threshold=float(
                    body.get("rank_saturation_threshold", 0.85)
                ),
                max_relative_update=float(body.get("max_relative_update", 0.15)),
                max_forgetting_drift=float(body.get("max_forgetting_drift", 0.20)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_lora_plasticity",
            source="studio_api",
            tool="studio_lora_plasticity",
            summary=(
                f"LoRA Plasticity ({payload['num_layers']} layers): {payload['verdict']} · "
                f"drift={payload['forgetting_risk_score']:.3f} · "
                f"lr_scale={payload['recommended_lr_scale']:.2f}x"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/reward-hacking-audit")
    async def post_rl_reward_hacking_audit(request: Request) -> dict[str, Any]:
        from ..training.reward_hacking_and_tool_sla import audit_reward_hacking

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        proxy_r = body.get("proxy_rewards")
        resp_l = body.get("response_lengths")
        if not isinstance(proxy_r, list) or not isinstance(resp_l, list) or not proxy_r:
            raise HTTPException(
                status_code=400,
                detail="proxy_rewards and response_lengths must be non-empty lists.",
            )
        raw_gold = body.get("gold_rewards")
        raw_rep = body.get("repetition_ratios")
        try:
            res = audit_reward_hacking(
                [float(x) for x in proxy_r],
                [float(x) for x in resp_l],
                gold_rewards=(
                    [float(x) for x in raw_gold] if isinstance(raw_gold, list) else None
                ),
                repetition_ratios=(
                    [float(x) for x in raw_rep] if isinstance(raw_rep, list) else None
                ),
                max_length_corr=float(body.get("max_length_corr", 0.45)),
                max_goodhart_gap=float(body.get("max_goodhart_gap", 0.20)),
                max_repetition_rate=float(body.get("max_repetition_rate", 0.35)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_reward_hacking_audit",
            source="studio_api",
            tool="studio_reward_hacking_audit",
            summary=(
                f"Reward Hacking Audit ({payload['num_samples']} samples): {payload['verdict']} · "
                f"len_corr={payload['spearman_length_corr']:.3f} · "
                f"grad_scale={payload['recommended_grad_scale']:.2f}x"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/tool-sla-routing")
    async def post_rl_tool_sla_routing(request: Request) -> dict[str, Any]:
        from ..training.reward_hacking_and_tool_sla import route_tool_sla_budget

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        lats = body.get("tool_latencies_ms")
        if not isinstance(lats, list) or not lats:
            raise HTTPException(
                status_code=400,
                detail="tool_latencies_ms must be a non-empty 2D list.",
            )
        raw_succ = body.get("tool_success_flags")
        raw_costs = body.get("tool_costs_usd")
        raw_lifts = body.get("tool_reward_lifts")
        try:
            res = route_tool_sla_budget(
                lats,
                tool_success_flags=raw_succ if isinstance(raw_succ, list) else None,
                tool_costs_usd=(
                    [float(x) for x in raw_costs]
                    if isinstance(raw_costs, list)
                    else None
                ),
                tool_reward_lifts=(
                    [float(x) for x in raw_lifts]
                    if isinstance(raw_lifts, list)
                    else None
                ),
                sla_p95_ms=float(body.get("sla_p95_ms", 1500.0)),
                max_error_rate=float(body.get("max_error_rate", 0.15)),
                budget_usd_per_episode=float(body.get("budget_usd_per_episode", 0.10)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_tool_sla_routing",
            source="studio_api",
            tool="studio_tool_sla_routing",
            summary=(
                f"Tool SLA Routing ({payload['num_tools']} tools): {payload['verdict']} · "
                f"open={payload['open_circuit_indices']} · best=#{payload['best_value_tool_index']}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/trajectory-diversity")
    async def post_rl_trajectory_diversity(request: Request) -> dict[str, Any]:
        from ..training.diversity_and_curriculum import audit_trajectory_diversity

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        embs = body.get("trajectory_embeddings")
        if not isinstance(embs, list) or not embs:
            raise HTTPException(
                status_code=400,
                detail="trajectory_embeddings must be a non-empty 2D list.",
            )
        raw_rew = body.get("trajectory_rewards")
        try:
            res = audit_trajectory_diversity(
                embs,
                trajectory_rewards=(
                    [float(x) for x in raw_rew] if isinstance(raw_rew, list) else None
                ),
                dup_sim_threshold=float(body.get("dup_sim_threshold", 0.92)),
                collapse_dup_fraction=float(body.get("collapse_dup_fraction", 0.50)),
                min_effective_diversity=float(
                    body.get("min_effective_diversity", 0.35)
                ),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_trajectory_diversity",
            source="studio_api",
            tool="studio_trajectory_diversity",
            summary=(
                f"Trajectory Diversity ({payload['unique_count']}/{payload['num_trajectories']} unique): "
                f"{payload['verdict']} · temp_scale={payload['recommended_temp_scale']:.2f}x"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/rl/curriculum-frontier")
    async def post_rl_curriculum_frontier(request: Request) -> dict[str, Any]:
        from ..training.diversity_and_curriculum import schedule_curriculum_frontier

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        prs = body.get("task_pass_rates")
        if not isinstance(prs, list) or not prs:
            raise HTTPException(
                status_code=400,
                detail="task_pass_rates must be a non-empty list.",
            )
        raw_rv = body.get("task_reward_vars")
        raw_att = body.get("task_attempts")
        raw_st = body.get("task_staleness_rounds")
        try:
            res = schedule_curriculum_frontier(
                [float(x) for x in prs],
                task_reward_vars=(
                    [float(x) for x in raw_rv] if isinstance(raw_rv, list) else None
                ),
                task_attempts=(
                    [float(x) for x in raw_att] if isinstance(raw_att, list) else None
                ),
                task_staleness_rounds=(
                    [float(x) for x in raw_st] if isinstance(raw_st, list) else None
                ),
                mastery_threshold=float(body.get("mastery_threshold", 0.90)),
                stuck_threshold=float(body.get("stuck_threshold", 0.05)),
                min_attempts_for_retire=float(body.get("min_attempts_for_retire", 4.0)),
                exploration_floor=float(body.get("exploration_floor", 0.02)),
            )
            payload = res.to_dict()
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt = _rt()
        rt.events.publish(
            "rl_curriculum_frontier",
            source="studio_api",
            tool="studio_curriculum_frontier",
            summary=(
                f"Curriculum Frontier ({payload['num_tasks']} tasks): {payload['verdict']} · "
                f"info_gain={payload['expected_info_gain']:.3f}"
            ),
            mutated=False,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.get("/rl/control")
    async def get_rl_control() -> dict[str, Any]:
        return {"control": dict(_rt().rl_control_state)}

    @api.post("/rl/control")
    async def post_rl_control(request: Request) -> dict[str, Any]:
        from datetime import datetime, timezone

        rt = _rt()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        action = str(body.get("action") or "").strip().lower()
        if action not in ("pause", "resume", "rollback"):
            raise HTTPException(
                status_code=400,
                detail="action must be one of 'pause', 'resume', or 'rollback'.",
            )
        status_map = {
            "pause": "paused",
            "resume": "running",
            "rollback": "rollback_requested",
        }
        rt.rl_control_state = {
            "status": status_map[action],
            "last_action": action,
            "run_name": str(
                body.get("run_name") or rt.rl_control_state.get("run_name") or ""
            ),
            "reason": str(body.get("reason") or ""),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        rt.events.publish(
            "rl_control",
            source="studio_cockpit",
            tool="studio_rl_control",
            summary=f"RL Control → {action.upper()} ({rt.rl_control_state['status']})",
            mutated=False,
            pulse="backprop" if action == "rollback" else "",
            payload=dict(rt.rl_control_state),
        )
        return {"ok": True, "control": dict(rt.rl_control_state)}

    @api.post("/rl/plan")
    async def post_rl_plan(request: Request) -> dict[str, Any]:
        from ..training.rl_blueprint import RLBlueprintConfig, build_cloud_launch_plan

        rt = _rt()
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        allowed = {
            "name",
            "model",
            "algorithm",
            "env",
            "reward_fn",
            "cloud",
            "gpus",
            "gpu_type",
            "use_lora",
            "lora_rank",
            "lora_alpha",
            "chunked_loss_chunk_size",
            "use_checkpointing",
            "dynamic_sampling",
            "disaggregated_rollouts",
            "surgical_warm_start",
            "online_hacking_guard",
            "max_steps",
            "group_size",
            "kl_coef",
            "live_vllm_endpoint",
            "mcp_endpoint",
            "fp8_rollout_tis_clip",
            "moe_aux_loss_coef",
        }
        filtered = {k: v for k, v in body.items() if k in allowed}
        try:
            cfg = RLBlueprintConfig(**filtered)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return build_cloud_launch_plan(cfg, workspace_root=rt.inspector.workspace_root)

    @api.post("/rl/sandbox-pool")
    async def post_rl_sandbox_pool(request: Request) -> dict[str, Any]:
        from ..core.sandbox_pool import MultiDomainSandboxPool, SandboxEpisodeSpec
        from ..core.trajectory import ConversationTurn
        from ..training.turn_credit import compute_turn_level_advantages

        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        domains = body.get("domains") or ["commerce", "coding", "sql"]
        include_failure_pairs = bool(body.get("include_failure_pairs", True))
        max_concurrency = max(1, min(16, int(body.get("max_concurrency", 6))))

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
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported sandbox domain {d!r}; expected commerce, coding, "
                        "sql, rest_api, docker_code, web_agent, or client_matter."
                    ),
                )

        async def _ref_policy(
            obs: str, meta: dict[str, Any], turn_idx: int
        ) -> ConversationTurn:
            if meta["scenario"].get("simulate_fail"):
                return ConversationTurn(
                    role="assistant", content="I cannot verify this request."
                )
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
                    role="assistant", content="All coding assertions passed."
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
                    role="assistant",
                    content="Return submitted with confirmation RMA-ORD-77701.",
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
        res = await pool.run_batch(specs, _ref_policy, normalize_per_domain=True)
        rt = _rt()
        episodes = list(res.get("episodes") or [])
        # Compute real multi-turn PRM credit across the batch using turn_process_rewards
        credit_inputs = [
            {
                "turn_process_rewards": [
                    float(x)
                    for x in (ep.get("turn_process_rewards") or [ep.get("reward", 0.0)])
                ],
                "terminal_reward": float(ep.get("reward", 0.0)),
            }
            for ep in episodes
        ]
        turn_credits = (
            compute_turn_level_advantages(credit_inputs) if credit_inputs else []
        )
        for ep, tc in zip(episodes, turn_credits, strict=False):
            turns_raw = ep.get("turn_process_rewards") or [ep.get("reward", 0.0)]
            turns = [
                {
                    "turn": idx + 1,
                    "process_reward": round(float(tr), 4),
                    "credit": round(float(adv), 4),
                }
                for idx, (tr, adv) in enumerate(
                    zip(turns_raw, tc.turn_advantages, strict=False)
                )
            ]
            rt.store.record_rl_trajectory(
                {
                    "trajectory_id": str(ep.get("episode_id") or ""),
                    "run_name": "sandbox-pool",
                    "domain": str(ep.get("domain") or "general"),
                    "verified": bool(ep.get("verified")),
                    "terminal_reward": float(ep.get("reward", 0.0)),
                    "normalized_advantage": float(ep.get("normalized_advantage", 0.0)),
                    "turns": turns,
                }
            )
        return res

    @api.post("/rl/trajectories")
    async def post_rl_trajectory(request: Request) -> dict[str, Any]:
        from ..training.turn_credit import compute_turn_level_advantages

        rt = _rt()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Payload must be a JSON object."
            )
        record = dict(body)
        turns = list(record.get("turns") or [])
        if turns and not any("credit" in t for t in turns if isinstance(t, dict)):
            prms = [
                float(t.get("process_reward", 0.0))
                for t in turns
                if isinstance(t, dict)
            ]
            term_r = float(record.get("terminal_reward", record.get("reward", 0.0)))
            credits = compute_turn_level_advantages(
                [{"turn_process_rewards": prms, "terminal_reward": term_r}]
            )
            if credits:
                for t, adv in zip(turns, credits[0].turn_advantages, strict=False):
                    if isinstance(t, dict):
                        t["credit"] = round(float(adv), 4)
            record["turns"] = turns

        rt.store.record_rl_trajectory(record)
        rt.events.publish(
            "rl_trajectory",
            source="rl_trainer",
            tool="studio_query_rl_trajectories",
            summary=(
                f"Trajectory {record.get('trajectory_id', 'traj')} "
                f"({record.get('domain', 'general')}, verified={bool(record.get('verified'))})"
            ),
            mutated=False,
            pulse="forward",
            payload=record,
        )
        return {"accepted": True, "trajectory": record}

    @api.get("/rl/trajectories")
    async def get_rl_trajectories(
        run_name: str | None = Query(None),
        domain: str | None = Query(None),
        failed_only: bool = Query(False),
        limit: int = Query(30, ge=1, le=200),
    ) -> dict[str, Any]:
        rt = _rt()
        rows = rt.store.query_rl_trajectories(
            run_name=run_name,
            domain=domain,
            failed_only=failed_only,
            limit=limit,
        )
        return {"count": len(rows), "trajectories": rows}

    @api.post("/rl/compile-sandbox")
    async def post_rl_compile_sandbox(request: Request) -> dict[str, Any]:
        from ..core.trace_sandbox_compiler import (
            ProductionTraceRecord,
            compile_traces_to_bundle,
            demo_production_traces,
        )

        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        rt = _rt()
        raw_traces = body.get("traces")
        use_demo = bool(body.get("demo", not raw_traces))
        min_separation = float(body.get("min_separation", 0.25))
        max_steps = max(2, min(64, int(body.get("max_steps", 12))))
        include_failed = bool(body.get("include_failed", False))
        require_canary_pass = bool(body.get("require_canary_pass", True))
        subdir = str(body.get("output_subdir") or "compiled_sandboxes").strip()
        if not subdir or ".." in Path(subdir).parts or Path(subdir).is_absolute():
            raise HTTPException(
                status_code=400,
                detail="output_subdir must be a relative path without parent traversal.",
            )

        out_dir = (
            Path(rt.inspector.workspace_root).resolve()
            / "outputs"
            / "weight_studio_exports"
            / subdir
        )
        try:
            if use_demo or not raw_traces:
                records = demo_production_traces()
            else:
                if not isinstance(raw_traces, list):
                    raise ValueError("traces must be a list of trace objects.")
                records = [
                    ProductionTraceRecord.from_dict(r, default_id=f"trace_{i:04d}")
                    for i, r in enumerate(raw_traces, 1)
                    if isinstance(r, dict)
                ]
            report = compile_traces_to_bundle(
                records,
                out_dir,
                min_separation=min_separation,
                max_steps=max_steps,
                include_failed_traces=include_failed,
                require_canary_pass=require_canary_pass,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = report.to_dict()
        tasks_preview: list[dict[str, Any]] = []
        tasks_file = Path(report.compiled_tasks_path)
        if tasks_file.is_file():
            for raw_line in tasks_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    t_obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(t_obj, dict):
                    continue
                fixtures = t_obj.get("tool_fixtures") or []
                rubric = t_obj.get("rubric") or []
                tool_names = sorted(
                    {
                        str(f.get("tool_name", "")).strip()
                        for f in fixtures
                        if isinstance(f, dict) and str(f.get("tool_name", "")).strip()
                    }
                )
                issue_groups = sorted(
                    {
                        str(c.get("issue_group", "")).strip()
                        for c in rubric
                        if isinstance(c, dict) and str(c.get("issue_group", "")).strip()
                    }
                )
                tasks_preview.append(
                    {
                        "task_id": str(t_obj.get("task_id") or ""),
                        "domain": str(t_obj.get("domain") or "enterprise"),
                        "instruction_preview": str(t_obj.get("instruction") or "")[
                            :120
                        ],
                        "tool_names": tool_names,
                        "criteria_count": len(rubric),
                        "issue_groups": issue_groups,
                    }
                )
        payload["tasks_preview"] = tasks_preview
        rt.last_compiled_sandbox = payload
        rt.events.publish(
            "rl_compile_sandbox",
            source="studio_api",
            tool="studio_compile_sandbox",
            summary=(
                f"Compiled {report.compiled_count} trace(s) into verifiable RL sandboxes "
                f"(canaries_passed={report.all_canaries_passed})"
            ),
            mutated=True,
            pulse="forward",
            payload=payload,
        )
        return payload

    @api.post("/traces/calibration-audit")
    async def traces_calibration_audit(req: CalibrationAuditRequest) -> dict[str, Any]:
        rt = _rt()
        return await asyncio.to_thread(
            rt.traces.audit_reward_calibration,
            samples=req.samples,
            reward_fn=req.reward_fn,
        )

    @api.post("/traces/auto-heal")
    async def traces_auto_heal(req: TraceAutoHealRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            failing = rt.traces.list_traces(limit=100, failing_only=True)
            jsonl_blob = "\n".join(
                json.dumps({"prompt": r["prompt"], "response": r["response"]})
                for r in failing
            )
            res = await asyncio.to_thread(
                rt.healer.run_healing_loop,
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                transcripts_jsonl=jsonl_blob or None,
                reward_fn=req.reward_fn,
                export_format=req.export_format,
                output_name=req.output_name,
            )
            res["ingested_failing_traces"] = len(failing)
            rt.events.publish(
                "trace_auto_heal",
                source="otlp_webhook",
                tool="studio_auto_heal",
                model_id=req.model_id,
                summary=f"Healed {len(failing)} live traces → {(res.get('eval_gate') or {}).get('verdict', 'GO')}",
                mutated=True,
                pulse="backprop",
            )
            return res
        except (KeyError, ValueError, FileNotFoundError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Live Streamable HTTP MCP Endpoint + Real-Time AI-Agent SSE Bus ---

    @api.post("/mcp")
    async def studio_mcp_http(request: Request) -> Response:
        ok, status_code, granted_scope, err_msg = authorize_mcp_request(
            request.headers.get("authorization"), required_scope="read"
        )
        if not ok:
            return JSONResponse(
                status_code=status_code,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32001, "message": err_msg},
                },
            )

        rt = _rt()
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
            )

        if isinstance(body, list):
            responses = []
            for item in body:
                if isinstance(item, dict):
                    resp = await asyncio.to_thread(
                        handle_mcp_jsonrpc, rt, item, granted_scope=granted_scope
                    )
                    if resp is not None:
                        responses.append(resp)
            return JSONResponse(content=responses)

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
                },
            )

        resp = await asyncio.to_thread(
            handle_mcp_jsonrpc, rt, body, granted_scope=granted_scope
        )
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(content=resp)

    @api.get("/events/recent")
    async def studio_recent_events(
        request: Request,
        limit: int = Query(20, ge=1, le=50),
    ) -> dict[str, Any]:
        ok, status_code, _, err_msg = authorize_mcp_request(
            request.headers.get("authorization"), required_scope="read"
        )
        if not ok:
            raise HTTPException(status_code=status_code, detail=err_msg)
        items = _rt().events.recent(limit=limit)
        return {"events": items, "count": len(items)}

    @api.get("/events")
    async def studio_event_stream(request: Request) -> StreamingResponse:
        ok, status_code, _, err_msg = authorize_mcp_request(
            request.headers.get("authorization"), required_scope="read"
        )
        if not ok:
            raise HTTPException(status_code=status_code, detail=err_msg)
        rt = _rt()
        q = rt.events.subscribe()

        async def _stream():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'workspace': str(rt.inspector.workspace_root)})}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
            finally:
                rt.events.unsubscribe(q)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @api.post("/sae/analyze")
    async def sae_analyze(req: SaeAnalyzeRequest) -> dict[str, Any]:
        try:
            return _rt().inference.analyze_sae_features(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                layer_index=req.layer_index,
                top_k=req.top_k,
                clamps=req.clamps,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Managed CLI / Workspace Training Dispatch + Hot-Reload ---

    @api.post("/finetune/dispatch")
    async def finetune_dispatch(req: DispatchRunRequest) -> dict[str, Any]:
        try:
            return await _rt().finetuner.dispatch_training_run(
                req.model_id,
                req.config,
                mode=req.mode,
                checkpoint_id=req.checkpoint_id,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/finetune/dispatch")
    async def finetune_dispatch_list() -> dict[str, Any]:
        return {"runs": _rt().finetuner.list_dispatch_runs()}

    @api.get("/finetune/dispatch/{run_id}")
    async def finetune_dispatch_status(run_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.get_dispatch_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/finetune/dispatch/{run_id}/stop")
    async def finetune_dispatch_stop(run_id: str) -> dict[str, Any]:
        try:
            return _rt().finetuner.stop_dispatch_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Zero-Download Hugging Face HTTP-Range Model Registration ---

    @api.post("/models/register-hf")
    async def register_hf_model(req: RegisterHfRequest) -> dict[str, Any]:
        try:
            summary = _rt().inspector.register_remote_hf_model(
                req.repo_id, revision=req.revision, token=req.token
            )
            return {"model": summary}
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Auto-Sensitivity Profiler & Adaptive Rank/Sparsity Optimizer ---

    @api.post("/models/sensitivity")
    async def model_sensitivity(req: SensitivityRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            overrides = rt.editor.get_overrides(req.model_id, req.checkpoint_id)
            return rt.inspector.profile_layer_sensitivity(
                req.model_id,
                checkpoint_id=req.checkpoint_id,
                overrides=overrides if overrides else None,
                target_compression=req.target_compression,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Live Token-by-Token SSE Inference Streaming ---

    @api.post("/inference/stream")
    async def stream_inference(req: InferenceRequest) -> StreamingResponse:
        rt = _rt()
        try:
            result = rt.inference.run_inference(
                req.model_id,
                req.prompt,
                checkpoint_id=req.checkpoint_id,
                system_prompt=req.system_prompt,
                temperature=req.temperature,
                top_p=req.top_p,
                max_tokens=req.max_tokens,
                seed=req.seed,
                compare_base=req.compare_base,
                causal_patches=req.causal_patches,
                steering=req.steering,
                endpoint_url=req.endpoint_url,
                api_key=req.api_key,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _tok_stream():
            tokens = result["active"].get("tokens") or []
            for tok in tokens:
                yield f"data: {json.dumps({'type': 'token', 'token': tok})}\n\n"
                await asyncio.sleep(0.018)
            yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"

        return StreamingResponse(_tok_stream(), media_type="text/event-stream")

    # --- External Trainer Telemetry Sync (trainer_state.json / W&B / JSONL) ---

    @api.get("/finetune/telemetry-sources")
    async def telemetry_sources() -> dict[str, Any]:
        srcs = _rt().finetuner.list_telemetry_sources()
        return {"sources": srcs, "count": len(srcs)}

    @api.post("/finetune/sync-telemetry")
    async def sync_telemetry(req: SyncTelemetryRequest) -> dict[str, Any]:
        try:
            return _rt().finetuner.sync_external_telemetry(req.path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Shareable Single-File Interactive HTML PR Report ---

    @api.post("/report/html")
    async def export_html_report(req: ReportHtmlRequest) -> Response:
        from .report_exporter import build_standalone_html_report

        rt = _rt()
        try:
            overrides = rt.editor.get_overrides(req.model_id, req.checkpoint_id)
            struct = rt.inspector.get_model_structure(
                req.model_id,
                req.checkpoint_id,
                overrides=overrides if overrides else None,
            )
            history = rt.editor.get_history(req.model_id, req.checkpoint_id)
            recipe = rt.editor.export_recipe(req.model_id, req.checkpoint_id)
            eval_rep = (
                rt.inference.run_batch_eval(
                    req.model_id, checkpoint_id=req.checkpoint_id, max_cases=6
                )
                if req.include_eval
                else None
            )
            sens_rep = (
                rt.inspector.profile_layer_sensitivity(
                    req.model_id,
                    checkpoint_id=req.checkpoint_id,
                    overrides=overrides if overrides else None,
                )
                if req.include_sensitivity
                else None
            )
            t_detail = None
            if req.tensor_name:
                try:
                    edited = rt.editor.get_edited_tensor(
                        req.model_id, req.tensor_name, req.checkpoint_id
                    )
                    t_detail = rt.inspector.inspect_tensor_detail(
                        req.model_id,
                        req.tensor_name,
                        checkpoint_id=req.checkpoint_id,
                        resolution=32,
                        edited_array=edited,
                        include_svd=False,
                    )
                except (KeyError, FileNotFoundError):
                    t_detail = None

            html_doc = build_standalone_html_report(
                model_summary=struct["model"],
                structure_summary=struct["summary"],
                layers=struct["layers"],
                edit_history=history,
                recipe=recipe,
                eval_report=eval_rep,
                sensitivity_report=sens_rep,
                tensor_detail=t_detail,
            )
            return Response(
                content=html_doc,
                media_type="text/html; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="stateset-weight-studio-report.html"'
                },
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


def mount_studio_ui(app: FastAPI, *, runtime: StudioRuntime | None = None) -> None:
    """Mount the Weight Studio API router, ingress security middleware, and 3D browser UI."""
    ingress_cfg = get_studio_ingress_config()
    if ingress_cfg["cors_origins"]:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(ingress_cfg["cors_origins"]),
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Mcp-Session-Id"],
        )

    limiter = SlidingWindowRateLimiter(window_seconds=60.0)

    @app.middleware("http")
    async def studio_ingress_guard(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/weight-studio"):
            cfg = get_studio_ingress_config()
            content_len_raw = request.headers.get("content-length")
            if content_len_raw:
                try:
                    if int(content_len_raw) > int(cfg["max_body_bytes"]):
                        return JSONResponse(
                            status_code=413,
                            content={
                                "detail": (
                                    f"Request body exceeds limit of {cfg['max_body_bytes']} bytes "
                                    "(configure STATESET_STUDIO_MAX_BODY_BYTES)."
                                )
                            },
                        )
                except ValueError:
                    pass

            rpm = int(cfg["rate_limit_rpm"])
            if rpm > 0:
                client_ip = (
                    request.client.host if request.client is not None else "unknown"
                )
                allowed, retry_after = limiter.allow(client_ip, rpm)
                if not allowed:
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": str(retry_after)},
                        content={
                            "detail": (
                                f"Rate limit exceeded ({rpm} req/min). "
                                f"Retry after {retry_after}s."
                            )
                        },
                    )
        return await call_next(request)

    app.include_router(build_studio_router(runtime))

    if STATIC_DIR.is_dir():
        app.mount(
            "/studio/static",
            StaticFiles(directory=str(STATIC_DIR)),
            name="weight-studio-static",
        )

        @app.get("/studio", include_in_schema=False)
        @app.get("/studio/", include_in_schema=False)
        async def studio_index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))


def create_studio_app(workspace_root: Path | None = None) -> FastAPI:
    """Create a standalone FastAPI application serving the 3D Weight Studio."""
    runtime = StudioRuntime(workspace_root=workspace_root)
    app = FastAPI(
        title="StateSet 3D Weight Studio",
        description="Interactive 3D neural weight explorer, surgical editor, finetuning workbench & inference playground.",
        version="2.0.0",
    )
    mount_studio_ui(app, runtime=runtime)

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app
