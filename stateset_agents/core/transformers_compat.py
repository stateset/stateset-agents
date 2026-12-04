"""Compatibility helpers for causal and composite generation checkpoints."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from stateset_agents.core.frontier_models import (
    get_frontier_model,
    require_frontier_training,
)


def load_text_tokenizer(tokenizer_cls: Any, model_name: str, **kwargs: Any) -> Any:
    """Load the checkpoint's text tokenizer, including published Jinja subfolders."""
    try:
        frontier = get_frontier_model(str(model_name))
    except ValueError:
        # A downloaded snapshot keeps the same layout. Exported adapters
        # normally have a self-contained tokenizer at the root instead.
        if (Path(model_name) / "tokenizer-compat" / "chat_template.jinja").is_file():
            kwargs.setdefault("subfolder", "tokenizer-compat")
    else:
        if frontier.tokenizer_subfolder:
            kwargs.setdefault("subfolder", frontier.tokenizer_subfolder)
            if kwargs.get("revision") is None:
                kwargs["revision"] = frontier.revision
    return tokenizer_cls.from_pretrained(model_name, **kwargs)


def generation_compat_kwargs(model: Any) -> dict[str, Any]:
    """Disable the broken hybrid cache for attention-only Granite checkpoints.

    Transformers 5.14 builds a recurrent mask for dense Granite Micro, then
    asks an attention-only cache for Mamba state and raises ValueError. An
    uncached forward avoids that path; hybrid Granite models keep their cache.
    """
    config = getattr(model, "config", None)
    layers = getattr(config, "layer_types", None)
    if (
        getattr(config, "model_type", None) == "granitemoehybrid"
        and isinstance(layers, (list, tuple))
        and layers
        and all(layer in {"attention", "full_attention"} for layer in layers)
    ):
        return {"use_cache": False}
    return {}


def load_generation_model(
    causal_model_cls: Any,
    model_name: str,
    model_kwargs: dict[str, Any],
    *,
    for_training: bool = False,
    local_snapshot: Path | None = None,
) -> tuple[Any, Any]:
    """Load a causal LM, falling back to Transformers' multimodal auto classes.

    Native multimodal repositories such as ``zai-org/GLM-5.3-Flash`` expose a
    causal text stack through a composite conditional-generation model.  They
    are intentionally absent from ``AutoModelForCausalLM``'s mapping, even
    though text-only generation and post-training remain valid.

    Returns the loaded model and the auto-model class that accepted it.  The
    latter lets RL trainers load a matching frozen reference model. Training
    callers set ``for_training=True`` to reject unsupported packed layouts;
    inference preserves the caller's native quantization settings. Pass a
    resolved ``local_snapshot`` to load cached weights with the same architecture.
    """
    try:
        frontier = get_frontier_model(model_name)
    except ValueError:
        frontier = None
    source = str(local_snapshot) if local_snapshot is not None else model_name
    if frontier is not None:
        if for_training:
            require_frontier_training(frontier, generic_loader=True)
        transformers = importlib.import_module("transformers")
        if not frontier.trust_remote_code and not hasattr(
            transformers, frontier.architecture
        ):
            raise RuntimeError(
                f"{frontier.architecture} requires a compatible Transformers runtime; "
                f"install transformers>={frontier.min_transformers_version} with stateset-agents[frontier]"
            )
        model_kwargs = dict(model_kwargs)
        if model_kwargs.get("revision") is None:
            model_kwargs["revision"] = frontier.revision
        if frontier.model_type == "qwen4_moe":
            # AutoModelForCausalLM also accepts Qwen4 but extracts its text stack.
            # Keep the published module paths so adapters reload on the full model.
            model_cls = getattr(transformers, frontier.architecture)
            return model_cls.from_pretrained(source, **model_kwargs), model_cls
    if model_name.startswith("meta-models/Muse-Spark-Open-"):
        transformers = importlib.import_module("transformers")
        if not hasattr(transformers, "MuseSparkForConditionalGeneration"):
            raise RuntimeError(
                "Muse Spark Open requires transformers>=5.20.0; "
                "install stateset-agents[muse-spark] in the training environment"
            )
    try:
        return (
            causal_model_cls.from_pretrained(source, **model_kwargs),
            causal_model_cls,
        )
    except ValueError as causal_exc:
        transformers = importlib.import_module("transformers")
        for class_name in (
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
        ):
            model_cls = getattr(transformers, class_name, None)
            if model_cls is None:
                continue
            try:
                return model_cls.from_pretrained(source, **model_kwargs), model_cls
            except ValueError:
                continue
        raise causal_exc from None


__all__ = ["generation_compat_kwargs", "load_generation_model", "load_text_tokenizer"]
