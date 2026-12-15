"""Curated Golden-Path Facade for the StateSet Open-Weight RL Control Plane.

Provides a narrow, zero-eager-``torch`` entry point exposing the production-grade
open-weight RL primitives without needing to navigate experimental research
modules or provider-specific internals:

- **Objectives & Losses:** ``PolicyObjective``, ``OBJECTIVES``, ``policy_loss``,
  ``chunked_gather_token_logprobs``, ``chunked_rl_policy_loss``,
  ``fused_linear_logprob_entropy``, ``moe_router_aux_loss``
- **Rollouts & Credit:** ``DisaggregatedRLConfig``, ``DisaggregatedRLRuntime``,
  ``TreeRolloutConfig``, ``TreeRolloutEngine``, ``compute_turn_level_advantages``
- **Verifiable Environments & Curricula:** ``MCPRLEnvironment``,
  ``MultiDomainSandboxPool``, ``SandboxEpisodeSpec``,
  ``AdaptiveDifficultyCurriculum``, ``HierarchicalRubricReward``
- **Safety, Warm-Start & Blueprints:** ``OnlineRewardHackingGuard``,
  ``StudioTelemetryCallback``, ``extract_torch_caa_vector``,
  ``bake_torch_caa_steering``, ``RLBlueprintConfig``, ``build_cloud_launch_plan``

See ``docs/GOLDEN_PATH.md`` for the architecture map separating this core
golden path from optional plugins and experimental research surfaces.
"""

from __future__ import annotations

import importlib
from typing import Any

_GOLDEN_PATH_EXPORTS: dict[str, tuple[str, str]] = {
    # Declarative objectives & memory-efficient kernels
    "OBJECTIVES": ("stateset_agents.training.objectives", "OBJECTIVES"),
    "PolicyObjective": ("stateset_agents.training.objectives", "PolicyObjective"),
    "policy_loss": ("stateset_agents.training.objectives", "policy_loss"),
    "chunked_gather_token_logprobs": (
        "stateset_agents.training.chunked_rl_loss",
        "chunked_gather_token_logprobs",
    ),
    "chunked_model_token_logprobs": (
        "stateset_agents.training.chunked_rl_loss",
        "chunked_model_token_logprobs",
    ),
    "chunked_rl_policy_loss": (
        "stateset_agents.training.chunked_rl_loss",
        "chunked_rl_policy_loss",
    ),
    "fused_linear_logprob_entropy": (
        "stateset_agents.training.chunked_rl_loss",
        "fused_linear_logprob_entropy",
    ),
    "moe_router_aux_loss": (
        "stateset_agents.training.chunked_rl_loss",
        "moe_router_aux_loss",
    ),
    "triton_chunked_logprobs_available": (
        "stateset_agents.training.chunked_rl_loss",
        "triton_chunked_logprobs_available",
    ),
    "liger_fused_linear_ce_available": (
        "stateset_agents.training.chunked_rl_loss",
        "liger_fused_linear_ce_available",
    ),
    # Async disaggregated & tree-structured rollouts + turn credit
    "DisaggregatedRLConfig": (
        "stateset_agents.training.disaggregated_rl",
        "DisaggregatedRLConfig",
    ),
    "DisaggregatedRLRuntime": (
        "stateset_agents.training.disaggregated_rl",
        "DisaggregatedRLRuntime",
    ),
    "TreeRolloutConfig": (
        "stateset_agents.training.tree_rollouts",
        "TreeRolloutConfig",
    ),
    "TreeRolloutEngine": (
        "stateset_agents.training.tree_rollouts",
        "TreeRolloutEngine",
    ),
    "compute_turn_level_advantages": (
        "stateset_agents.training.turn_credit",
        "compute_turn_level_advantages",
    ),
    "expand_turn_advantages_to_tokens": (
        "stateset_agents.training.turn_credit",
        "expand_turn_advantages_to_tokens",
    ),
    # Verifiable MCP environments, rubrics & adaptive curriculum
    "MCPRLEnvironment": ("stateset_agents.core.mcp_rl_env", "MCPRLEnvironment"),
    "MultiDomainSandboxPool": (
        "stateset_agents.core.sandbox_pool",
        "MultiDomainSandboxPool",
    ),
    "SandboxEpisodeSpec": (
        "stateset_agents.core.sandbox_pool",
        "SandboxEpisodeSpec",
    ),
    "AdaptiveDifficultyCurriculum": (
        "stateset_agents.training.adaptive_curriculum",
        "AdaptiveDifficultyCurriculum",
    ),
    "CurriculumTask": (
        "stateset_agents.training.adaptive_curriculum",
        "CurriculumTask",
    ),
    "HierarchicalRubricReward": (
        "stateset_agents.rewards.rubric_reward",
        "HierarchicalRubricReward",
    ),
    # Safety circuit-breaker, rollback telemetry, CAA warm-start & cloud blueprints
    "OnlineRewardHackingGuard": (
        "stateset_agents.training.rl_flywheel_guard",
        "OnlineRewardHackingGuard",
    ),
    "StudioTelemetryCallback": (
        "stateset_agents.training.studio_callback",
        "StudioTelemetryCallback",
    ),
    "extract_torch_caa_vector": (
        "stateset_agents.weight_studio.gpu_surgery",
        "extract_torch_caa_vector",
    ),
    "bake_torch_caa_steering": (
        "stateset_agents.weight_studio.gpu_surgery",
        "bake_torch_caa_steering",
    ),
    "RLBlueprintConfig": (
        "stateset_agents.training.rl_blueprint",
        "RLBlueprintConfig",
    ),
    "build_cloud_launch_plan": (
        "stateset_agents.training.rl_blueprint",
        "build_cloud_launch_plan",
    ),
}

__all__ = sorted(_GOLDEN_PATH_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _GOLDEN_PATH_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
