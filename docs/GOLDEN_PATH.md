# StateSet Open-Weight RL Golden Path (`stateset_agents.rl`)

StateSet Agents ships a broad ecosystem spanning native RL trainers, external
engine adapters, managed GPU providers, 3D Weight Studio, FastAPI serving, and
experimental research modules. New adopters should start with the **curated
Golden Path** exported from `stateset_agents.rl` (zero eager `torch` imports).

```python
from stateset_agents.rl import (
    OBJECTIVES,
    AdaptiveDifficultyCurriculum,
    DisaggregatedRLRuntime,
    MultiDomainSandboxPool,
    OnlineRewardHackingGuard,
    RLBlueprintConfig,
    StudioTelemetryCallback,
    TreeRolloutEngine,
    build_cloud_launch_plan,
    chunked_rl_policy_loss,
    fused_linear_logprob_entropy,
)
```

## Surface Map: Core Golden Path vs. Optional Plugins vs. Experimental

| Tier | Modules | When to Use |
| :--- | :--- | :--- |
| **Core Golden Path** (`stateset_agents.rl`) | `objectives`, `chunked_rl_loss` (chunked + Triton + fused tiled linear), `disaggregated_rl`, `tree_rollouts`, `turn_credit`, `sandbox_pool`, `mcp_rl_env`, `adaptive_curriculum`, `rl_flywheel_guard`, `studio_callback`, `gpu_surgery`, `rl_blueprint`, `rubric_reward` | Default production open-weight RL loop for multi-turn tool-using agents. |
| **Serving & Interfaces** | `stateset_agents.api` (FastAPI `/v1/messages`, `/v1/chat/completions`), `stateset_agents.mcp_server` (39 tools), `stateset_agents.weight_studio` (3D RL Cockpit), `@stateset/agents` TypeScript SDK | Serving trained policies, live telemetry inspection, and agentic MCP control. |
| **Optional Engine & Provider Plugins** | `stateset_agents.training.adapters` (`nemo_rl`, `openrlhf`, `verl`), `stateset_agents.remote` (`river`, `tinker`, `runpod`, `modal`, `fireworks`, `coreweave`, `nebius`), `rust_core` | Delegating training to specialized GPU clusters or managed remote autograd. |
| **Experimental Research** | `stateset_agents.experimental`, `offline_rl_*`, `sim_to_real`, `continual_learning`, `auto_research`, `vapo_trainer` | Research prototyping; APIs may change across patch releases (see `contracts/component_maturity_v1.json`). |

## Zero-Full-Logit Fused Tiled Loss + Tree Rollouts Example

```python
from stateset_agents.rl import (
    TreeRolloutConfig,
    TreeRolloutEngine,
    chunked_rl_policy_loss,
)

# 1. Prefix-branched multi-turn rollouts with automatic vLLM prefix caching metrics
tree = TreeRolloutEngine(
    TreeRolloutConfig(branch_factor=4, branch_at_turn=1, advantage_mode="group_mean")
)

# 2. Zero-full-logit fused tiled linear+logprob+entropy loss (peak O(C * vocab_block_size))
loss_out = chunked_rl_policy_loss(
    hidden_states,
    lm_head_weight,
    input_ids,
    response_mask,
    old_logprobs,
    advantages,
    algorithm="dr_cispo",
    chunk_size=256,
    vocab_block_size=4096,
)
assert loss_out["kernel_backend"] == "fused_tiled_linear"
```
