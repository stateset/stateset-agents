# Controlled Multi-Model Closed-Universe RL Stack

This guide documents the complete fine-tuning & controlled closed-universe legal/enterprise RL stack built into `stateset-agents`:
- **Environments:** [client_matter_sandbox.py](../stateset_agents/core/client_matter_sandbox.py) (7th domain in `MultiDomainSandboxPool` and `river_mcp_sandbox_factory`)
- **Reward:** [rubric_reward.py](../stateset_agents/rewards/rubric_reward.py) (`HierarchicalRubricReward`, `LLMRubricJudge`, `DeterministicRubricJudge`, enforced `length_penalty = 0.0`)
- **Optimization:** Rank-64 LoRA + **`dr_cispo`** (`CISPO` per-token clipped importance weights + `Dr. GRPO` unscaled group-mean advantage & constant-length token-sum loss normalization) in [objectives.py](../stateset_agents/training/objectives.py), [chunked_rl_loss.py](../stateset_agents/training/chunked_rl_loss.py), and [river_rl.py](../stateset_agents/remote/river_rl.py)
- **5-Model Frontier Fine-Tuning (SFT + RL):** [frontier_rl.py](../stateset_agents/training/frontier_rl.py), [frontier_models.py](../stateset_agents/core/frontier_models.py), [muse_spark.py](../stateset_agents/training/muse_spark.py), [nemotron_vl.py](../stateset_agents/training/nemotron_vl.py), [tinker.py](../stateset_agents/remote/tinker.py), and [tinker_rl.py](../stateset_agents/remote/tinker_rl.py)
- **Production Trace-to-Sandbox Compiler:** [trace_sandbox_compiler.py](../stateset_agents/core/trace_sandbox_compiler.py) (CLI, REST, stdio MCP, Streamable HTTP MCP, and `@stateset/agents` TypeScript SDK parity)
- **Native Rust Accelerator (`stateset_rl_core` v0.14.0 — 30-Kernel Milestone):** [rust_accelerator.py](../stateset_agents/core/rust_accelerator.py) and [rust_core/](../rust_core/) (30 Rayon-parallel kernels: Dr. GRPO, CISPO, hierarchical binary rubric scoring, VAPO GAE, Schulman k1/k2/k3 KL, Kish ESS ratio stats, GiGPO step-level credit, multi-turn token advantage expansion, OPD reverse-KL distillation, TreeRPO branching credit, entropy-guided fork-point selection, unbiased `pass@k` / τ-bench `pass^k`, DAPO soft overlong shaping, token-entropy collapse + clip-asymmetry diagnostics, Primal-Dual Lagrangian constrained rewards, multi-objective Pareto frontier ranks + NSGA-II crowding distances, CVaR tail-risk advantages, Best-of-N test-time scaling + ECE/Brier/AURC calibration, Bradley-Terry Elo arena ratings with Fisher 95% CIs, paired SplitMix64 bootstrap promotion gating, DPO/SimPO/ORPO/IPO preference optimization losses + analytical gradients, Verifier Ensemble Meta-Judge reliability-weighted consensus, PRM multi-step beam scoring with online early pruning, FP8/MXFP4 rollout-vs-BF16 trainer mismatch calibration with Truncated Importance Sampling, disaggregated async policy-lag staleness decay + hard lag gating, MoE expert router load-balancing aux loss + collapse detection, adaptive reasoning-budget thinking-token efficiency control, speculative draft-verify rollout speedup + KL gating, PagedAttention KV-cache prefix-sharing & memory pressure scheduling, and multi-agent tool-dependency credit attribution)
- **Controlled Study, Sweep & Appendix:** [controlled_study.py](../stateset_agents/training/controlled_study.py)
- **Local Verification Evidence Pack:** [benchmark_results/controlled_frontier_rl/README.md](../benchmark_results/controlled_frontier_rl/README.md)

## 1. Environments — Closed-Universe Client Matter Sandboxes

Each `ClientMatterTask` places an agent inside a self-contained client matter workspace containing both **key controlling documents** and **peripheral distractor documents**, accessible via six confined sandbox tools:

| Tool | Purpose |
| --- | --- |
| `list_matter_files` | Lists flat filenames, categories, and byte/line counts without leaking contents |
| `search_matter` | Case-insensitive keyword/regex search across all documents in the matter |
| `read_document` | Confined line-ranged read (rejects `..`, path separators, and out-of-matter files) |
| `draft_work_product` | Creates or appends to the work-product deliverable (`deliverable.md`) |
| `read_draft` | Inspects the current deliverable revision |
| `signal_complete` | Terminates the episode cleanly (episodes also stop at `max_steps`) |

## 2. Reward — Hierarchical Issue-Group Binary Rubric (`HierarchicalRubricReward`)

- An LLM judge (`LLMRubricJudge`, fail-closed JSON verdict parsing at `T=0.0`) or offline verifier (`DeterministicRubricJudge`) marks every expert rubric criterion strictly binary **pass (`1`) / fail (`0`)**.
- Reward is the weighted sum of three terms with **explicitly zero length penalty** (`length_penalty = 0.0`, enforced fail-closed by `RubricRewardConfig`):

$$
R = w_{\text{criteria}} \cdot \frac{\text{criteria passed}}{\text{total criteria}}
  + w_{\text{groups}} \cdot \frac{\text{issue groups passed in full}}{\text{total issue groups}}
  + w_{\text{all}} \cdot \mathbb{I}[\text{all criteria passed}]
$$

Default weights: `criteria_weight=0.50`, `issue_group_weight=0.35`, `all_pass_bonus=0.15`, `length_penalty=0.0`.

## 3. Optimization — Rank-64 LoRA + CISPO + Dr. GRPO (`dr_cispo`)

Every model trains a **rank-64 LoRA** adapter (`alpha=128`) using the **`dr_cispo`** objective preset:

- **Advantage normalization (Dr. GRPO):** $A_i = R_i - \bar{R}_g$ (reward minus rollout group mean, unscaled — no std division).
- **Loss normalization (Dr. GRPO):** Constant-denominator token-sum normalization (`seq_sum_const` / River & Tinker `normalization="dr_grpo"`), dividing by $B \cdot L_{\max}$ to eliminate response-length bias.
- **Asynchronous importance weight clipping (CISPO):** Per-token detached clipped importance weights (`clip="cispo"`, `is_cap=5.0` / Tinker `loss_fn="cispo"` with `clip_low_threshold`, `clip_high_threshold`, `eps_max=6.0`) to account for asynchronous rollout sampling.

> **River AI LoRA Rank Cap Note:** River's hosted service enforces `MAX_LORA_RANK = 32` (`stateset_agents.remote.river_batches.MAX_LORA_RANK`). Both `FrontierRLConfig` and `validate_study_controls()` fail closed if `lora_rank > 32` is requested on `river`. Use **`distributed_fsdp_vllm`** (for the 4 open-weight checkpoints) and **`tinker`** (for Inkling 2 Small) for rank-64 LoRA, or cap `lora_rank <= 32` when targeting River.

## 4. All 5 Frontier Models — Audited Checkpoints, SFT & RL Paths

| Model | Official Audited Checkpoint (Pinned SHA) | Architecture & Format | LoRA Target Regex (Attention-Only) | SFT Path | RL Path (`r=64`, `dr_cispo`) |
| --- | --- | --- | --- | --- | --- |
| **Muse Spark Open** | `meta-models/Muse-Spark-Open-816B-A42B` (`0fb02478`) | `MuseSparkForConditionalGeneration` (BF16, gated) | `model\.language_model\.layers\.\d+\.self_attn\.(q_proj\|k_proj\|v_proj\|o_proj)` | `stateset-agents muse-spark-open` | `FrontierRLConfig(model="muse-spark-open")` (`distributed_fsdp_vllm`) |
| **Nemotron 3.5 Super VL** *(Sweep Anchor)* | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (`fc067b34`) | `NemotronH_Omni_Reasoning_V3` (BF16 hybrid Mamba-2+Attn+MoE+C-RADIO) | `language_model\..*\.(q_proj\|k_proj\|v_proj\|o_proj)` | `stateset-agents nemotron-vl --model super-vl` | `FrontierRLConfig(model="nemotron-3.5-super-vl")` (`distributed_fsdp_vllm`) |
| **Beam 1.0** | `reflection/Beam-1.0-501B-A23B` (`877a5d69`) | `BeamForCausalLM` (BF16 MoE, gated GQA+SWA, Apache 2.0) | `model\.layers\.\d+\.(?:self_attn\|linear_attn\|attn)\.(?:(?:indexer\|forget_gate)\.)?(?:q_proj\|k_proj\|v_proj\|o_proj\|gate_proj)` | `stateset-agents frontier-sft --model beam-1.0` | `FrontierRLConfig(model="beam-1.0")` (`distributed_fsdp_vllm`) |
| **GLM-5.3** | `zai-org/GLM-5.3` (`ba32f8c1`) | `GlmMoeDsaForCausalLM` (FP8→BF16 FSDP) | `model\.layers\.\d+\.(?:self_attn\|linear_attn\|attention\|attn)\.(?:(?:indexer\|forget_gate)\.)?(?:q_a_proj\|q_b_proj\|kv_a_proj_with_mqa\|kv_b_proj\|o_proj)` | `stateset-agents frontier-sft --model glm5.3` | `FrontierRLConfig(model="glm5.3")` (`distributed_fsdp_vllm`) |
| **Amazon Ergo** | `Amazon-FMR/Ergo-bf16` (`f47e685e`) · serving MXFP4 `Amazon-FMR/Ergo` (`5700ec7d`) · MXFP8 `Amazon-FMR/Ergo-mxfp8` (`badd2eca`) | `ErgoForCausalLM` (1.1T / 55B active MoE, 64L: 1 dense + 63 MoE 256+1 experts, 48 SWA-512 + 16 global GQA, 1M ctx) | `layers\.\d+\.(?:self_attn\|linear_attn\|attention\|attn)\.(?:(?:indexer\|forget_gate)\.)?(?:wqkv\|wo)` | `stateset-agents frontier-sft --model ergo-bf16` | `FrontierRLConfig(model="ergo-bf16")` (`distributed_fsdp_vllm`, pair with MXFP4 vLLM/SGLang rollouts) |
| **Inkling 2 Small** | `thinkingmachines/Inkling-2-Small` (`885d78bf`) | `Inkling2ForConditionalGeneration` (ModelOpt NVFP4 public weights; hosted on Tinker) | Tinker managed LoRA (`rank=64`) | `stateset-agents train-remote --provider tinker --base-model thinkingmachines/Inkling-2-Small` | `TinkerRLRunner(TinkerRLConfig(lora_rank=64, loss_fn="cispo", advantage_normalization="dr_grpo", loss_normalization="dr_grpo"))` |

All five models execute rollouts inside **StateSet Sandboxes** under the `lab_default` harness, with `(learning_rate, rollout_group_size)` swept exclusively on **Nemotron 3.5 Super VL** and transferred verbatim across all five models.

## Quickstart

```bash
# Inspect all 5 audited frontier RL models (zero Torch import)
stateset-agents frontier-rl --list

# Preview a rank-64 dr_cispo RL blueprint (distributed FSDP+vLLM or Tinker)
stateset-agents frontier-rl --model beam-1.0 --lora-rank 64 --backend distributed_fsdp_vllm

# Execute rank-64 attention-only LoRA + dr_cispo updates via FrontierRLRunner (supports custom .json/.jsonl --tasks-file and live --judge-model)
stateset-agents frontier-rl --model beam-1.0 --execute --rounds 2 --update-epochs 2 --judge-model claude-sonnet-4-6 --output-dir outputs/beam_rl

# Export a ready-to-run multi-node FSDP2+vLLM or Tinker cluster launch bundle (rl_config.json, fsdp_accelerate_config.yaml, launch.sh)
stateset-agents frontier-rl --model beam-1.0 --export-bundle outputs/beam_cluster --judge-model claude-sonnet-4-6

# Or run interactively on Google Colab (AI Ultra H100 / A100 / L4 with T4/CPU fallback):
# notebooks/controlled_frontier_rl_colab.ipynb

# Validate 5-model study controls, run ClientMatterSandbox Dr. GRPO smoke & export Appendix
stateset-agents controlled-study --smoke --output-dir outputs/controlled_study

# Export the complete 5-model controlled study cluster kit (all 5 launch bundles + run_all_5_models.sh)
stateset-agents controlled-study --output-dir outputs/study_kit --export-bundles --judge-model claude-sonnet-4-6 --vllm-rollout-url http://127.0.0.1:8000/v1

# Preview online Tinker RL (Inkling 2 Small, rank-64 CISPO + Dr. GRPO)
stateset-agents tinker-rl --base-model thinkingmachines/Inkling-2-Small --lora-rank 64 --loss-fn cispo --dry-run

# Run offline controlled study, Nemotron 3.5 Super VL sweep, ClientMatterSandbox rollouts & Appendix export
python examples/controlled_legal_rl_stack.py

# Preview Beam 1.0 distributed FSDP SFT (rank-64 attention LoRA)
stateset-agents frontier-sft --model beam-1.0

# Compile production traces (OpenAI chat / JSONL) into replay sandboxes + binary rubrics + canary probes
stateset-agents compile-sandbox --demo --output-dir outputs/compiled_sandboxes

# Disaggregated async RL with live vLLM LoRA hot-swap sync and pickle-free checkpoint resume
stateset-agents frontier-rl --model beam-1.0 --execute --rounds 4 \
  --vllm-rollout-url http://127.0.0.1:8000/v1 \
  --vllm-sync-url http://127.0.0.1:8000 \
  --checkpoint-every-round \
  --resume-from outputs/beam_rl
```

## 5. Disaggregated Async RL Loop (vLLM LoRA Hot-Swap, Resume & Policy-Lag Guard)

- **`VLLMLoRASyncClient`**: After each RL round, exports the freshly updated attention-only LoRA adapter to disk and calls vLLM's `/v1/load_lora_adapter` (with configurable transient retries, `/health` probing, SSRF localhost/HTTPS validation, and automatic `/v1/unload_lora_adapter` cleanup of the previous round's adapter).
- **Dynamic Rollout Routing**: `create_vllm_rollout_fn(..., active_model_fn=lambda: sync_client.active_adapter or base_model)` routes subsequent rollouts to the newly synced LoRA adapter without restarting the inference server.
- **Pickle-Free Resumable Checkpoints**: `FrontierRLRunner.train_client_matters(..., checkpoint_every_round=True, resume_from=...)` persists `adapter_model.safetensors`, `optimizer_state.safetensors`, `optimizer_meta.json`, and `training_state.json` with a fail-closed `config_sha256` fingerprint (refuses to resume across incompatible RL configs).
- **Policy-Lag Backpressure**: `max_policy_lag_rounds` drops overly stale async rollouts based on `FrontierRolloutSample.policy_version` and reports `dropped_stale_samples` per round.

## 6. Production Trace-to-Sandbox & Binary Rubric Compiler

Convert real production OpenAI-chat or normalized agent logs into deterministic offline replay sandboxes (`CompiledTraceSandbox`, compatible with `MCPRLEnvironment` via `verify_mcp`) and `ClientMatterTask` JSONL datasets ready for `FrontierRLRunner` or `TinkerRLRunner`:

- **Anti-Reward-Hacking Canary Suite**: Every compiled task runs golden vs. empty-deflection vs. forbidden-claim vs. 25x verbose-padding probes verifying strict reward separation and zero length-hack drift (`length_penalty == 0.0`).
- **Full Control-Plane Parity**:
  - CLI: `stateset-agents compile-sandbox --traces logs.jsonl --output-dir outputs/compiled`
  - Weight Studio REST: `POST /api/weight-studio/rl/compile-sandbox`
  - Stdio & Streamable HTTP MCP: `studio_compile_sandbox`
  - TypeScript SDK (`@stateset/agents`): `await client.studio.compileSandbox({ traces, output_subdir })`

## 7. Native Rust Accelerator (`stateset_rl_core` v0.17.0 — 36 Rayon-Parallel Kernels)

Build or install the optional `abi3-py310` PyO3 extension (`pip install "stateset-agents[rust]"` or `cd rust_core && maturin build --release`) for Rayon-parallel execution of all 36 kernels:

- `compute_dr_grpo_advantages` (unscaled group-mean centering)
- `compute_cispo_surrogate` and `compute_dr_cispo_batch_loss` (detached upper-capped IS weights + constant-length normalization)
- `score_hierarchical_rubric` and `batch_score_hierarchical_rubrics` (enforced `length_penalty == 0.0`)
- `compute_gae` / `batch_compute_gae` (VAPO GAE fast path) and GSPO/GRPO kernels
- `compute_token_kl_divergence` (Schulman `k1`/`k2`/`k3`) and `compute_sequence_ratio_stats` (Kish ESS & clip/cap diagnostics)
- `compute_gigpo_step_advantages` and `batch_expand_turn_advantages` (GiGPO multi-turn anchor-state credit)
- `compute_opd_reverse_kl_advantages` and `compute_tree_branch_advantages` (OPD/SDPO reverse-KL & TreeRPO zero-sum sibling baselines)
- `select_entropy_fork_points` (peak-uncertainty fork selection & KV-prefix reuse) and `compute_pass_at_k_batch` (unbiased `pass@k` & τ-bench `pass^k`)
- `compute_dapo_overlong_shaping` (zero-copy DAPO soft overlong punishment) and `compute_entropy_health_stats` (token-entropy collapse & asymmetric clip-higher watchdog)
- `compute_lagrangian_constrained_rewards` (zero-copy Primal-Dual Lagrangian SLA reward shaping + projected dual ascent) and `compute_pareto_frontier_ranks` (exact multi-objective Pareto dominance & NSGA-II crowding distances)
- `compute_cvar_risk_advantages` (23.5x zero-copy Rockafellar-Uryasev lower-tail CVaR advantages with exact zero-sum baseline) and `compute_test_time_scaling_metrics` (18.2x exact without-replacement Best-of-N scaling, oracle bounds, ECE, Brier & selective Risk-Coverage AURC)
- `compute_bradley_terry_ratings` (94.4x zero-copy Hunter MM Bradley-Terry Elo arena ratings with analytical Fisher-information 95% CIs) and `compute_paired_bootstrap_promotion` (1250x Rayon-parallel deterministic SplitMix64 paired bootstrap promotion gate -> `PROMOTE` / `HOLD` / `ROLLBACK`)
- `compute_preference_losses` (135.2x zero-copy batched DPO/cDPO, reference-free SimPO, ORPO & IPO losses + analytical gradients) and `compute_verifier_ensemble_scores` (128.9x median-anchored multi-judge outlier suppression, pairwise agreement & selective abstention)
- `compute_prm_beam_scores` (101.7x zero-copy multi-step PRM trajectory aggregations — product/min/geomean/last/discounted — with online early beam pruning compute savings) and `compute_rollout_mismatch_calibration` (23.8x FP8/MXFP4 rollout-vs-BF16 trainer log-probability drift audit, Truncated Importance Sampling weights, clipped Kish ESS, forward/reverse k3 KL asymmetry & `ALIGNED`/`MISMATCH_WARN`/`FALLBACK_BF16_ROLLOUT` precision gate)
- `compute_async_staleness_weights` (23.7x zero-copy exponential policy-lag + sequence-KL staleness decay, hard lag gating, Kish ESS & `FRESH`/`STALE_WARN`/`SYNC_REQUIRED` sync verdicts) and `compute_moe_router_health` (44.4x Switch-Transformer/DeepSeek MoE load-balancing auxiliary loss `E * sum_e f_e * P_e`, normalized load entropy, exact Gini inequality, dead-expert detection & `BALANCED`/`IMBALANCED_WARN`/`EXPERT_COLLAPSE` guard)
- `compute_reasoning_budget_efficiency` (18.1x zero-copy thinking-token utilization, overthinking waste, efficiency-calibrated reward shaping preserving `length_penalty == 0.0` on outcome rubrics, and adaptive next-round budget sizing -> `BUDGET_OPTIMAL`/`BUDGET_WARN`/`UNDER_BUDGETED`/`OVERTHINKING_COLLAPSE`) and `compute_speculative_rollout_gate` (67.9x draft-verify token acceptance rate, realized wall-clock speedup, draft-target KL drift, adaptive draft horizon `K`, and fail-closed `SPEC_FAST`/`SPEC_DEGRADED`/`DISABLE_DRAFT` routing gate)
- `compute_kv_cache_prefix_schedule` (17.2x PagedAttention shared-prefix VRAM savings, memory utilization, max safe concurrency & `KV_HEALTHY`/`THROTTLE_CONCURRENCY`/`EVICT_OR_PREEMPT` scheduling gate) and `compute_multi_agent_credit` (65.1x 2-hop tool-dependency multi-agent credit attribution, zero-sum Dr. GRPO team advantages, Gini/entropy inequality, free-rider & bottleneck detection -> `BALANCED_TEAM`/`FREE_RIDER_WARN`/`BOTTLENECK_COLLAPSE`)
- `compute_context_compaction_plan` (11.7x turn-level signal-density knapsack compaction under hard token budgets, pinned system/recent turn preservation, compression & retained signal ratios -> `CONTEXT_FITS`/`COMPACT_TURNS`/`OVERFLOW_DROP`) and `compute_lora_plasticity_audit` (36.5x Roy-Vetterli spectral effective-rank utilization, update-to-base norm ratios, anchor-weighted catastrophic forgetting drift, per-layer rank reallocation & LR scaling -> `PLASTICITY_HEALTHY`/`RANK_SATURATED`/`FORGETTING_RISK`)
- `compute_reward_hacking_audit` (27.9x exact Pearson/Spearman length-vs-reward correlation, proxy-vs-gold Goodhart divergence, repetition gaming scoring & fail-closed gradient gating -> `REWARD_CLEAN`/`HACKING_WARN`/`REWARD_HIJACKED`) and `compute_tool_sla_routing` (12.9x per-tool p95 latency, timeout/error rate, marginal reward-per-USD value, `CLOSED`/`HALF_OPEN`/`OPEN` circuit breakers & SLA-aware routing weights -> `SLA_HEALTHY`/`DEGRADE_TOOLS`/`CIRCUIT_OPEN`)
- `compute_trajectory_diversity_audit` (221.7x L2-normalized pairwise cosine similarity, greedy reward-priority rollout deduplication, Hill effective unique trajectory count, adaptive temperature scaling -> `DIVERSITY_HEALTHY`/`REDUNDANCY_WARN`/`MODE_COLLAPSE`) and `compute_curriculum_frontier_schedule` (15.5x ZPD `4*p*(1-p)` learning-progress frontier scoring, reward variance & staleness weighting, mastery/stuck retirement, exploration floor -> `FRONTIER_OPTIMAL`/`SATURATED_EASY`/`STUCK_HARD`)

All functions automatically fall back to bit-exact NumPy/Python implementations when the Rust wheel is not installed.
