# StateSet Agents: The Open-Weight Reinforcement Learning Control Plane for Multi-Turn AI Agents

**Technical Whitepaper (v2)**  
**Version:** `v1.17.0` · **Date:** December 2026 · **Anchor Commit:** `28853b22` (`feat/weight-studio-v7`)  
**Authors:** StateSet Engineering (`team@stateset.ai`)  
**Companion Specification:** [StateSet Agents Yellow Paper (`docs/YELLOWPAPER.md`)](YELLOWPAPER.md) · **Historical v1 Whitepaper:** [`docs/WHITEPAPER.md`](WHITEPAPER.md)

---

## Abstract

Deploying an LLM-backed agent into production is only step zero. Real enterprise agents fail in multi-turn ways that static supervised fine-tuning (SFT) and single-turn RLHF cannot reliably repair: mis-sequenced tool calls, partial database mutations, schema drift, verbosity collapse, and silent reward hacking. **StateSet Agents** is a production-oriented, open-weight reinforcement learning (RL) control plane that closes the complete post-deployment improvement loop: **production traces → verifiable multi-turn sandboxes → memory-efficient policy optimization → online safety circuit-breakers → zero-downtime weight sync and serving**, all bound by cryptographic lineage and fail-closed verification gates.

Version `v1.17.0` unifies twelve declarative policy-optimization objectives (`GRPO`, `Dr. GRPO`, `BNPO`, `DAPO`, `GSPO`, `GSPO-token`, `GEPO`, `RLOO`, `REINFORCE++-baseline`, `CISPO`, `Dr. CISPO`, `PPO`), cached Triton forward-and-backward SRAM log-probability/entropy kernels, MoE load-balancing and FP8 rollout-vs-learner precision correction (TIS/IcePop), disaggregated asynchronous rollouts with fail-safe vLLM Level-1 sleep/wake weight synchronization, seven concurrent verifiable MCP enterprise sandboxes, turn-level Process Reward Model (PRM) credit assignment, Step-0 PyTorch Contrastive Activation Addition (CAA) surgical warm-start, an interactive WebGL2 3D Weight Studio RL Cockpit, a 6-model frontier RL fleet, full-lifecycle River AI `0.11` and Tinker remote-autograd integration, an optional Rust core accelerator, and a TypeScript SDK (`@stateset/agents`). Throughout this paper, we strictly separate measured GPU benchmarks, live hardware proofs, microbenchmarks, analytical projections, and CPU synthetic proof-of-life checks in accordance with [`docs/BENCHMARKS.md`](BENCHMARKS.md).

---

## 1. The Post-Deployment Agentic RL Problem

Most open-source RL libraries treat LLM post-training as a **single-turn generation problem**: sample a completion from a prompt, compute a scalar reward, update weights, and stop. Production agents violate every simplifying assumption of that model:

1. **Multi-turn credit assignment:** A 6-turn refund or coding episode may execute four valid tool calls and fail on turn five. Smearing a single terminal scalar across every token gives early correct tool calls the same negative gradient as the late broken call.
2. **Long-context vocabulary VRAM wall:** Large-vocabulary open-weight models (e.g., Qwen3 with $V = 152{,}064$ at $T = 16{,}384$ tokens and $B = 4$) require **37.12 GB** just to materialize full `[B, T, V]` fp32 logits before computing a single RL loss term.
3. **Off-policy and precision drift:** High-throughput disaggregated RL generates rollouts asynchronously on FP8/vLLM engines while updating BF16 weights on FSDP/DeepSpeed learners. Without staleness bounds, truncated importance sampling (TIS), and fail-safe weight sync, training silently diverges.
4. **Silent reward hacking and collapse:** Unchecked RL policies exploit proxy judges via length explosion, entropy collapse, or `NaN` gradients—often overwriting the last healthy checkpoint if rollback logic is not strictly guarded.
5. **Reproducibility and evidence inflation:** In a fast-moving ecosystem, synthetic smokes and analytical memory estimates are frequently conflated with measured multi-seed GPU benchmarks.

StateSet Agents addresses all five challenges inside one cohesive, auditable control plane.

---

## 2. System Architecture & The Closed-Loop Flywheel

StateSet Agents is organized around six composable layers with strict dependency hygiene (zero eager `torch` imports at package load, verified across all 554 source modules):

```mermaid
flowchart TB
    Prod["Production Traffic & OTLP Traces<br/>FastAPI (/v1/messages, /v1/chat/completions) · MCP · SQLite WAL"]
    Curr["Adaptive Difficulty Curriculum & Self-Play<br/>Frontier 20-80% Band · Production Trace Promotion"]
    Pool["7-Domain Verifiable MCP Sandbox Pool<br/>commerce · coding · sql · rest_api · docker_code · web_agent · client_matter"]
    Warm["Step-0 PyTorch CAA Surgical Warm-Start<br/>Forward-Hook Contrast · Attention-Masked · PEFT-Safe · Rollback"]
    Opt["Open-Weight RL Engine<br/>12 PolicyObjectives · Chunked/Triton Fwd+Bwd · FP8 TIS/IcePop · MoE Aux"]
    Guard["Online Safety & Telemetry Control Plane<br/>OnlineRewardHackingGuard · StudioTelemetryCallback · 3D Weight Studio"]
    Sync["Disaggregated Rollout & Serving Plane<br/>AsyncRolloutCoordinator · Fail-Safe vLLM Sleep/Wake · River 0.11 · Tinker"]

    Prod --> Curr
    Curr --> Pool
    Pool --> Opt
    Warm --> Opt
    Opt --> Guard
    Guard -->|"HALT_AND_ROLLBACK"| Opt
    Opt --> Sync
    Sync --> Prod
```

### Core Design Principles

1. **Trajectories are first-class citizens.** Multi-turn conversations, tool invocations, turn token spans, sampler log-probabilities, and verification receipts travel together end to end.
2. **Declarative objectives, interchangeable backends.** Every native trainer evaluates one validated `PolicyObjective` (`stateset_agents/training/objectives.py`), while external engines (`TRL`, `verl`, `NeMo RL`, `OpenRLHF`, `River`, `Tinker`) are wrapped behind fail-closed capability contracts.
3. **Fail-closed safety by default.** Non-finite entropy or rewards, failed `/sleep` calls, stale rollouts, and dirty benchmark worktrees fail closed rather than silently corrupting weights or metrics.
4. **Honest evidence taxonomy.** Every claim is classified as *Measured benchmark*, *Live proof*, *Microbenchmark*, *Analytical projection*, *Synthetic load test*, or *Smoke test*, and publication-level leadership claims require passing `benchmarks/a_plus_gate.py`.

---

## 3. Open-Weight RL Engine

### 3.1 Declarative Policy Objectives (`PolicyObjective`)

Rather than duplicating fragile policy-gradient math across trainers, `stateset_agents/training/objectives.py` factors policy optimization into five orthogonal axes: **advantage estimator**, **importance ratio**, **clipping/surrogate**, **loss aggregation**, and **KL regularization**. Twelve named presets—`GRPO`, `Dr. GRPO`, `BNPO`, `DAPO`, `GSPO`, `GSPO-token`, `GEPO`, `RLOO`, `REINFORCE++-baseline`, `CISPO`, `Dr. CISPO`, and `PPO`—are verified against explicit-loop references, Hypothesis property tests, and a numeric pin against Hugging Face TRL 1.12.

### 3.2 Memory-Efficient Chunked Loss & Cached Triton Forward/Backward Kernels

`stateset_agents/training/chunked_rl_loss.py` eliminates full `[B, T, V]` vocabulary logit materialization by projecting hidden states `[B, T, H]` through `lm_head` in token chunks (default `chunk_size=256`) with optional activation checkpointing (`use_checkpointing=True`):

- **Cached Triton Forward + Backward Autograd Kernel:** On CUDA with Triton installed, `_get_triton_kernels()` compiles and caches both a 2-pass online log-sum-exp/entropy forward kernel and an exact analytical SRAM backward kernel (`_TritonRowLogProbEntropyFn`) once per process—avoiding `[N, V]` intermediate softmax buffers in autograd.
- **Multimodal & PEFT Native:** `extract_lm_head_and_backbone()` resolves standard causal LMs, PEFT `base_layer`-wrapped heads, and nested multimodal `language_model` stacks (Muse Spark, Nemotron 3.5 Super VL, Gemma 4, Qwen3.5 VL). When a monolithic model falls back to `gather_token_logprobs`, exact masked token entropy is still computed rather than zeroed.
- **Liger Kernel Awareness:** `liger_fused_linear_ce_available()` exposes optional `liger_kernel` CUDA availability alongside honest `kernel_backend` telemetry (`"triton_cuda"` only when Triton actually executes, otherwise `"torch_chunked"`).

### 3.3 MoE Load-Balancing & FP8 Rollout Precision Correction

For Mixture-of-Experts and FP8-accelerated rollout fleets, `chunked_rl_policy_loss()` natively supports:
- **Switch / DeepSeek MoE Router Auxiliary Loss** (`moe_router_aux_loss`) computed in `float32` over active tokens to prevent expert collapse.
- **FP8 Rollout-vs-BF16 Learner Mismatch Correction** via Truncated Importance Sampling (`tis_clip_max`), double-sided IcePop outlier masking (`icepop_bounds`), and continuous `rollout_learner_kl` divergence tracking.

### 3.4 Disaggregated Async Rollouts & Fail-Safe vLLM Sleep/Wake

`stateset_agents/training/disaggregated_rl.py` decouples high-throughput rollout generation from learner gradient steps via `AsyncRolloutCoordinator`:
- **DAPO Dynamic Sampling** drops zero-variance prompt groups before they consume learner compute.
- **Staleness-Bounded Off-Policy Correction** tracks policy version lag and applies geometric truncated importance weights.
- **Fail-Safe vLLM Level-1 Sleep/Wake (`sync_vllm_sleep_wake`):** If `/sleep` fails (non-2xx), weight push is aborted immediately so weights are never broadcast into an awake KV-cache engine. When `/sleep` succeeds, `weight_push_fn()` executes inside a `try ... finally` block guaranteeing `/wake_up` is always invoked even if weight broadcast raises.

---

## 4. Verifiable Multi-Turn Environments & Credit Assignment

### 4.1 Seven-Domain Verifiable MCP Sandbox Pool

`MCPRLEnvironment` (`stateset_agents/core/mcp_rl_env.py`) turns any in-process tool executor or live Streamable HTTP MCP server into a deterministic multi-turn RL environment. `MultiDomainSandboxPool` (`stateset_agents/core/sandbox_pool.py`) executes heterogeneous batches concurrently across **7 enterprise domains**:

1. **`commerce`** — Transactional SQLite order/refund ledger (`CommerceLedgerSandbox`)
2. **`coding`** — Timeout-guarded Python patch & unit-test verifier (`CodeVerificationSandbox`)
3. **`sql`** — Read-only BI / Text-to-SQL analytics verifier (`SQLAnalyticsSandbox`)
4. **`rest_api`** — Stateful REST API + idempotency-key verifier (`RESTAPISandbox`)
5. **`docker_code`** — Container-isolated (opt-in `use_docker=True`) or subprocess code verifier (`DockerCodeSandbox`)
6. **`web_agent`** — Stateful DOM, form, and checkout verification (`BrowserDOMSandbox`)
7. **`client_matter`** — Closed-universe legal/enterprise document search, citation, and deliverable verification (`ClientMatterSandbox`)

Per-domain advantage normalization (both `"zscore"` and Dr. GRPO `"group_mean"`) prevents easy domains from drowning out harder multi-step tasks.

### 4.2 Hierarchical Binary Rubric Rewards & Turn-Level PRM Credit

- **`HierarchicalRubricReward`** (`stateset_agents/rewards/rubric_reward.py`) grades complex deliverables against binary pass/fail criteria grouped by issue domain with **explicitly zero length penalty** (`length_penalty == 0.0`), supporting both deterministic offline verification and live LLM-as-a-Judge evaluation.
- **Turn-Level PRM Credit (`stateset_agents/training/turn_credit.py`)** blends per-turn process rewards with discounted terminal outcomes, validates finite rewards fail-closed, supports both `"zscore"` and Dr. GRPO `"group_mean"` modes, and expands per-turn advantages onto exact token spans `[B, T]`.
- **`AdaptiveDifficultyCurriculum`** (`stateset_agents/training/adaptive_curriculum.py`) focuses rollouts on the high-variance 20%–80% solve-rate frontier, promotes failing OTLP production traces into the replay queue, and synthesizes harder self-play variants from mastered tasks.

---

## 5. Surgical Warm-Start, Safety Circuit-Breakers & 3D Weight Studio

- **Step-0 PyTorch CAA Surgical Warm-Start (`stateset_agents/weight_studio/gpu_surgery.py`):** Before RL step 1, forward hooks extract mean residual activation contrasts across all transformer layers (supporting `attention_mask`-aware pooling, nested multimodal `language_model.layers`, and PEFT `base_layer` unwrapping), select the peak-separation layer, and bake an undoable bias shift or bounded rank-1 weight update to bypass cold-start reward-zero plateaus.
- **Online Reward-Hacking Circuit-Breaker (`stateset_agents/training/rl_flywheel_guard.py`):** Continuously audits rollout calibration (Spearman $\rho$, hacking rate), response length growth, and policy entropy. Non-finite entropy (`NaN`/`Inf`) triggers an immediate `HALT_AND_ROLLBACK`; finite entropy collapse or length explosion bumps `kl_coef` using a non-zero `min_kl_floor`.
- **Rollback-Safe Telemetry & 3D Weight Studio (`stateset_agents/training/studio_callback.py`, `stateset_agents/weight_studio/`):** Streams live RL metrics and trajectories into a SQLite WAL ledger and interactive WebGL2 3D Weight Studio cockpit. `StudioTelemetryCallback` rejects non-finite reward snapshots (preventing collapsed steps from overwriting the best checkpoint), restores healthy weights on both remote Studio rollback requests and local `HALT_AND_ROLLBACK` verdicts, and enforces early loop termination in `run_adaptive_sandbox_loop`. All studio controls are mirrored across **39 MCP tools** and the **`@stateset/agents` TypeScript SDK**.

---

## 6. Frontier Fleet, External Backends & Managed Providers

`stateset_agents/training/frontier_rl.py` and `controlled_study.py` codify controlled multi-model RL over a **6-model frontier fleet** with verified revisions, text-attention LoRA target regexes, and explicit cluster node sizing:

| Model Key | Checkpoint | Backend / Format | Default Nodes |
| :--- | :--- | :--- | :---: |
| `muse-spark-open` | `meta-models/Muse-Spark-Open-816B-A42B` | Distributed FSDP+vLLM (BF16 MoE) | 16 |
| `nemotron-3.5-super-vl` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | Distributed FSDP+vLLM (Hybrid Mamba-2 + VL) | 2 |
| `beam-1.0` | `reflection/Beam-1.0-501B-A23B` | Distributed FSDP+vLLM (Apache-2.0 MoE) | 8 |
| `glm5.3` | `zai-org/GLM-5.3` | Distributed FSDP+vLLM (FP8→BF16) | 8 |
| `inkling-2-small` | `thinkingmachines/Inkling-2-Small` | Tinker remote autograd (NVFP4 weights) | 0 (managed) |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | Distributed FSDP+vLLM (BF16 Hybrid) | 1 |

Managed execution extends to **River AI `0.11`** (training, RL, dedicated deployments, MoE routing replay, and `river-chat`), **RunPod** (cost-bounded allocation with remote self-destruct and cleanup leases), **Modal**, **Google Colab (AI Ultra)**, and **Kubernetes/Helm**, alongside fail-closed adapters for **NeMo RL**, **verl**, and **OpenRLHF**.

---

## 7. Empirical Evidence, Verification Discipline & Maturity

Following [`docs/BENCHMARKS.md`](BENCHMARKS.md), StateSet separates retained empirical evidence by class:

| Result | Evidence Class | Artifact |
| :--- | :--- | :--- |
| 3-seed Qwen2.5-0.5B A100 GSPO customer support (`+0.079` judge improvement, 3/3 seed agreement) | **Measured benchmark (GPU)** | `benchmark_results/whitepaper_v1/customer_support_3seed_judge_qwen25_05b_instruct.json` |
| Live vLLM 0.28 / A40 full-weight & LoRA weight sync (log-prob gap returns to bf16 noise after sync) | **Live proof (GPU)** | `benchmark_results/vllm_rollout_check/README.md` |
| Chunked vs. full-logit forward/backward parity (`max Δlp = 0.0`, `max Δh_grad = 0.0`, `max Δw_grad = 1.19e-6`) | **Microbenchmark** | `benchmarks/chunked_rl_shootout.py` |
| 16k Qwen3 (`V=152,064`, `B=4`, `chunk=256`) logit VRAM: `37.123 GB → 0.145 GB` (`99.61%` reduction) | **Analytical projection** | `stateset_agents/training/rl_blueprint.py` |
| 3-seed Step-0 CAA + Chunked GSPO + FP8 TIS + MoE aux (`+1.846 ± 0.0298` margin gain) | **CPU synthetic proof-of-life** | `benchmark_results/open_weight_rl/ablation_v1_rc.json` |
| 6-domain verifiable sandbox pool (`6/6` verified in `114.64 ms`) | **Smoke test** | `benchmark_results/open_weight_rl/ablation_v1_rc.json` |

### Engineering Quality Posture (`v1.17.0`)
- **Typing:** 554/554 source files in `stateset_agents/` pass strict `mypy --config-file mypy.ini` with `0` errors.
- **Security:** `0` CVEs across `requirements-lock.txt`, `requirements-dev-lock.txt`, and `requirements-training-lock.txt` (`pip-audit`); `0` production vulnerabilities in `npm/package-lock.json` (`npm audit`); `0` medium/high Bandit findings on core RL modules.
- **Multi-language & Packaging:** Rust core (`20/20` tests), `@stateset/agents` TypeScript SDK (`10/10` + `tsc`), 19/19 Jupyter/Colab notebooks, Sphinx docs, Helm charts, and clean `stateset_agents-1.17.0-py3-none-any.whl` + sdist builds.
- **Pending Live GPU Certification:** By design, `benchmarks/a_plus_gate.py` withholds full multi-node leadership certification until measured 7–9B 3-seed flagship, 12-hour fault-injected multi-node soak, NeMo RL/verl/OpenRLHF GPU conformance, and τ³-bench / BFCL V4 / SWE-bench Verified bundles are executed and retained on GPU hardware.

---

## 8. Conclusion

StateSet Agents `v1.17.0` demonstrates that multi-turn open-weight RL does not need to be assembled from brittle scripts and unverified claims. By unifying declarative RL objectives, memory-efficient Triton kernels, verifiable MCP sandboxes, online reward-hacking circuit-breakers, and fail-closed verification contracts in a single control plane, teams can turn production agent traces into measurably better open-weight policies with full engineering rigor. For exact mathematical derivations, state machines, and wire contracts, see the companion **[Yellow Paper (`docs/YELLOWPAPER.md`)](YELLOWPAPER.md)**.
