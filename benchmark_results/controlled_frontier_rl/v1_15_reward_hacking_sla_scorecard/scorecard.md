# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard

- **Config SHA-256:** `05aaf1ae9700837c`
- **Metrics SHA-256:** `fcb5a0b9c75453ec`
- **Top Objective (Stability Score):** `dr_cispo`
- **Compiled Verifiable Sandboxes:** 3 task(s) · canaries=`PASS` · canary margin=`0.843` · `length_penalty=0.0`

## 1. Head-to-Head RL Objective Stability

| Objective | Stability | Mean Reward | ESS Ratio | KL (k3) | Clip Frac | Max Ratio | Opt Steps | Health | Param Δ L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `dr_cispo` | **83.1** | 0.662 | 0.968 | 0.0204 | 0.000 | 1.536 | 6 | `THROTTLE_ROLLOUTS` | 0.1383 |
| `gspo` | **83.1** | 0.662 | 0.968 | 0.0204 | 0.000 | 1.536 | 6 | `THROTTLE_ROLLOUTS` | 0.1369 |
| `dapo` | **79.8** | 0.662 | 0.968 | 0.0204 | 0.333 | 1.536 | 6 | `THROTTLE_ROLLOUTS` | 0.1366 |
| `grpo` | **79.8** | 0.662 | 0.968 | 0.0204 | 0.333 | 1.536 | 6 | `THROTTLE_ROLLOUTS` | 0.1366 |

## 2. Rust Off-Policy Health Guard Stress Test (Poisoned Stale Batch)

| Mode | Verdict | Skipped Steps | Parameter Δ L2 | Weights Protected |
|---|---|---:|---:|---|
| Guarded (`rollout_health_guard=True`) | `ROLLBACK` | 1 | `0.000000` | PASS |
| Unguarded (`rollout_health_guard=False`) | `UNPROTECTED` | 0 | `0.002833` | NO |

## 3. Multi-Turn Credit Ablation (GiGPO Anchor-State Credit vs. Scalar Smeared Reward)

| Credit Mode | Good Early Tool Adv | Bad Early Tool Adv | Step-Credit Accuracy | Prompt Leakage | Param Δ L2 | Proof |
|---|---:|---:|---:|---|---:|---|
| GiGPO (`turn_credit_mode='gigpo'`, Rust v0.4.0) | `+0.0375` | `-0.0375` | **100%** | 0.0 (NONE) | `0.029567` | PASS |
| Scalar Smeared (`turn_credit_mode='none'`) | `-0.1250` | `+0.1250` | 0% | 0.0 (NONE) | `0.031274` | MISATTRIBUTED |

## 4. On-Policy Reverse-KL Distillation Proof (Zero Sparse-Reward Plateau)

| Mode (All-Zero Outcome Rewards) | Opt Steps | Initial Rev-KL (k3) | Final Rev-KL (k3) | KL Reduction | Param Δ L2 | Proof |
|---|---:|---:|---:|---:|---:|---|
| On-Policy Distillation (`opd_coef=1.0`, Rust v0.4.0) | 4 | `0.6807` | `0.0209` | **+96.9%** | `2.872361` | PASS |
| Outcome-Only RL (`opd_coef=0.0`) | 0 | `0.6807` | `0.6807` | 0.0% | `0.000000` | STALLED |

## 5. Zero-Teacher SDPO & Entropy-Guided Branching TreeRPO Proof

| Mechanism | Key Measurement | Baseline / Control | Delta / Sharing | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Zero-Teacher SDPO (`sdpo_coef=1.0`, 0 external teacher) | Rev-KL `0.3456` → `0.0745` (4 steps) | Outcome-Only RL: `0` steps (STALLED) | **+78.5%** KL reduction | `2.307285` | PASS |
| Branching TreeRPO (`from_snapshot` + Rust v0.5.0) | Fork turn `[1]` (peak=`1`), `3` leaves, `pass@3=1.00`, `pass^3=0.04` | Sibling adv sum `1.1e-16` | **22.2%** KV-prefix reuse | `0.042794` | PASS |

## 6. DAPO Verified Replay Rescue, Soft Overlong Shaping & Entropy Watchdog Proof

| Mechanism | Key Measurement | Baseline / Control | Adaptive Action / Shaping | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Verified Replay Rescue (`enable_verified_replay=True`) | `3` opt steps (`2` dead groups rescued, buf=`1`) | Unrescued RL: `1` step (`2` skipped) | **3x** update utilization | `1.234981` vs `0.445476` | PASS |
| DAPO Soft Overlong + Entropy Watchdog (Rust v0.6.0) | Safe=`0.0`, Mid=`-0.5`, Trunc=`-1.0` | Healthy=`HEALTHY` vs Collapsed=`ENTROPY_COLLAPSING` | Entropy coef `0.0100` → `0.0150` | `—` | PASS |

## 7. Primal-Dual Lagrangian Constraint, Pareto Frontier & Goodhart Drift Proof

| Mechanism | Key Measurement | Baseline / Control | Preference / Verdict | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Primal-Dual Lagrangian SLA (`cost_limit=0.10`, Rust v0.7.0) | Dual λ `0.000` → `0.720` · Safe=`0.800` vs Unsafe=`0.424` | Unconstrained λ=`0.000` (prefers unsafe shortcut) | **SAFE PREFERRED** vs `UNSAFE` | `0.785080` | PASS |
| Multi-Objective Pareto + Goodhart Drift (Rust v0.7.0) | Front `3/4` · Best=`ckpt_balanced_champ` | Aligned=`ALIGNED` | Diverging=`REWARD_HACKING` | `—` | PASS |

## 8. CVaR Tail-Safe RL, Adaptive KL & Best-of-N Test-Time Scaling Proof

| Mechanism | Key Measurement | Baseline / Control | Lift / Adaptation | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| CVaR Tail-Safe RL (`α=0.25, β=0.50`, Rust v0.8.0) | Safe=`+0.45` vs Risky=`-0.25` · KL β `0.050` → `0.100` → `0.050` | Mean-Only: Risky=`0.50` > Safe=`0.45` | **TAIL-SAFE PREFERRED** vs `RISKY` | `0.849629` | PASS |
| Best-of-N Test-Time Scaling + Calibration (Rust v0.8.0) | Pass@1=`0.344` → BoN@4=`0.871` → BoN@8=`1.000` | ECE `0.167` vs Miscal `0.606` · Brier `0.037` | **+0.656** BoN@8 lift · AURC `0.299` | `—` | PASS |

## 9. Bradley-Terry Elo Arena, Paired Bootstrap Promotion Gate & Online Domain-Mix Proof

| Mechanism | Key Measurement | Baseline / Control | Verdict / Allocation | Proof |
|---|---|---|---|---|
| Bradley-Terry Elo Arena (Rust v0.9.0) | Champ=`ckpt_rl_champ` (`1756.1` Elo) vs Runner-Up `1479.5` vs Last `1264.4` | 95% Fisher CI separated=`YES` | Top domain=`legal_matter` (`0.400`, floor=`OK`) | PASS |
| SplitMix64 Paired Bootstrap Gate (Rust v0.9.0) | Lift `+0.254` (95% CI lo=`+0.248`, p=`0.0005`) | Regressing severe rate=`100%` | **`PROMOTE`** vs **`ROLLBACK`** | PASS |

## 10. Offline-to-Online Preference Alignment (DPO/SimPO/ORPO/IPO) & Verifier Ensemble Meta-Judge Proof

| Mechanism | Key Measurement | Baseline / Control | Separation / Suppression | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Preference Alignment (`SimPO`/`DPO`/`ORPO`/`IPO`, Rust v0.10.0) | SimPO margin `-0.593` → `+5.787` · Acc `SimPO=100%`, `DPO=100%`, `ORPO=100%`, `IPO=100%` | Pre-update SimPO margin `-0.593` | **`+6.380`** margin lift | `4.043428` | PASS |
| Verifier Ensemble Meta-Judge (Rust v0.10.0) | Adversarial weight=`0.021` vs Trusted=`0.326` | Outliers=`['adversarial_judge']` · Abstain=`YES` | **100%** consensus accuracy | `—` | PASS |

## 11. PRM Multi-Step Beam Early-Pruning & FP8/MXFP4 Rollout Mismatch TIS Calibration Proof

| Mechanism | Key Measurement | Baseline / Control | Savings / Verdict | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| PRM Beam Search & Early Pruning (Rust v0.11.0) | Best traj=`#0` (score `0.697`) · Pruned `75%` (`12/24` steps) | Unpruned `24` steps | **50.0%** step compute saved | `—` | PASS |
| Rollout-vs-Trainer Mismatch & TIS Gate (Rust v0.11.0) | Aligned p95=`0.012` (`ALIGNED`) · Warn p95=`0.110` (`MISMATCH_WARN`) · Drift p95=`0.850` (`FALLBACK_BF16_ROLLOUT`) | ESS aligned=`1.000` vs warn=`0.989` | Clipped=`33.3%` → **`FALLBACK_BF16_ROLLOUT`** | `0.466446` | PASS |

## 12. Disaggregated Async Policy-Lag Staleness Decay & MoE Router Load-Balancing Proof

| Mechanism | Key Measurement | Baseline / Control | Recovery / Verdict | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Async Staleness Decay & Hard Lag Gate (Rust v0.12.0) | Fresh=`FRESH` (ESS `1.000`) · Mixed=`STALE_WARN` (mean_w=`0.552`, dropped=`1`) | Stale batch=`SYNC_REQUIRED` | **`FRESH` → `STALE_WARN` → `SYNC_REQUIRED`** | `0.445397` | PASS |
| MoE Router Load-Balancing & Collapse Guard (Rust v0.12.0) | Aux loss `3.979` → `0.999` · Gini `0.750` → `0.092` | Pre: `EXPERT_COLLAPSE` (`6` dead experts) | Post: **`BALANCED`** (`0` dead experts) | `30.917326` | PASS |

## 13. Adaptive Reasoning-Budget Controller & Speculative Draft-Verify Rollout Gate Proof

| Mechanism | Key Measurement | Baseline / Control | Adaptation / Verdict | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Adaptive Reasoning-Budget Controller (Rust v0.13.0) | Optimal util=`0.42` (`BUDGET_OPTIMAL`) · Collapse waste=`88.3%` (`OVERTHINKING_COLLAPSE`) | Budget `1024` → `768` | **`BUDGET_OPTIMAL` vs `OVERTHINKING_COLLAPSE`** | `0.452569` | PASS |
| Speculative Draft-Verify Gate (Rust v0.13.0) | Fast acc=`93.8%` (`2.38x`, K=`5`) · Degraded=`1.25x` (`SPEC_DEGRADED`) | Drifted=`0.62x` → K=`0` | **`SPEC_FAST` → `SPEC_DEGRADED` → `DISABLE_DRAFT`** | `—` | PASS |

## 14. KV-Cache Prefix-Sharing Scheduler & Multi-Agent Tool-Dependency Credit Proof

| Mechanism | Key Measurement | Baseline / Control | Savings / Attribution | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| KV-Cache Prefix-Sharing Scheduler (Rust v0.14.0) | Shared util=`50.0%` (`KV_HEALTHY`) · Prefix saved=`77.8%` | Unshared util=`225.0%` (`EVICT_OR_PREEMPT`) | **`KV_HEALTHY`** vs **`EVICT_OR_PREEMPT`** (scale=`0.33x`) | `—` | PASS |
| Multi-Agent Tool-Dependency Credit (Rust v0.14.0) | Balanced=`BALANCED_TEAM` (Gini=`0.006`) · Free-riders=`[3]` | Bottleneck=`#0` | **`BALANCED_TEAM` vs `BOTTLENECK_COLLAPSE`** | `0.452570` | PASS |

## 15. Context-Window Compaction Auditor & LoRA Plasticity / Forgetting Guard Proof

| Mechanism | Key Measurement | Baseline / Control | Compaction / Guard Action | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Context-Window Compaction Auditor (Rust v0.15.0) | Verdict=`COMPACT_TURNS` · Freed=`61.7%` · Signal retained=`91.4%` | Tight budget=`OVERFLOW_DROP` | Compacted turns=`[1, 2, 4]` | `—` | PASS |
| LoRA Spectral Plasticity & Forgetting Guard (Rust v0.15.0) | Healthy=`PLASTICITY_HEALTHY` · Saturated=`RANK_SATURATED` (rec r=`8`) | Live SVD drift=`5.405` | **`FORGETTING_RISK`** (LR scale=`0.10x`) | `19.343708` | PASS |

## 16. Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit-Breaker Proof

| Mechanism | Key Measurement | Baseline / Control | Fail-Closed Guard / Routing | Param Δ L2 | Proof |
|---|---|---|---|---:|---|
| Verifier Reward-Hacking Auditor (Rust v0.16.0) | Clean=`REWARD_CLEAN` (r=`-0.983`) · Hijacked=`REWARD_HIJACKED` (ρ=`1.000`, gap=`0.488`) | Blocked Δ=`0.000000` | Grad scale=`0.00x` on hijacked batch | `0.438216` | PASS |
| Tool-Call SLA Router & Circuit Breaker (Rust v0.16.0) | Healthy=`SLA_HEALTHY` (best=`#2`) | Tripped=`CIRCUIT_OPEN` (open=`[1]`) | Failed tool routed weight=`0.000` | `—` | PASS |

## 17. Native Accelerator Micro-Benchmark (Rust `stateset_rl_core` v0.16.0)

| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `compute_dr_grpo_advantages` | 0.051 | 0.135 | **2.65x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss` | 1.894 | 2.890 | **1.53x** | `2.22e-16` |
| `batch_score_hierarchical_rubrics` | 2.179 | 69.068 | **31.70x** | `0.00e+00` |
| `batch_compute_gae` | 6.044 | 65.346 | **10.81x** | `0.00e+00` |
| `compute_token_kl_divergence` | 0.948 | 1.019 | **1.07x** | `5.55e-17` |
| `compute_sequence_ratio_stats` | 1.052 | 1.574 | **1.50x** | `3.64e-12` |
| `compute_gigpo_step_advantages` | 1.961 | 14.941 | **7.62x** | `6.66e-16` |
| `batch_expand_turn_advantages` | 1.646 | 29.721 | **18.06x** | `0.00e+00` |
| `compute_opd_reverse_kl_advantages` | 1.072 | 1.215 | **1.13x** | `2.33e-15` |
| `compute_tree_branch_advantages` | 0.333 | 5.353 | **16.08x** | `1.11e-16` |
| `select_entropy_fork_points` | 1.456 | 206.177 | **141.61x** | `0.00e+00` |
| `compute_pass_at_k_batch` | 5.264 | 95.431 | **18.13x** | `0.00e+00` |
| `compute_dapo_overlong_shaping` | 0.898 | 9.290 | **10.35x** | `0.00e+00` |
| `compute_entropy_health_stats` | 1.171 | 2.082 | **1.78x** | `1.11e-16` |
| `compute_lagrangian_constrained_rewards` | 0.743 | 19.141 | **25.76x** | `3.89e-16` |
| `compute_pareto_frontier_ranks` | 3.474 | 215.408 | **62.01x** | `0.00e+00` |
| `compute_cvar_risk_advantages` | 1.521 | 11.882 | **7.81x** | `6.66e-16` |
| `compute_test_time_scaling_metrics` | 2.501 | 72.923 | **29.16x** | `1.11e-16` |
| `compute_bradley_terry_ratings` | 0.150 | 15.235 | **101.57x** | `0.00e+00` |
| `compute_paired_bootstrap_promotion` | 1.553 | 405.393 | **261.04x** | `0.00e+00` |
| `compute_preference_losses` | 1.047 | 37.240 | **35.57x** | `0.00e+00` |
| `compute_verifier_ensemble_scores` | 0.696 | 46.628 | **66.99x** | `2.22e-16` |
| `compute_prm_beam_scores` | 0.766 | 54.913 | **71.69x** | `0.00e+00` |
| `compute_rollout_mismatch_calibration` | 5.464 | 171.351 | **31.36x** | `2.78e-15` |
| `compute_async_staleness_weights` | 0.770 | 94.502 | **122.73x** | `0.00e+00` |
| `compute_moe_router_health` | 0.899 | 86.520 | **96.24x** | `2.22e-16` |
| `compute_reasoning_budget_efficiency` | 1.655 | 108.639 | **65.64x** | `0.00e+00` |
| `compute_speculative_rollout_gate` | 0.634 | 46.441 | **73.25x** | `0.00e+00` |
| `compute_kv_cache_prefix_schedule` | 1.770 | 21.376 | **12.08x** | `0.00e+00` |
| `compute_multi_agent_credit` | 1.656 | 184.586 | **111.46x** | `6.66e-16` |
| `compute_context_compaction_plan` | 12.384 | 33.716 | **2.72x** | `0.00e+00` |
| `compute_lora_plasticity_audit` | 0.900 | 27.997 | **31.11x** | `0.00e+00` |
| `compute_reward_hacking_audit` | 4.264 | 119.030 | **27.92x** | `1.11e-16` |
| `compute_tool_sla_routing` | 1.778 | 22.852 | **12.85x** | `0.00e+00` |
