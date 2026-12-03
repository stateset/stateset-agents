# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard

- **Config SHA-256:** `d4485b4ed7d1e5b7`
- **Metrics SHA-256:** `16e609a44b650695`
- **Top Objective (Stability Score):** `dr_cispo`
- **Compiled Verifiable Sandboxes:** 3 task(s) · canaries=`PASS` · canary margin=`0.843` · `length_penalty=0.0`

## 1. Head-to-Head RL Objective Stability

| Objective | Stability | Mean Reward | ESS Ratio | KL (k3) | Clip Frac | Max Ratio | Opt Steps | Health | Param Δ L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `dr_cispo` | **83.0** | 0.662 | 0.965 | 0.0201 | 0.000 | 1.671 | 9 | `THROTTLE_ROLLOUTS` | 0.1776 |
| `gspo` | **83.0** | 0.662 | 0.965 | 0.0201 | 0.000 | 1.671 | 9 | `THROTTLE_ROLLOUTS` | 0.1760 |
| `dapo` | **79.7** | 0.662 | 0.965 | 0.0201 | 0.329 | 1.671 | 9 | `THROTTLE_ROLLOUTS` | 0.1749 |
| `grpo` | **79.7** | 0.662 | 0.965 | 0.0201 | 0.329 | 1.671 | 9 | `THROTTLE_ROLLOUTS` | 0.1749 |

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

## 14. Native Accelerator Micro-Benchmark (Rust `stateset_rl_core` v0.13.0)

| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `compute_dr_grpo_advantages` | 0.032 | 0.101 | **3.16x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss` | 0.177 | 0.788 | **4.45x** | `2.22e-16` |
| `batch_score_hierarchical_rubrics` | 0.204 | 27.424 | **134.43x** | `0.00e+00` |
| `batch_compute_gae` | 0.596 | 22.817 | **38.28x** | `0.00e+00` |
| `compute_token_kl_divergence` | 0.182 | 0.813 | **4.47x** | `5.55e-17` |
| `compute_sequence_ratio_stats` | 0.327 | 1.283 | **3.92x** | `3.64e-12` |
| `compute_gigpo_step_advantages` | 1.519 | 12.586 | **8.29x** | `6.66e-16` |
| `batch_expand_turn_advantages` | 1.257 | 16.944 | **13.48x** | `0.00e+00` |
| `compute_opd_reverse_kl_advantages` | 1.070 | 1.150 | **1.07x** | `2.33e-15` |
| `compute_tree_branch_advantages` | 0.252 | 4.285 | **17.00x** | `1.11e-16` |
| `select_entropy_fork_points` | 0.501 | 59.568 | **118.90x** | `0.00e+00` |
| `compute_pass_at_k_batch` | 1.039 | 33.799 | **32.53x** | `0.00e+00` |
| `compute_dapo_overlong_shaping` | 0.442 | 6.619 | **14.98x** | `0.00e+00` |
| `compute_entropy_health_stats` | 0.482 | 1.469 | **3.05x** | `1.11e-16` |
| `compute_lagrangian_constrained_rewards` | 0.156 | 6.090 | **39.04x** | `3.89e-16` |
| `compute_pareto_frontier_ranks` | 0.732 | 79.353 | **108.41x** | `0.00e+00` |
| `compute_cvar_risk_advantages` | 0.203 | 6.369 | **31.37x** | `6.66e-16` |
| `compute_test_time_scaling_metrics` | 1.326 | 34.324 | **25.89x** | `1.11e-16` |
| `compute_bradley_terry_ratings` | 0.093 | 7.527 | **80.94x** | `0.00e+00` |
| `compute_paired_bootstrap_promotion` | 0.524 | 164.179 | **313.32x** | `0.00e+00` |
| `compute_preference_losses` | 0.496 | 24.531 | **49.46x** | `0.00e+00` |
| `compute_verifier_ensemble_scores` | 0.392 | 24.822 | **63.32x** | `2.22e-16` |
| `compute_prm_beam_scores` | 0.594 | 27.523 | **46.34x** | `0.00e+00` |
| `compute_rollout_mismatch_calibration` | 2.126 | 49.071 | **23.08x** | `2.78e-15` |
| `compute_async_staleness_weights` | 0.572 | 16.995 | **29.71x** | `0.00e+00` |
| `compute_moe_router_health` | 0.387 | 22.075 | **57.04x** | `2.22e-16` |
| `compute_reasoning_budget_efficiency` | 0.930 | 16.841 | **18.11x** | `0.00e+00` |
| `compute_speculative_rollout_gate` | 0.178 | 12.077 | **67.85x** | `0.00e+00` |
