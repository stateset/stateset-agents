# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard

- **Config SHA-256:** `f3b98c3f5a73cb4e`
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

## 10. Native Accelerator Micro-Benchmark (Rust `stateset_rl_core` v0.9.0)

| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `compute_dr_grpo_advantages` | 0.028 | 0.100 | **3.57x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss` | 0.251 | 0.543 | **2.16x** | `2.22e-16` |
| `batch_score_hierarchical_rubrics` | 0.147 | 26.051 | **177.22x** | `0.00e+00` |
| `batch_compute_gae` | 0.692 | 21.886 | **31.63x** | `0.00e+00` |
| `compute_token_kl_divergence` | 0.178 | 0.532 | **2.99x** | `5.55e-17` |
| `compute_sequence_ratio_stats` | 0.234 | 0.795 | **3.40x** | `3.64e-12` |
| `compute_gigpo_step_advantages` | 1.117 | 8.182 | **7.32x** | `6.66e-16` |
| `batch_expand_turn_advantages` | 0.950 | 10.505 | **11.06x** | `0.00e+00` |
| `compute_opd_reverse_kl_advantages` | 0.679 | 0.739 | **1.09x** | `2.33e-15` |
| `compute_tree_branch_advantages` | 0.183 | 2.908 | **15.89x** | `1.11e-16` |
| `select_entropy_fork_points` | 0.345 | 63.471 | **183.97x** | `0.00e+00` |
| `compute_pass_at_k_batch` | 1.250 | 35.607 | **28.49x** | `0.00e+00` |
| `compute_dapo_overlong_shaping` | 0.375 | 6.302 | **16.81x** | `0.00e+00` |
| `compute_entropy_health_stats` | 0.541 | 2.646 | **4.89x** | `1.11e-16` |
| `compute_lagrangian_constrained_rewards` | 0.254 | 6.116 | **24.08x** | `3.89e-16` |
| `compute_pareto_frontier_ranks` | 0.573 | 78.077 | **136.26x** | `0.00e+00` |
| `compute_cvar_risk_advantages` | 0.286 | 6.709 | **23.46x** | `6.66e-16` |
| `compute_test_time_scaling_metrics` | 1.986 | 36.207 | **18.23x** | `1.11e-16` |
| `compute_bradley_terry_ratings` | 0.149 | 6.518 | **43.74x** | `0.00e+00` |
| `compute_paired_bootstrap_promotion` | 0.435 | 174.604 | **401.39x** | `0.00e+00` |
