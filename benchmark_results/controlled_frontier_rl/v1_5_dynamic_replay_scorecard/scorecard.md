# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard

- **Config SHA-256:** `dd8d8488c8c1d0e7`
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

## 7. Native Accelerator Micro-Benchmark (Rust `stateset_rl_core` v0.6.0)

| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `compute_dr_grpo_advantages` | 0.044 | 0.147 | **3.34x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss` | 1.020 | 0.799 | **0.78x** | `2.22e-16` |
| `batch_score_hierarchical_rubrics` | 0.567 | 32.937 | **58.09x** | `0.00e+00` |
| `batch_compute_gae` | 0.768 | 21.434 | **27.91x** | `0.00e+00` |
| `compute_token_kl_divergence` | 0.188 | 0.958 | **5.10x** | `5.55e-17` |
| `compute_sequence_ratio_stats` | 0.323 | 0.824 | **2.55x** | `3.64e-12` |
| `compute_gigpo_step_advantages` | 1.116 | 8.275 | **7.41x** | `6.66e-16` |
| `batch_expand_turn_advantages` | 1.040 | 12.353 | **11.88x** | `0.00e+00` |
| `compute_opd_reverse_kl_advantages` | 0.671 | 0.731 | **1.09x** | `2.33e-15` |
| `compute_tree_branch_advantages` | 0.175 | 2.957 | **16.90x** | `1.11e-16` |
| `select_entropy_fork_points` | 0.332 | 61.558 | **185.42x** | `0.00e+00` |
| `compute_pass_at_k_batch` | 1.002 | 28.705 | **28.65x** | `0.00e+00` |
| `compute_dapo_overlong_shaping` | 0.479 | 5.922 | **12.36x** | `0.00e+00` |
| `compute_entropy_health_stats` | 0.732 | 2.262 | **3.09x** | `1.11e-16` |
