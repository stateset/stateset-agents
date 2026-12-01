# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard

- **Config SHA-256:** `6bc8a12a88501594`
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

## 4. Native Accelerator Micro-Benchmark (Rust `stateset_rl_core` v0.4.0)

| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `compute_dr_grpo_advantages` | 0.056 | 0.163 | **2.91x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss` | 0.775 | 0.776 | **1.00x** | `2.22e-16` |
| `batch_score_hierarchical_rubrics` | 1.274 | 46.546 | **36.54x** | `0.00e+00` |
| `batch_compute_gae` | 2.814 | 37.126 | **13.19x** | `0.00e+00` |
| `compute_token_kl_divergence` | 0.289 | 0.701 | **2.43x** | `5.55e-17` |
| `compute_sequence_ratio_stats` | 1.681 | 1.824 | **1.09x** | `3.64e-12` |
| `compute_gigpo_step_advantages` | 2.021 | 13.619 | **6.74x** | `6.66e-16` |
| `batch_expand_turn_advantages` | 2.091 | 15.995 | **7.65x** | `0.00e+00` |
