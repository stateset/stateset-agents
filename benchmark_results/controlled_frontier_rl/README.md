# StateSet Agents v1.1.0 — Controlled Frontier RL & Rust Accelerator Verification Evidence

> **Scope Notice:** This report captures deterministic local CPU architecture, RL kernel, control-plane, canary-probe, and native Rust (`stateset_rl_core` v0.2.0) parity verification executed via `python scripts/generate_v1_1_verification_evidence.py`. It does **not** fabricate live multi-node GPU training curves.

- **SHA-256 Attestation:** `15647615aa5f4026df25bc78dcdc06f467b06a13f2136805dc8c768f75230554`
- **Runtime:** Python `3.12.12`, PyTorch `2.11.0+cu130`, `8` CPUs, `stateset_rl_core` `0.2.0` (`loaded=True`)

## 1. Audited 5-Model Frontier RL Architecture Verification

| Model | Audited Checkpoint | Backend | Attention Modules | Non-Attention Frozen | Status |
| --- | --- | --- | ---: | :---: | --- |
| **Muse Spark Open** | `meta-models/Muse-Spark-Open-816B-A42B@0fb02478` | `distributed_fsdp_vllm` | 4 | Yes | `verified_local_pytorch_rl_step` |
| **Nemotron 3.5 Super VL** | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16@fc067b34` | `distributed_fsdp_vllm` | 4 | Yes | `verified_local_pytorch_rl_step` |
| **Beam 1.0** | `reflection/Beam-1.0-501B-A23B@877a5d69` | `distributed_fsdp_vllm` | 5 | Yes | `verified_local_pytorch_rl_step` |
| **GLM-5.3** | `zai-org/GLM-5.3@ba32f8c1` | `distributed_fsdp_vllm` | 5 | Yes | `verified_local_pytorch_rl_step` |
| **Inkling 2 Small** | `thinkingmachines/Inkling-2-Small@885d78bf` | `tinker` | managed | Yes | `verified_tinker_fail_closed` |

## 2. Disaggregated Async RL Production Verification

- **vLLM `/health` probe:** `True`
- **Pickle-free safetensors resume:** `True` (`3` rounds completed across interrupt/resume)
- **Synced round adapters:** `beam-1.0-r0000, beam-1.0-r0001, beam-1.0-r0002`
- **Dynamic rollout model switch:** `True`
- **Stale rollouts dropped (`max_policy_lag_rounds=1`):** `1`

## 3. Production Trace-to-Sandbox Compiler & Anti-Reward-Hacking Canaries

- **Compiled enterprise trace sandboxes:** `3`
- **All canary probes passed:** `True`
- **Mean golden vs. adversarial separation margin:** `0.8431`
- **25x verbose-padding length-hack immunity (`length_penalty == 0.0`):** `True`

## 4. Native Rust Accelerator (`stateset_rl_core` v0.2.0) Parity & Speedup

| Kernel Workload | Rust (ms) | Python/NumPy (ms) | Speedup | Max Abs Error |
| --- | ---: | ---: | ---: | ---: |
| `compute_dr_grpo_advantages_4096x8` | 0.114 | 1.493 | **13.10x** | `2.22e-16` |
| `compute_dr_cispo_batch_loss_256x512` | 4.250 | 6.365 | **1.50x** | `4.44e-16` |
| `batch_score_hierarchical_rubrics_10000x8` | 2.024 | 190.488 | **94.11x** | `0.00e+00` |
| `batch_compute_gae_512x256` | 11.438 | 235.498 | **20.59x** | `0.00e+00` |

Reproduce locally:
```bash
python scripts/generate_v1_1_verification_evidence.py
```
