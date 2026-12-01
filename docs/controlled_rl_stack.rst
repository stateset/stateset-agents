Controlled Multi-Model Closed-Universe RL Stack
===============================================

StateSet Agents ships a controlled closed-universe legal and enterprise RL stack covering **Client Matter Sandboxes**, **Hierarchical Issue-Group Binary Rubric Rewards** (zero explicit length penalty), **Rank-64 LoRA + CISPO + Dr. GRPO** (``dr_cispo``), and audited **5-Model Frontier Fine-Tuning (SFT + RL)**.

.. code-block:: bash

   # Inspect all 5 audited frontier RL models (zero Torch import)
   stateset-agents frontier-rl --list

   # Execute rank-64 attention-only LoRA + dr_cispo updates via FrontierRLRunner
   stateset-agents frontier-rl --model beam-1.0 --execute --rounds 2 --output-dir outputs/beam_rl

   # Validate 5-model study controls, run ClientMatterSandbox Dr. GRPO smoke & export Appendix
   stateset-agents controlled-study --smoke --output-dir outputs/controlled_study

   # Preview online Tinker RL (Inkling 2 Small, rank-64 CISPO + Dr. GRPO)
   stateset-agents tinker-rl --base-model thinkingmachines/Inkling-2-Small --lora-rank 64 --loss-fn cispo --dry-run

   # Compile production traces into deterministic replay sandboxes + binary rubrics + canary checks
   stateset-agents compile-sandbox --demo --output-dir outputs/compiled_sandboxes

Production Trace-to-Sandbox Compiler & Disaggregated Async RL
-------------------------------------------------------------

- **Trace-to-Sandbox Compiler:** ``stateset_agents.core.trace_sandbox_compiler`` converts production agent transcripts into offline replay sandboxes (``CompiledTraceSandbox``), binary issue-group rubrics, anti-reward-hacking canary reports, and ``ClientMatterTask`` JSONL bundles. Available via CLI (``compile-sandbox``), Weight Studio REST (``POST /api/weight-studio/rl/compile-sandbox``), stdio/HTTP MCP (``studio_compile_sandbox``), and ``@stateset/agents`` (``client.studio.compileSandbox(...)``).
- **Disaggregated Async RL Production Loop:** ``VLLMLoRASyncClient`` hot-swaps updated LoRA adapters into vLLM between rounds with health checks and retries, ``FrontierRLRunner`` supports pickle-free safetensors resume checkpoints with fail-closed ``config_sha256`` validation, and ``max_policy_lag_rounds`` enforces stale-rollout backpressure.
- **Native Rust Accelerator:** ``stateset_rl_core`` (``v0.2.0``, ``abi3-py310``) provides Rayon-parallel Dr. GRPO advantages, CISPO surrogate/batch loss, hierarchical binary rubric scoring, and VAPO GAE kernels with bit-exact NumPy/Python fallback.

Google Colab (AI Ultra) Notebook
--------------------------------

Open ``notebooks/controlled_frontier_rl_colab.ipynb`` on **Google AI Ultra (H100 / A100 / L4)** (with clean T4/CPU fallback) to run ``ClientMatterSandbox`` + custom ``.jsonl`` matters, real rank-64 LoRA ``dr_cispo`` gradient updates via ``FrontierRLRunner``, the Nemotron 3.5 Super VL sweep + Appendix export, and opt-in live ``TinkerRLRunner`` for Inkling 2 Small.

Audited 5-Model Fine-Tuning Matrix
----------------------------------

- **Muse Spark Open** (``meta-models/Muse-Spark-Open-816B-A42B``, pinned ``0fb02478``) — BF16 FSDP+EP SFT (``stateset-agents muse-spark-open``) and ``FrontierRLConfig(model="muse-spark-open")`` attention-only LoRA.
- **Nemotron 3.5 Super VL** (``nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16``, pinned ``fc067b34``) — Multimodal BF16 SFT (``stateset-agents nemotron-vl --model super-vl``) and sweep-anchor ``FrontierRLConfig(model="nemotron-3.5-super-vl")`` bypassing fused Mamba kernels and freezing the C-RADIO vision tower.
- **Beam 1.0** (``reflection/Beam-1.0-501B-A23B``, pinned ``877a5d69``, Apache 2.0) — BF16 FSDP SFT (``stateset-agents frontier-sft --model beam-1.0``) and ``FrontierRLConfig(model="beam-1.0")`` targeting gated GQA attention projections.
- **GLM-5.3** (``zai-org/GLM-5.3``, pinned ``ba32f8c1``) — FP8-to-BF16 FSDP SFT (``stateset-agents frontier-sft --model glm5.3``) and ``FrontierRLConfig(model="glm5.3")`` targeting sparse attention projections.
- **Inkling 2 Small** (``thinkingmachines/Inkling-2-Small``, pinned ``885d78bf``, Apache 2.0) — Remote-autograd Tinker SFT and online ``TinkerRLRunner`` (rank-64 LoRA, ``loss_fn="cispo"``, Dr. GRPO normalization) driving **StateSet Sandboxes** (public HF weights use ModelOpt NVFP4 packed experts, so local HF training fails closed and routes to Tinker).

See ``docs/CONTROLLED_RL_STACK.md`` for the complete mathematical reward formula, hyperparameter sweep transfer rules, River ``MAX_LORA_RANK = 32`` guard, and Appendix schema.
