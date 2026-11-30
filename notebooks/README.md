# Bundled Colab Notebooks

Runnable Google Colab notebooks (tuned for **Google AI Ultra H100 / A100 / L4** with clean T4/CPU fallback) covering the full developer journey. Open any notebook directly in Colab via its badge.

## Flagship `v1.0` Google Colab (AI Ultra) & River AI `0.11` Notebooks

| Notebook | Open in Colab | Target Hardware | What it runs & produces |
| --- | --- | --- | --- |
| [`open_weight_rl_colab_gpu.ipynb`](./open_weight_rl_colab_gpu.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stateset/stateset-agents/blob/master/notebooks/open_weight_rl_colab_gpu.ipynb) | **H100 / A100 / L4** (T4/CPU fallback) | Auto-tunes from Colab GPU tier (`stateset_agents.utils.colab`), measures live CUDA peak VRAM & Triton chunked LM-head parity, runs all **6 enterprise verifiable MCP sandboxes**, executes Step-0 PyTorch CAA warm-start + Chunked GSPO LoRA training on Qwen, and exports LoRA + SHA-256 GPU evidence to Google Drive. |
| [`river_ai_full_lifecycle_colab.ipynb`](./river_ai_full_lifecycle_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stateset/stateset-agents/blob/master/notebooks/river_ai_full_lifecycle_colab.ipynb) | **CPU** (auto Python 3.12 `uv` side-venv) | Full **River AI `0.11`** lifecycle: `river-preflight --live`, all 6 verifiable sandboxes inside real `river_client.rl.RolloutEngine`, `cispo`/`dro` blueprints, opt-in live SFT + `river-chat`, and dedicated deployment lifecycle with guaranteed `finally: delete()` cleanup. |
| [`weight_studio_3d_colab.ipynb`](./weight_studio_3d_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stateset/stateset-agents/blob/master/notebooks/weight_studio_3d_colab.ipynb) | **CPU or GPU** | Embeds live **WebGL2 3D Weight Studio** inline inside Colab (no ngrok), runs 6-domain sandbox pool + SQLite WAL RL sparklines + Streamable HTTP MCP (32 tools) + Autonomous Auto-Heal → Red-Team → Canary autopilot, and downloads a standalone interactive 3D HTML PR report. |
| [`v1_ga_gpu_river_evidence_colab.ipynb`](./v1_ga_gpu_river_evidence_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stateset/stateset-agents/blob/master/notebooks/v1_ga_gpu_river_evidence_colab.ipynb) | **Colab Ultra H100 / A100 / L4** | 1-click turnkey runner for `benchmarks/capture_v1_gpu_river_evidence.py`: captures live CUDA peak VRAM, 3-seed ablation, live Qwen LoRA run, and optional River `0.11` preflight into a downloadable `v1_ga_evidence.json` + `v1_ga_evidence.md` bundle. |
| [`controlled_frontier_rl_colab.ipynb`](./controlled_frontier_rl_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stateset/stateset-agents/blob/feat/weight-studio-v7/notebooks/controlled_frontier_rl_colab.ipynb) | **Colab Ultra H100 / A100 / L4** (T4/CPU fallback) | Controlled closed-universe `ClientMatterSandbox` + `.jsonl` loader, `HierarchicalRubricReward` (`length_penalty = 0.0`), real rank-64 attention LoRA + `dr_cispo` chunked/Triton updates via `FrontierRLRunner`, Nemotron 3.5 Super VL sweep + 5-model Appendix export, and opt-in Inkling 2 Small `TinkerRLRunner`. |

Plan a Colab Ultra run directly from the CLI:

```bash
stateset-agents rl --cloud colab --gpu-type A100-80GB --model Qwen/Qwen3-8B --algorithm gspo --json
```

---

## Pick the right notebook for what you want to do

```
                       ┌─────────────────────────────────────────────┐
                       │  Just installed.                            │
                       │  Want to ship a fine-tune tonight.          │
                       └────────────────────┬────────────────────────┘
                                            │
                                            ▼
                             quickstart_first_finetune.ipynb
                                  (~3 h on A100, $2)
                                            │
            ┌───────────────────────────────┼───────────────────────────────┐
            │                               │                               │
            ▼                               ▼                               ▼
   I want hard numbers          I want a multi-turn               I want function-
   for the whitepaper           customer-support agent            calling behavior
            │                               │                               │
            ▼                               ▼                               ▼
   whitepaper_v1_gsm8k_         customer_support_4h.ipynb       tool_calling_agent_
   benchmark.ipynb              (~3 h on A100)                  demo.ipynb (~2 h)
   (~45 min)                                                            │
            │                               │                               │
            └───────────────────────────────┼───────────────────────────────┘
                                            │
                                            ▼ (after training a model + serving)
                                grade_and_curate_demo.ipynb
                                  (chat → grade → curate)
                                            │
                                            ▼
                              sft_from_curated_demo.ipynb
                                (prepare → SFT → next adapter)
                                            │
                                            └──► back to top of pipeline
```

## The fourteen core notebooks

| Notebook | Stage | A100 runtime | Cost | What it produces |
|----------|-------|--------------|------|------------------|
| [`improve_your_agent_5min.ipynb`](./improve_your_agent_5min.ipynb) | Five-minute win | ~2 min | $0 | No GPU, no API key. `pip install stateset-agents` -> ingest sample logs -> grade + curate with `stateset-agents improve` -> curated JSONL + graded report, in one sitting. Same flow as [`examples/five_minute_demo.sh`](../examples/five_minute_demo.sh). |
| [`quickstart_first_finetune.ipynb`](./quickstart_first_finetune.ipynb) | First touch | ~3 h | ~$2 | Working LoRA adapter on a multi-turn customer-support corpus, REPL-tested, with provenance JSON for handoff. Mirrors [Cookbook Recipe 1](../docs/COOKBOOK.md). |
| [`customer_support_3seed_judge.ipynb`](./customer_support_3seed_judge.ipynb) | Canonical whitepaper result | ~25 min | ~$0.70 | **The whitepaper §11.7 publication-gate notebook.** Three seeds (42 / 1337 / 2026), both rubric and LLM-judge eval (local `Qwen2.5-1.5B-Instruct` judge — no API key), KL anchor enabled. Closes the keyword-rubric-blindness gap exposed by `customer_support_4h.ipynb`. |
| [`whitepaper_v1_comparative_trainers.ipynb`](./whitepaper_v1_comparative_trainers.ipynb) | Comparative result for §5.6 / §11.3 | ~45 min | ~$1.30 | **TRL GRPO vs GSPO vs DAPO on the §11.7 protocol.** Three trainers × three seeds = nine training runs, same rubric + LLM-judge eval as §11.7. Fills the comparative trainer table that's currently empty in the whitepaper. |
| [`vllm_speedup_benchmark.ipynb`](./vllm_speedup_benchmark.ipynb) | First-party speedup number for §6.4 | ~20 min | ~$0.50 | HF `generate` vs vLLM throughput sweep over `prompt_batch_size ∈ {1, 8, 32, 128}` × `num_generations=4` × `max_tokens=512` on Qwen2.5-0.5B-Instruct. Headline row → §6.4 "Validated configuration." |
| [`whitepaper_v1_gsm8k_benchmark.ipynb`](./whitepaper_v1_gsm8k_benchmark.ipynb) | RL train, verifiable (binary reward) | ~45 min | ~$0.50 | Schema-compliant benchmark JSON for §11.7 of the whitepaper. GSM8K math reasoning under GSPO with binary 0/1 reward. Produced [the proof-of-life result](../benchmark_results/whitepaper_v1/gsm8k_qwen3_5_0_8b_gspo_proof_of_life.json) — see issue #16 for the all-zero-groups pathology that motivated v2. |
| [`whitepaper_v1_gsm8k_benchmark_v2.ipynb`](./whitepaper_v1_gsm8k_benchmark_v2.ipynb) | RL train, verifiable (dense reward) | ~45 min | ~$0.50 | Same trainer/config/compute as v1 but swaps in `PartialCreditGSM8KReward` (0.0 / 0.2 / 0.5 / 1.0 tiers) so within-group variance stays non-zero on a weak base model. Clean A/B against v1 — only the reward shape changes. |
| [`customer_support_4h.ipynb`](./customer_support_4h.ipynb) | RL train, multi-turn dialogue | ~3 h | ~$2 | LoRA adapter for the 24-scenario customer-support corpus under GSPO. The framework's multi-turn differentiator. |
| [`tool_calling_agent_demo.ipynb`](./tool_calling_agent_demo.ipynb) | RL train, function calling | ~2 h | ~$1.20 | Tool-using agent with the bundled 3 sample tools (weather, calculator, search). |
| [`grade_and_curate_demo.ipynb`](./grade_and_curate_demo.ipynb) | Curate | ~5 min | <$0.10 | Curated JSONL of high-scoring (prompt, response) pairs from your captured transcripts. |
| [`sft_from_curated_demo.ipynb`](./sft_from_curated_demo.ipynb) | SFT closure | ~15 min | ~$0.30 | LoRA adapter trained on the curated examples. Closes the chat → grade → curate → SFT loop. |
| [`ecommerce_returns_agent.ipynb`](./ecommerce_returns_agent.ipynb) | RL train, multi-turn × tool calling | ~2 h | ~$1.20 | Returns specialist that **combines both pillars**: multi-turn dialogue *and* the right tool call against a composite (60% rubric, 40% tool) reward. Replaces the stub tools with real Shopify/Stripe in production. |
| [`judge_driven_training_loop.ipynb`](./judge_driven_training_loop.ipynb) | Closed-loop RLHF approximation | ~90 min | ~$0.80 | Two consecutive GSPO iterations, each evaluated by a local `Qwen2.5-1.5B-Instruct` judge. The cheapest realistic version of the RLHF loop short of human labels — `train → judge → curate → retrain`. |
| [`rag_agent_finetune.ipynb`](./rag_agent_finetune.ipynb) | RL train, retrieval-augmented | ~75 min | ~$0.50 | Tiny BM25 retriever + a 10-doc KB + a `GroundingReward` that penalizes uncited claims. Teaches the agent *when* to lean on retrieved context and *not* to hallucinate when retrieval fails. |

Three legacy notebooks (`00_environment_setup.ipynb`, `01_qwen_support_agent_gspo.ipynb`, `02_qwen_sales_agent_gspo.ipynb`) remain for backward compatibility but are superseded by the fourteen above.

## Common patterns across notebooks

Every notebook:

- **Pins the framework** via `git clone --quiet` + `git checkout <commit>`. The commit is named explicitly in the first cell so users see what they're running.
- **Seeds all RNGs** via `set_all_seeds(42)` — covers Python `random`, NumPy, PyTorch (CPU + CUDA), Transformers in one call.
- **Uses `train_with_gspo()` as the trainer entry point** when training (the older `GSPOTrainer(...)` direct constructor is broken — see CHANGELOG 0.12.0).
- **Writes a schema-compliant JSON result** conforming to `benchmark_results/SCHEMA.md` when producing benchmark numbers.
- **Detects GPU** with `torch.cuda.is_available()` and falls through gracefully when missing.

## When to use what

| Situation | Notebook |
|-----------|----------|
| "Five minutes, no GPU, just show me the grade -> curate loop" | `improve_your_agent_5min` |
| "I just want to see this work" | `quickstart_first_finetune` |
| "Reproduce a whitepaper benchmark (binary reward)" | `whitepaper_v1_gsm8k_benchmark` |
| "Reproduce a whitepaper benchmark (dense reward, A/B)" | `whitepaper_v1_gsm8k_benchmark_v2` |
| "Train for a client's customer support" | `customer_support_4h` |
| "My agent needs to call APIs" | `tool_calling_agent_demo` |
| "I have transcripts to grade" | `grade_and_curate_demo` |
| "I have curated examples to SFT on" | `sft_from_curated_demo` |
| "Build a returns agent that calls APIs" | `ecommerce_returns_agent` |
| "Approximate RLHF with no human labels" | `judge_driven_training_loop` |
| "Train a RAG-grounded agent" | `rag_agent_finetune` |
| "I want to see what the platform does in 5 seconds, no GPU" | Run `make demo-all` from a clone (not in Colab) |

## Running locally instead of Colab

Each notebook works locally too — same commands, but skip the `git clone /content/...` cell and run from the repo root:

```bash
pip install -e ".[training,trl]"
pip install jupyterlab ipykernel
jupyter lab
```

For GPU training, install a CUDA-enabled PyTorch build that matches your NVIDIA driver.

## CI gating

All ten core notebooks are JSON-validated in CI on every PR that touches them. See [`.github/workflows/benchmark-smoke.yml`](../.github/workflows/benchmark-smoke.yml).

For the algorithmic details behind these notebooks: [`docs/WHITEPAPER.md`](../docs/WHITEPAPER.md).
For the broader developer journey: [`docs/PLATFORM_TOUR.md`](../docs/PLATFORM_TOUR.md).
For copy-paste recipes that mirror these notebooks: [`docs/COOKBOOK.md`](../docs/COOKBOOK.md).
