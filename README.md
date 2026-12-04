<div align="center">

# StateSet Agents

**The RL improvement control plane for deployed AI agents.**

[![PyPI version](https://img.shields.io/pypi/v/stateset-agents.svg)](https://pypi.org/project/stateset-agents/)
[![CI](https://github.com/stateset/stateset-agents/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/stateset/stateset-agents/actions/workflows/ci.yml)
[![Security](https://github.com/stateset/stateset-agents/actions/workflows/security.yml/badge.svg?branch=master)](https://github.com/stateset/stateset-agents/actions/workflows/security.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: BUSL-1.1](https://img.shields.io/badge/License-BUSL--1.1-green.svg)](LICENSE)
[![Whitepaper v0.13.4](https://img.shields.io/badge/whitepaper-v0.13.4-blue)](docs/WHITEPAPER.md)
[![First-party result](https://img.shields.io/badge/§11.7-judge%20%2B0.079%20%E2%9C%93-brightgreen)](benchmark_results/whitepaper_v1/customer_support_3seed_judge_qwen25_05b_instruct.json)

</div>

👉 Start here: the one‑page, boring path is in [QUICKSTART.md](QUICKSTART.md). It covers:

- pip install → ingest sample logs → improve (grade/curate) → one GRPO dry‑run (stub/HF) → serve
- remote training defaults to Modal (unverified; fail‑closed), with other providers still available

> **v1.2.0 Amazon Ergo (1.1T MoE), Controlled Frontier RL, Rust Core v0.3.0 & Live RL Cockpit:** first-class audited support for **Amazon Ergo** (`Amazon-FMR/Ergo` MXFP4, `Ergo-mxfp8`, `Ergo-bf16` — 1.1T/55B-active MoE, 1M context, `layers.*.attention.{wqkv,wo}` LoRA SFT/RL & 3D Weight Studio presets), memory-efficient chunked/Triton GSPO·DAPO·GEPO·VAPO·Dr. CISPO (`99.61%` 16k Qwen3 logit VRAM saved), **Rust Core `stateset_rl_core` v0.3.0** (6 Rayon-parallel kernels — up to **105.3x** binary rubric scoring, **40.1x** GAE, Schulman `k1`/`k2`/`k3` KL, and Kish ESS ratio stats), fail-closed off-policy **Rollout Health Guard** (`assess_rollout_health` skipping poisoned `ROLLBACK` updates before `backward()`/`step()`), controlled multi-algorithm **`stateset-agents benchmark-rl`** harness with SHA-256 scorecards, **Production Trace-to-Sandbox Compiler**, disaggregated async vLLM LoRA hot-swap sync, **7 concurrent verifiable MCP sandboxes** (`commerce`, `coding`, `sql`, `rest_api`, `docker_code`, `web_agent`, `client_matter`), WebGL2 **3D Weight Studio & Live RL Cockpit v1.2**, **full-lifecycle River AI `0.11`**, **43 annotated stdio / 36 Streamable HTTP MCP tools**, and the `@stateset/agents@1.2.0` TypeScript SDK. See [docs/CONTROLLED_RL_STACK.md](docs/CONTROLLED_RL_STACK.md), [docs/OPEN_WEIGHT_RL.md](docs/OPEN_WEIGHT_RL.md), and [docs/WEIGHT_STUDIO.md](docs/WEIGHT_STUDIO.md).

```bash
# Launch the interactive 3D Weight Studio & Live RL Cockpit v1.2
stateset-agents studio --port 8765

# Benchmark Dr. CISPO vs GSPO vs DAPO vs GRPO + poisoned rollback proof & Rust v0.3.0 kernels
stateset-agents benchmark-rl --objectives dr_cispo,gspo,dapo,grpo --markdown
stateset-agents rl --rust-bench --json

# Run the verifiable Open-Weight RL shootout & cloud blueprint planner
stateset-agents rl --run-shootout --json
stateset-agents rl --model Qwen/Qwen3-8B --algorithm dapo --cloud modal --gpus 4 --json
```

---

StateSet Agents is a production‑oriented RL stack for training and serving LLM‑backed agents that improve through **multi‑turn interaction**. The library provides:

- An **improvement loop** that turns your agent's own logs into a better agent: `ingest` → `improve` (grade → curate) → fine‑tune.
- Async‑first **agent APIs** (`MultiTurnAgent`, `ToolAgent`) with Hugging Face and stub backends.
- **Environments** for conversational and task‑oriented episodes.
- **Trajectories** and value/advantage utilities tailored to dialogue.
- Composable **reward functions** (heuristic, domain, multi‑objective, neural, LLM‑judge, and a proof‑backed [StateSet NSR verifier](docs/NSR_INTEGRATION.md) for RLVR‑style verifiable rewards).
- A family of **group‑based policy‑optimization trainers** (GRPO, GSPO, GEPO, DAPO, VAPO) plus experimental PPO and RLAIF; all trainers evaluate one declarative [`PolicyObjective`](docs/OBJECTIVES.md) (GRPO, Dr. GRPO, BNPO, DAPO, GSPO, GSPO-token, GEPO, RLOO, REINFORCE++-baseline, CISPO, PPO) verified against loop references, Hypothesis invariants, and TRL 1.12.
- **Offline RL algorithms** (experimental, `stateset_agents.experimental.offline_rl`) for learning from logged conversations (BCQ, BEAR, CQL, IQL, Decision Transformer).
- **Sim‑to‑Real transfer** (experimental, `stateset_agents.experimental.sim_to_real`) for training in simulation and deploying to real users (domain randomization, system identification, progressive transfer).
- **Continual learning + long‑term planning** utilities (replay/LwF/EWC, plan context injection).
- An **MCP server** so Claude Code/Desktop — or any MCP client — can drive the loop conversationally.
- Optional **performance layers** (vLLM generation, Rust acceleration, distributed training, HPO, FastAPI service).
- A native, policy-versioned [asynchronous rollout control plane](docs/ASYNC_ROLLOUTS.md)
  with bounded backpressure, explicit staleness limits, sampler log-probability
  evidence, importance correction, auditable drop/reject counters, and a
  failure-safe multi-producer/serialized-learner runtime.
- A versioned, capability-checked [training backend protocol](docs/TRAINING_BACKENDS.md)
  for delegating the same experiment to specialized engines without silently
  changing its model, data, environment, reward, or algorithm configuration.
- A fail-closed OpenRLHF adapter for version-pinned PPO, GRPO, and GSPO engine
  execution; live GPU conformance remains an explicit evidence gate.
- A fail-closed verl adapter for version-pinned PPO/GRPO execution with
  content-addressed inputs and explicit Hydra configuration; live GPU
  conformance remains an explicit evidence gate.
- A fail-closed NeMo RL adapter for version-pinned, distributed math GRPO from
  a pinned source checkout, with immutable model/data inputs and forced
  reusable checkpoints; live GPU conformance remains an explicit evidence gate.
- A portable external-backend conformance gate that rehashes copied checkpoint
  bytes and requires one semantically aligned NeMo RL, OpenRLHF, and verl record
  before the adapter roster can be called complete.
- Immutable conformance execution envelopes that bind provider tier,
  digest-pinned images, exact GPU topology/disk, workload and total pod-lifetime
  bounds, and spend ceilings. The RunPod launcher performs a free public-catalog
  plan, requires explicit spend confirmation, rechecks the authoritative pod
  price after allocation, arms a remote self-destruct, and always retains a
  cost record while keeping a cleanup lease until termination is confirmed.

StateSet's focus is the complete improvement loop: preserve the agent's
multi-turn production traces, turn them into reproducible rewards and
evaluations, train through the most appropriate backend, and deploy the result
with lineage. Multi-turn generation is now available in several trainer
libraries; the differentiator here is keeping that whole loop coherent and
measurable.

### Current verification status

The `v1.2.0` release-candidate tree completed its local Linux Python 3.12
verification suite on **2026-12-01** with **9,323 passing tests and 77.58%
full-repo coverage** (`fail_under = 77`), **0 Medium/High/Critical Bandit
findings**, **0 strict `mypy --all` errors across all 426 packaged Python
modules**, **23/23 native Cargo tests** for `stateset_rl_core==0.3.0` (up to
**105.3x** binary rubric scoring and **40.1x** GAE vs. NumPy), live loopback
disaggregated async vLLM LoRA hot-swap soak + poisoned-batch `ROLLBACK` tests,
controlled multi-algorithm `benchmark-rl` SHA-256 scorecard
([`benchmark_results/controlled_frontier_rl/v1_2_benchmark_scorecard/scorecard.md`](benchmark_results/controlled_frontier_rl/v1_2_benchmark_scorecard/scorecard.md)),
live loopback Node.js `@stateset/agents` → Weight Studio E2E across all **36**
Streamable HTTP MCP tools and SSE events, `examples/getting_started/smoke.sh`,
clean `twine check`, isolated wheel smoke, and `@stateset/agents`
TypeScript/Node checks (`10/10` + `tsc` + `npm pack`). `stateset-agents==1.1.0`
is live on PyPI and GitHub Releases (`v1.1.0`).

Earlier multi-platform matrix baselines (`v0.64.2`: 8,437 passed across Linux
3.10–3.13 and Windows 3.10/3.13; `v0.54.0` matrix evidence) remain historical
context and should not be read as live-GPU certification of every newer
checkpoint or platform. Component maturity tiers (`stable` vs `beta` vs
`experimental`) are enforced in
[`contracts/component_maturity_v1.json`](contracts/component_maturity_v1.json),
and retained evidence lives in the [proof ledger](docs/PROOFS.md).

- **RL objectives:** every native trainer evaluates one declarative
  [`PolicyObjective`](docs/OBJECTIVES.md); the eleven presets are verified by
  explicit-loop references, Hypothesis invariants, a numeric pin against TRL
  1.12, and deterministic per-trainer goldens. The GRPO trainers train on the
  exact generated token ids with per-token ratios, KL, entropy, and optional
  PPO-style inner updates; before `v0.50.0` they recorded no log-probs and
  trained as unclipped REINFORCE on re-tokenised text.
- **Engine rollouts stay on-policy:** `MultiTurnAgent.set_rollout_backend`
  samples through vLLM, the trainers push the policy's weights into the engine
  after every optimizer step, and `old_logprobs_source="sampler"` importance-
  corrects rollouts from a lagging engine. Proven live on vLLM 0.28 / A40 for
  full weights and a LoRA adapter: the engine-vs-policy log-prob gap of the
  sampled tokens returns to bf16 noise after the sync (retained in
  [`benchmark_results/vllm_rollout_check/`](benchmark_results/vllm_rollout_check/README.md)).
- **Measured comparisons:** the matched 1.5B GSPO shootout (protocol v5.1,
  Qwen2.5-1.5B, GSM8K, 200 steps, three seeds, one L40S) finds **parity with
  direct TRL 1.12**: mean held-out gain +2.08 vs +1.82 points (paired
  difference +0.26, 95% CI [−7.5, +8.0]) at 0.993 vs 0.999 samples/s
  ([`benchmark_results/framework_comparison_v5_1/`](benchmark_results/framework_comparison_v5_1/README.md)).
  Both legs do identical work per step and sample identically; earlier
  protocols (v4, v5) were stopped when they proved unmatched, and native GSPO
  was 4.4× slower until rollout generation was batched in `v0.65.0`. No quality
  superiority is claimed. This run used a pre-release harness, so it is not
  A+ gate evidence until repeated at the frozen release commit. The older 0.5B
  A40 shootouts showed throughput parity and no learning signal at that scale;
  their native-GSPO rows remain withdrawn (see
  [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).
- **Auditable rented-compute cost:** schema-v2 comparison rows are bound to one
  exact shootout manifest. The publication gate can require every RunPod pod
  lifecycle record, verify its post-allocation rate, observed lifetime,
  manifest/harness identity, unique pod ID, and confirmed termination, and
  report the total provider-derived estimate alongside quality and throughput.
- **One fail-closed A+ decision:** `benchmarks/a_plus_gate.py` revalidates the
  competitive, strong multi-node scaling, recovery, 12-hour soak, five-provider,
  standard-agent, 7–9B flagship, and publish-readiness bundles together and
  requires every harness result to match one immutable release commit.
- **Source-bound provider canaries:** schema-v2 River, RunPod, Fireworks,
  CoreWeave, and Nebius reports now carry the exact clean harness commit and
  framework version. Historical schema-v1 or unrelated fresh canaries cannot
  satisfy the A+ gate.
- **Current Python release:** `stateset-agents==1.16.1`, published from the
  annotated release tag with build attestation and an isolated wheel smoke test.
- **Node client:** the typed, zero-runtime-dependency `@stateset/agents`
  package is tested and release-wired in [`npm/`](npm/). Its first registry
  publication remains pending because npm trusted publishing cannot create a
  new package; an `@stateset`-scoped automation token must bootstrap version
  one before subsequent releases can use OIDC.
- **Live providers:** RunPod and River passed the `v0.54.0` tag canaries and
  have retained end-to-end evidence. Fireworks failed closed without
  `FIREWORKS_API_KEY` and `FIREWORKS_ACCOUNT_ID`, creating no billable
  resources. Container publication likewise remains owner-config blocked.
  CoreWeave CKS/Dedicated Inference and Nebius Serverless AI are fully
  integrated and unit-pinned; their live certification remains open alongside
  Fireworks lifecycle and Modal transport. None are promoted automatically.
- **Frontier models:** GLM-5.3-Flash and Qwen3.8-Flash-Next are integrated and
  smoke-tested; their production certification still requires retained live
  training and serving evidence.
- **Release governance:** `make release-governance` validates the canonical
  [component maturity](contracts/component_maturity_v1.json) and
  [security response](contracts/security_response_v1.json) contracts. CI and
  package publication fail closed if evidence, limitations, graduation
  criteria, stable API references, or response targets drift.
- **Standard agent benchmarks:** a manifest-driven τ³-bench and BFCL V4 runner
  (SWE-bench Verified optional) now executes paired base-versus-trained matrices,
  drives multi-stage official suite commands without a shell, verifies clean
  pinned upstream checkouts and fresh confined artifacts, derives scores from
  identical ordered per-task records, proves that each evaluator receives its
  immutable model revision (or verifies it from a local checkpoint marker),
  binds both policy revisions and the trained artifact digest, retains raw
  results and failures in portable bundles, re-hashes those retained bytes at
  publication time, and rejects
  publication unless every suite clears the three-seed significance and
  cost-accounting gate. The suites still require measured execution; an
  implemented runner is not a benchmark result.
- **Public product-use benchmark:** [`benchmarks/product_use/`](benchmarks/product_use/)
  provides versioned MCP tasks, example traces, and a scorer that runs the
  real tools for teaching and evaluating how agents use StateSet. Public scores
  are separate from GPU performance evidence; private holdouts are required
  for a leaderboard.
- **Distributed evidence collection:** a shell-free manifest runner executes
  the two-node, three-seed soak and fault matrix, rotates scenario order,
  measures wall time outside provider adapters, hashes retained artifacts,
  accounts for failures, and invokes the strict publication gate. Live
  execution and the 12-hour soak remain pending.

### What makes this an A+ framework

StateSet is currently a strong beta with an A−-level engineering foundation;
an A+ claim requires measured outcomes, not more algorithm names. The shortest
credible path is:

1. Finish the corrected, equal-compute 1.5B native-GSPO versus direct-TRL
   v4 matrix (its checked-in six-pair dry run passes), then run the immutable
   7–9B three-seed flagship and require a
   positive paired 95% confidence bound on held-out quality.
2. Run the same experiment contract through verl, NeMo RL, and OpenRLHF and
   report throughput, peak memory, total provider cost, and quality together.
3. Retain a multi-node training run, the complete fault matrix, and a 12-hour
   soak proving no lost or duplicate updates and bounded policy staleness.
4. Execute the official τ³-bench and BFCL V4 pipelines (plus optional SWE-bench
   Verified) on base and trained policies rather than treating implemented
   adapters as benchmark results.
5. Close npm, container, Fireworks, Modal, CoreWeave, and Nebius live evidence,
   then obtain an independent reproduction and security review.

The multi-node scaling path is now executable rather than aspirational:
`benchmark-scaling-multi-node-run` accepts a shell-free provider launcher,
binds every run to the clean harness commit, gathers hashed physical-node IDs
from the distributed ranks, verifies ranks per node, and re-hashes each saved
policy. Live provider execution remains the evidence still to collect.
The repository also includes a concrete budget-bounded RunPod adapter with
private-DNS rendezvous, distinct-machine attestation, per-node watchdogs,
unconditional cleanup, and retained per-pod cost records. Standard RunPod Pod
networking is only 100 Mbps, so the adapter is documented as a
functional/negative-evidence path rather than a shortcut to a passing claim.
For the publication path, a provider-neutral Kubernetes adapter now supports
CoreWeave CKS and Nebius clusters using digest-pinned images, Indexed-Job DNS,
hard node anti-affinity, an enforced RDMA/fabric resource, immutable commit
checkout, rank-zero artifact retrieval, and unconditional resource cleanup.

The acceptance gates and exact evidence still missing are tracked in
[`docs/ROADMAP.md`](docs/ROADMAP.md). Until they pass, StateSet claims a
well-tested trace-to-policy control plane—not general RL-framework leadership.

---

## The improvement loop

Your agent already produces conversation logs. They are a training set.

```bash
pip install stateset-agents

# 1. Bring your own logs — OpenAI chat format or LangChain traces
stateset-agents ingest --format openai --input my_agent_logs.jsonl --output transcripts/

# 2. Grade every conversation, curate the best turns, get your next command
stateset-agents improve run \
  --transcripts transcripts/ \
  --reward customer_support \
  --output improved/

# 3. Train on what worked (the exact command is printed in improved/next_steps.md)
python scripts/sft_from_curated.py --dataset improved/curated.jsonl --base-model <model>
```

**No GPU?** Step 3 is the only part that needs one. `train-remote` rents one,
trains, proves the model learned, and gives the hardware back:

```bash
stateset-agents train-remote --provider runpod --gpu "NVIDIA H100 80GB HBM3" \
  --dataset improved/curated.jsonl --base-model meta-models/Muse-Glimmer-30B \
  --container-disk-gb 160 --eval-prompts held_out.txt --max-cost 5
```

The pod is terminated on every exit path — success, failure, timeout, or your
laptop dying mid-run — and `--max-cost` refuses to start a run that could
exceed your ceiling. Alongside the adapter you get `eval_results.json`: the
base model's answers next to the fine-tuned model's, on prompts it never
trained on, with pass/fail assertions if you wrote them.

**Then talk to what you trained:**

```bash
stateset-agents chat-remote --base-model meta-models/Muse-Glimmer-30B \
  --adapter outputs/sft_v1
```

Every conversation is saved in the format `ingest` accepts — so the loop
closes: chat → ingest → improve → train → chat.

### Getting started — pick your substrate

| you have | start here |
|---|---|
| **Nothing but an API key** (no GPUs, ever) | [`docs/GETTING_STARTED_RIVER.md`](docs/GETTING_STARTED_RIVER.md) — train, self-improve, and RL-tune through River's remote autograd; zero machines rented |
| **A few dollars for rented GPUs** | [`docs/GETTING_STARTED_API.md`](docs/GETTING_STARTED_API.md) — zero to calling your own fine-tuned model over an OpenAI-compatible API |
| **Bigger jobs on rented GPUs** | [`docs/RUNPOD_GUIDE.md`](docs/RUNPOD_GUIDE.md) — GPU/disk sizing, spot pricing, multi-GPU sharding, merged serving for hybrid models, and every failure mode we hit |
| **Five minutes and curiosity** | `bash examples/five_minute_demo.sh` — the whole loop offline, no GPU, no key |

### Choose a training provider

The provider changes where compute runs and where the trained result lives; it
does not change the dataset or experiment contract. Start with RunPod when you
want model weights back, or River when you want managed remote-autograd RL
without operating a GPU machine.

| Provider | Compute model | Result | Current evidence |
|---|---|---|---|
| **RunPod** | Rented GPU machine | Local adapter and evaluation artifacts | Live end-to-end training, serving, cost, and cleanup evidence |
| **River AI** | Managed remote autograd | Hosted `river://` checkpoint | Live SFT/RL training and held-out sampling evidence |
| **CoreWeave** | Bare-metal CKS training; Dedicated Inference | Local adapters; hosted BYOW model | Integration and cleanup unit-pinned; live certification pending ([guide](docs/COREWEAVE_PROVIDER.md)) |
| **Nebius** | Serverless AI jobs and endpoints | Local adapters; hosted vLLM model | Integration and cleanup unit-pinned; live certification pending ([guide](docs/NEBIUS_PROVIDER.md)) |
| **Fireworks AI** | Managed fine-tuning and serving | Hosted LoRA, with optional local artifacts | Integration complete; live full-lifecycle certification pending |
| **Tinker** | Managed remote autograd | Hosted sampler and training-state pointers | Inkling-Small SFT loop unit-pinned; live certification pending ([guide](docs/MANAGED_TRAINING_PROVIDERS.md)) |
| **Prime Intellect Lab** | Managed verifiers/OpenEnv RL | Hosted Prime run pointer | Config/CLI lifecycle unit-pinned; live certification pending ([guide](docs/MANAGED_TRAINING_PROVIDERS.md)) |
| **Hugging Face** | GPU Jobs and Inference Endpoints | Writable bucket artifact pointer; hosted endpoint | Job/endpoint lifecycles unit-pinned; live certification pending ([guide](docs/MANAGED_TRAINING_PROVIDERS.md)) |
| **Together AI** | Managed supervised fine-tuning | Hosted tuned-model pointer | Upload/train/poll/cancel lifecycle unit-pinned; live certification pending ([guide](docs/MANAGED_TRAINING_PROVIDERS.md)) |
| **Modal** | Rented serverless GPU | Local artifacts | Dataset upload, named Secrets, region/multi-GPU wiring, output commit/download, and per-job Volume cleanup implemented; live certification pending |
| **Local** | Your machine or cluster | Local artifacts | Unit-tested reference path |

Inspect capabilities and model evidence from the installed release:

```bash
stateset-agents remote-providers --json
stateset-agents model-support --json
```

Before paying for a frontier-model run, ask RunPod for a non-billable plan:

```bash
stateset-agents train-remote --provider runpod \
  --dataset data/train.jsonl --base-model Qwen/Qwen3.8-Flash-Next \
  --plan-only
```

`--plan-only` never contacts or provisions RunPod. Estimated frontier plans
must also have an explicit `--max-cost` before they can execute. The full
evidence rules and promotion stages are in
[`docs/MODEL_PROVIDER_CERTIFICATION.md`](docs/MODEL_PROVIDER_CERTIFICATION.md).

Both guides are written from live runs — the pitfalls listed are ones we
actually paid for. What the loop has proven, with numbers:
[`docs/rl-vibe.md`](docs/rl-vibe.md); every claim's evidence status:
[`docs/PROOFS.md`](docs/PROOFS.md).

### It works. Here is the receipt.

140 support conversations, three epochs, about a dollar of rented H100 —
answering an order number it had never seen:

| | |
|---|---|
| **Base model** | `to=self` … *"We need to respond. No context. Probably we don't have access to order tracking…"* — never answers the customer |
| **Fine-tuned** | *"Thanks for reaching out to StateSet Support! I checked right away: your order #77701 is on the way — it left our warehouse and should arrive within 3 business days. Anything else I can help with? — Astra @ StateSet"* |

Every row below is a run that actually happened, on rented hardware, with
the artifact returned — not a mock and not a plan:

| Proven | Evidence |
|---|---|
| Muse Glimmer 30B (63GB, multimodal) | 258MB adapter; persona learned from 140 examples; base model could not answer at all |
| Nemotron 3.5 Lightning (hybrid Mamba/MoE) | Learns the same task, but needs 8 epochs to hold a brand name where Muse needs 3 |
| Qwen3.8-27B (hybrid, multimodal) | Fine-tuned the week it shipped: 2/2 held-out assertions, $0.96 |
| A model too big for one card | 63GB checkpoint sharded across two 48GB cards (`0=24 module(s), 1=36 module(s)`) |
| The RL core, not just SFT | GSPO on a real GPU: target-token probability 2.8e‑05 → 0.125 in 40 steps, re-proved weekly |
| Multi-turn memory | `chat-remote` resolved *"I got double charged for it"* to the order number from the previous turn |
| **The loop raises a ceiling** | On compound requests gen‑1 was never trained on: base 0/12, gen‑1 **2/12**, gen‑2 — trained only on gen‑1's machine-curated sampled successes — **10/12**, reproduced twice ([`FLYWHEEL_HEADROOM.md`](docs/FLYWHEEL_HEADROOM.md)) |
| **Serve it over HTTPS** | `serve-remote`'s endpoint answered live: an authenticated `POST /v1/chat/completions` against `https://<pod-id>-8000.proxy.runpod.net` returned a completion from a vLLM server the platform brought up on a rented H100 |
| **The loop replicates — as a product** | Second domain (IT helpdesk), 35× smaller model (0.8B), one `stateset-agents flywheel` command, reproduced twice: 0/12 → 7/12 and 0/12 → **11/12**, harvest rate rising to 42.7% and 57.9%, ~$3/run ([`FLYWHEEL_DOMAIN2.md`](docs/FLYWHEEL_DOMAIN2.md)) |
| The loop holds under contamination | Machine-curated data trains a second generation with no manual data work ([`FLYWHEEL_EXPERIMENT.md`](docs/FLYWHEEL_EXPERIMENT.md), limitations included) |

**Every claim above is tracked in [`docs/PROOFS.md`](docs/PROOFS.md)** —
what kind of proof backs it (scheduled re-verification, a retained live run,
or a pinned test) and which rows are still automation-pending.

What is **not** yet proven is labelled as such throughout — the starter
table's ✅ column marks which models have actually been trained rather than
merely wired up. The River provider is live-verified as of 2026-08-18 —
their SDK finally landed on PyPI (Python ≥3.12) and the first real run
trained and sampled a checkpoint through our executor unchanged.

`improve` writes three things: `improve_summary.json` (machine‑readable scores
and per‑reward breakdown), `curated.jsonl` (the turns above your threshold, ready
to train on), and `next_steps.md` (runnable training commands — regression‑tested
against the real CLI so they never drift).

**Try it in five minutes, offline, no GPU and no API key:**

```bash
bash examples/five_minute_demo.sh
```

It writes sample logs, runs the whole loop, and shows you the graded output.
Colab version: [`notebooks/improve_your_agent_5min.ipynb`](notebooks/improve_your_agent_5min.ipynb).

**Or let an agent drive it:**

```bash
pip install "stateset-agents[mcp]"
claude mcp add stateset-agents -- stateset-agents mcp --workspace .
```

32 annotated MCP tools (25 3D Weight Studio + 7 improve/finetune), live
Streamable HTTP MCP (`POST /api/weight-studio/mcp`) with bearer/read-only auth
and real-time 3D browser sync, 8 live `stateset://studio/*` MCP resources, and 7 guided workflow prompts — see
[`docs/MCP_SERVER.md`](docs/MCP_SERVER.md).

Check what has actually been proven—not merely registered—with
`stateset-agents model-support`. Its schema-versioned output separates unit
coverage, live hardware attempts, and successful inference by provider.

---

## What's new

**v1.16.1 (latest release; publication triggered by tag):**

- Adds `Qwen/Qwen4-35B-A3B` for text LoRA SFT, GSPO, and frontier RL. Install `stateset-agents[qwen4]` and preview the pinned checkpoint with `stateset-agents frontier-sft --model qwen4-35b-a3b --dry-run`.
- The OpenAI-compatible gateway can forward `qwen4-35b-a3b` to QwenCloud with `INFERENCE_BACKEND=qwencloud` and a regional `DASHSCOPE_API_KEY`.

**v1.16.0:**

Adds zero-eager-torch trajectory diversity and rollout deduplication mode-collapse auditing (audit_trajectory_diversity: L2-normalized pairwise cosine similarity, greedy reward-priority rollout deduplication, Hill effective unique trajectory count, adaptive sampling temperature scaling, and DIVERSITY_HEALTHY/REDUNDANCY_WARN/MODE_COLLAPSE verdicts) plus verifiable Zone-of-Proximal-Development curriculum frontier scheduling (schedule_curriculum_frontier: 4*p*(1-p) frontier scoring, reward variance and staleness weighting, mastery and stuck task retirement gating, minimum exploration floor, normalized sampling probabilities, and FRONTIER_OPTIMAL/SATURATED_EASY/STUCK_HARD verdicts). Ships Rust Core stateset_rl_core v0.17.0 with 36 Rayon-parallel native kernels (compute_trajectory_diversity_audit at 221.65x and compute_curriculum_frontier_schedule at 15.53x, 55/55 Cargo tests), an 18-section tamper-evident benchmark-rl scorecard (Section 17 proving live dedup-reweighted PyTorch updates under MODE_COLLAPSE and 91.46% ZPD frontier probability concentration while retiring mastered tasks to the 2.13% exploration floor), Weight Studio Live Cockpit v1.16 REST/card parity, 72 Stdio / 65 HTTP annotated MCP tools, @stateset/agents@1.16.0 SDK parity, and 439/439 strict mypy coverage.

**v1.15.0:**

Adds zero-eager-torch verifier reward-hacking and spurious-length correlation auditing (audit_reward_hacking: exact Pearson and Spearman length-vs-reward correlation, proxy-vs-gold Goodhart divergence gap, boilerplate repetition gaming score, per-sample flagging, fail-closed gradient scaling, and REWARD_CLEAN/HACKING_WARN/REWARD_HIJACKED verdicts) plus tool-call latency and cost SLA routing with circuit breakers (route_tool_sla_budget: exact per-tool p95 latency, timeout and error rates, marginal reward-per-USD value, CLOSED/HALF_OPEN/OPEN circuit breakers, normalized SLA routing weights, and SLA_HEALTHY/DEGRADE_TOOLS/CIRCUIT_OPEN verdicts). Ships Rust Core stateset_rl_core v0.16.0 with 34 Rayon-parallel native kernels (compute_reward_hacking_audit at 27.92x and compute_tool_sla_routing at 12.85x, 53/53 Cargo tests), a 17-section tamper-evident benchmark-rl scorecard (Section 16 proving fail-closed zero gradient blocking on a hijacked verbose batch vs live clean updates and circuit-breaker traffic isolation on failing tools), Weight Studio Live Cockpit v1.15 REST/card parity, 70 Stdio / 63 HTTP annotated MCP tools, @stateset/agents@1.15.0 SDK parity, and 438/438 strict mypy coverage.

**v1.14.0:**

Adds zero-eager-torch long-horizon trajectory context-window compaction planning (plan_context_compaction: turn-level reward, novelty, and recency signal-density knapsack selection under hard token budgets, pinned system and recent turn protection, compression and retained signal ratios, and fail-closed CONTEXT_FITS/COMPACT_TURNS/OVERFLOW_DROP verdicts) plus LoRA spectral effective-rank plasticity and catastrophic-forgetting auditing (audit_lora_plasticity: Roy-Vetterli spectral effective rank, update-to-base Frobenius norm ratios, anchor-weighted forgetting drift, per-layer rank reallocation and LR scaling, and PLASTICITY_HEALTHY/RANK_SATURATED/FORGETTING_RISK verdicts). Ships Rust Core stateset_rl_core v0.15.0 with 32 Rayon-parallel native kernels (compute_context_compaction_plan at 11.72x and compute_lora_plasticity_audit at 36.50x, 51/51 Cargo tests), a 16-section tamper-evident benchmark-rl scorecard (Section 15 proving 61.7% token compaction with 91.4% signal retention and live PyTorch SVD forgetting-risk detection), Weight Studio Live Cockpit v1.14 REST/card parity, 68 Stdio / 61 HTTP annotated MCP tools, @stateset/agents@1.14.0 SDK parity, and 437/437 strict mypy coverage.

**v1.13.0:**

Adds zero-eager-torch PagedAttention KV-cache prefix-sharing rollout scheduling (schedule_kv_cache_rollouts: prefix-group VRAM sharing ratio, raw vs effective GiB utilization, max safe concurrency headroom, recommended batch scaling, and fail-closed KV_HEALTHY/THROTTLE_CONCURRENCY/EVICT_OR_PREEMPT admission gating) plus 2-hop dependency-weighted multi-agent credit attribution across tool-calling DAGs (attribute_multi_agent_credit: exact zero-sum Dr. GRPO team advantages, cost-adjusted efficiency, Gini and entropy diagnostics, free-rider and bottleneck detection, and BALANCED_TEAM/FREE_RIDER_WARN/BOTTLENECK_COLLAPSE verdicts). Ships Rust Core stateset_rl_core v0.14.0 reaching the 30 Rayon-parallel native kernel milestone (compute_kv_cache_prefix_schedule at 17.20x and compute_multi_agent_credit at 65.10x, 49/49 Cargo tests), a 15-section tamper-evident benchmark-rl scorecard (Section 14 proving 77.8% prefix-sharing KV savings rescuing 8 concurrent 8192-token rollouts inside 4 GiB and live credit-weighted PyTorch updates separating BALANCED_TEAM from BOTTLENECK_COLLAPSE), Weight Studio Live Cockpit v1.13 REST/card parity, 66 Stdio / 59 HTTP annotated MCP tools, @stateset/agents@1.13.0 SDK parity, and 436/436 strict mypy coverage.

**v1.12.0:**

Adds zero-eager-torch adaptive reasoning-token budget utilization, overthinking waste detection, efficiency-calibrated reward deltas preserving length_penalty == 0.0 on outcome rubrics, and adaptive next-round budget sizing (evaluate_reasoning_budget: BUDGET_OPTIMAL, BUDGET_WARN, UNDER_BUDGETED, OVERTHINKING_COLLAPSE) plus speculative draft-verify rollout token acceptance rate, realized wall-clock speedup, draft-target KL drift audit, adaptive draft horizon K, and fail-closed SPEC_FAST/SPEC_DEGRADED/DISABLE_DRAFT routing (assess_speculative_rollout). Ships Rust Core stateset_rl_core v0.13.0 with 28 Rayon-parallel native kernels (compute_reasoning_budget_efficiency at 18.11x and compute_speculative_rollout_gate at 67.85x, 47/47 Cargo tests), a 14-section tamper-evident benchmark-rl scorecard (Section 13 proving budget tightening 1024 to 768 under overthinking collapse with live efficiency-shaped PyTorch updates and 2.38x speculative speedup vs fail-closed DISABLE_DRAFT fallback), Weight Studio Live Cockpit v1.12 REST/card parity, 64 Stdio / 57 HTTP annotated MCP tools, @stateset/agents@1.12.0 SDK parity, and 435/435 strict mypy coverage.

**v1.11.0:**

Adds zero-eager-torch disaggregated async policy-lag and sequence-KL exponential staleness decay with hard lag dropping, retained Kish ESS diagnostics, and fail-closed FRESH/STALE_WARN/SYNC_REQUIRED gating (apply_async_staleness_decay) plus Switch-Transformer/DeepSeek MoE expert router load-balancing auxiliary loss, normalized load entropy, exact Gini inequality, dead-expert detection, and BALANCED/IMBALANCED_WARN/EXPERT_COLLAPSE gating (assess_moe_router_health). Ships Rust Core stateset_rl_core v0.12.0 with 26 Rayon-parallel native kernels (compute_async_staleness_weights at 23.66x and compute_moe_router_health at 44.37x, 45/45 Cargo tests), a 13-section tamper-evident benchmark-rl scorecard (Section 12 proving staleness-weighted PyTorch updates and live 8-expert MoE router recovery from EXPERT_COLLAPSE with 6 dead experts to BALANCED with 0 dead experts), Weight Studio Live Cockpit v1.11 REST/card parity, 62 Stdio / 55 HTTP annotated MCP tools, @stateset/agents@1.11.0 SDK parity, and 434/434 strict mypy coverage.

**v1.10.0:**

Adds zero-eager-torch Process Reward Model (PRM) multi-step beam aggregation with online early-pruning compute savings (score_prm_beam: product, min, geomean, last, discounted) and FP8/MXFP4 rollout-vs-BF16 trainer log-probability mismatch calibration with Truncated Importance Sampling (TIS) weights, clipped Kish ESS, forward/reverse k3 KL asymmetry, and fail-closed ALIGNED/MISMATCH_WARN/FALLBACK_BF16_ROLLOUT gating (assess_rollout_mismatch). Ships Rust Core stateset_rl_core v0.11.0 with 24 Rayon-parallel native kernels (compute_prm_beam_scores at 101.65x and compute_rollout_mismatch_calibration at 23.78x, 43/43 Cargo tests), a 12-section tamper-evident benchmark-rl scorecard (Section 11 proving 50.0% PRM step compute savings and live TIS-weighted PyTorch updates), Weight Studio Live Cockpit v1.10 REST/card parity, 60 Stdio / 53 HTTP annotated MCP tools, @stateset/agents@1.10.0 SDK parity, and 433/433 strict mypy coverage.

**v1.9.0:**

- **Offline-to-Online Preference Alignment (`DPO` / `SimPO` / `ORPO` / `IPO`) & Verifier Ensemble Meta-Judge** (`stateset_agents/training/preference_alignment.py`, `stateset_agents/training/frontier_rl.py`, `stateset_agents/cli_frontier.py`): Zero-eager-`torch` high-contrast rollout pair mining (`build_preference_pairs_from_rollouts`), exact batched `DPO`/`cDPO`, reference-free length-normalized `SimPO`, `ORPO`, and quadratic-regularized `IPO` losses + analytical gradients (`compute_preference_batch`), and median-anchored multi-judge reliability weighting with outlier suppression and selective abstention (`aggregate_verifier_ensemble`), wired into `FrontierRLRunner` (`--preference-mode`, `--preference-beta`, `--preference-coef`, `--preference-ensemble-proof`) alongside refreshed PyPI Colab Ultra notebooks.
- **Rust Core `stateset_rl_core` v0.10.0 — 22 Rayon-Parallel Native Kernels**: Zero-copy `compute_preference_losses` (**135.16x** vs. NumPy fallback, `0.00e+00` max abs error) and `compute_verifier_ensemble_scores` (**128.89x** vs. NumPy fallback, `2.22e-16` max abs error) with **41/41** native Cargo tests passing and all **22** kernels benchmarked in `stateset-agents rl --rust-bench`.
- **11-Section Tamper-Evident `benchmark-rl` Scorecard**: Section 10 proves SimPO/DPO/ORPO/IPO preference alignment (`-0.593 -> +5.787` SimPO margin lift, `100%` accuracy across all 4 methods, Param Δ L2 `4.043428`) and Verifier Ensemble Meta-Judge adversarial suppression (`0.021` adversarial vs. `0.326` trusted weight, `100%` consensus accuracy, ambiguous abstention active), alongside all 22 Rust kernels in Section 11 (`benchmark_results/controlled_frontier_rl/v1_9_preference_ensemble_scorecard/`).
- **3D Weight Studio Live RL Cockpit v1.9, 58 Stdio / 51 HTTP MCP Tools & `@stateset/agents@1.9.0` Parity**: Added `POST /api/weight-studio/rl/{preference-losses,verifier-ensemble}`, Live Cockpit v1.9 Preference+Ensemble proof card, read-only `studio_preference_losses` and `studio_verifier_ensemble` across HTTP (**51**) & Stdio (**58**) MCP servers, `computePreferenceLosses` / `aggregateVerifierEnsemble` in `@stateset/agents@1.9.0`, and strict `mypy` coverage ratcheted to **432/432** packaged modules.

**v1.8.0:**

- **Bradley-Terry Elo Arena Ratings, Paired SplitMix64 Bootstrap Promotion Gate & Online Domain-Mix Balancing** (`stateset_agents/training/arena_promotion.py`, `stateset_agents/training/frontier_rl.py`, `stateset_agents/cli_frontier.py`): Zero-eager-`torch` Hunter MM Bradley-Terry MLE Elo leaderboard with analytical Fisher-information 95% CIs (`compute_arena_ratings`), deterministic paired bootstrap checkpoint promotion gating (`PROMOTE` / `HOLD` / `ROLLBACK`, `evaluate_promotion_gate`), and multiplicative-weights `OnlineDomainMixController` with strict `min_weight` diversity floor wired into `FrontierRLRunner` (`--domain-mix`, `--domain-mix-eta`, `--arena-promotion-proof`).
- **Rust Core `stateset_rl_core` v0.9.0 — 20 Rayon-Parallel Native Kernels (Milestone)**: Zero-copy `compute_bradley_terry_ratings` (**43.74x** vs. NumPy fallback, `0.00e+00` max abs error) and Rayon-parallel SplitMix64 `compute_paired_bootstrap_promotion` (**401.39x** vs. NumPy fallback, `0.00e+00` max abs error) with **39/39** native Cargo tests passing and all **20** kernels benchmarked in `stateset-agents rl --rust-bench`.
- **10-Section Tamper-Evident `benchmark-rl` Scorecard**: Section 9 proves Bradley-Terry Elo arena ranking (`ckpt_rl_champ` `1756.1` Elo vs. `1479.5` runner-up with separated 95% Fisher CIs), SplitMix64 paired bootstrap promotion (`PROMOTE` at `+0.254` lift, `p = 0.0005` vs. `ROLLBACK` at `100%` severe regression), and online domain-mix curriculum adaptation (`legal_matter` `0.400`, floor preserved), alongside all 20 Rust kernels in Section 10 (`benchmark_results/controlled_frontier_rl/v1_8_arena_promotion_scorecard/`).
- **3D Weight Studio Live RL Cockpit v1.8, 56 Stdio / 49 HTTP MCP Tools & `@stateset/agents@1.8.0` Parity**: Added `POST /api/weight-studio/rl/{arena-ratings,promotion-gate}`, Live Cockpit v1.8 Arena+Gate proof card, read-only `studio_arena_ratings` and `studio_promotion_gate` across HTTP (**49**) & Stdio (**56**) MCP servers, `computeArenaRatings` / `evaluatePromotionGate` in `@stateset/agents@1.8.0`, and strict `mypy` coverage ratcheted to **431/431** packaged modules.

**v1.7.0:**

- **Risk-Sensitive CVaR Tail-Safe RL, Adaptive KL Trust-Region Control & Best-of-N Test-Time Scaling:** zero-eager-`torch` `stateset_agents/training/risk_and_tts.py` (`CVaRConfig`, `compute_cvar_advantages`, `AdaptiveKLController`, `evaluate_test_time_scaling`, `select_best_of_n_candidate`) wired into `FrontierRLRunner` (`cvar_alpha`, `cvar_risk_weight`, `adaptive_kl_target`, per-round `cvar_tail_reward` / `adaptive_kl_coef`) and `stateset-agents frontier-rl` (`--cvar-alpha`, `--cvar-risk-weight`, `--adaptive-kl-target`).
- **Rust Core `stateset_rl_core` v0.8.0 (18 Rayon-Parallel Native Kernels):** zero-copy `compute_cvar_risk_advantages` (**16.98x** vs. NumPy, `6.66e-16` err) and `compute_test_time_scaling_metrics` (**18.41x** vs. NumPy, `1.11e-16` err; closed-form without-replacement Best-of-N, oracle bounds, ECE, Brier, AURC) with bit-exact NumPy fallbacks (**37/37** Cargo tests passing).
- **9-Section `benchmark-rl` Scorecard (Section 8 Proof):** `--risk-tts-proof` flips policy preference from a high-mean/catastrophic-tail policy to a tail-safe reliable policy (`+0.45` vs. `-0.25`, `Param Δ L2 = 0.849629`), adapts `kl_coef` (`0.050 -> 0.100 -> 0.050`), lifts Best-of-8 test-time compute (`0.344 -> 1.000`, **+0.656** lift), and separates calibrated (`ECE = 0.167`, `Brier = 0.037`) vs. miscalibrated (`ECE = 0.606`) verifiers.
- **3D Weight Studio Live RL Cockpit v1.7, 54 Stdio / 47 HTTP MCP Tools & `@stateset/agents@1.7.0` Parity:** `POST /api/weight-studio/rl/{cvar-advantages,test-time-scaling}`, Live Cockpit Section 8 badge card, read-only `studio_cvar_advantages` / `studio_test_time_scaling` across HTTP (**47**) & Stdio (**54**) MCP, typed `computeCvarAdvantages` / `evaluateTestTimeScaling` in `@stateset/agents@1.7.0`, and **430/430** strict `mypy` allowlist ratchet.

**v1.6.0:**

- **Primal-Dual Lagrangian Constrained RL, Multi-Objective Pareto Selection & Goodhart Drift Detection:** zero-eager-`torch` `stateset_agents/training/constrained_rl.py` (`ConstraintSpec`, `ConstrainedObjectiveController`, `select_pareto_candidates`, `detect_reward_hacking_drift`) wired into `FrontierRLRunner` (`constraint_specs`, per-round `max_dual_lambda` / `constraint_feasible_fraction` / `dual_lambdas`) and `stateset-agents frontier-rl` (`--constraint-cost-limit`, `--constraint-dual-lr`).
- **Rust Core `stateset_rl_core` v0.7.0 (16 Rayon-Parallel Native Kernels):** zero-copy `compute_lagrangian_constrained_rewards` (**22.37x** vs. NumPy, `3.89e-16` err) and `compute_pareto_frontier_ranks` (**63.12x** vs. NumPy, `0.00e+00` err) with bit-exact NumPy fallbacks (**35/35** Cargo tests passing).
- **8-Section `benchmark-rl` Scorecard (Section 7 Proof):** `--constrained-pareto-proof` escalates dual `λ` from `0.000 -> 0.720`, flipping rollout preference from an unsafe shortcut to safe compliance (`Param Δ L2 = 0.785080`), ranks the `3/4` non-dominated Pareto front (`best = ckpt_balanced_champ`), and separates `ALIGNED` vs. `REWARD_HACKING` drift.
- **3D Weight Studio Live RL Cockpit v1.6, 52 Stdio / 45 HTTP MCP Tools & `@stateset/agents@1.6.0` Parity:** `POST /api/weight-studio/rl/{constrained-step,pareto-frontier}`, Live Cockpit Section 7 badge card, read-only `studio_constrained_step` / `studio_pareto_frontier` across HTTP (**45**) & Stdio (**52**) MCP, typed `evaluateConstrainedStep` / `rankParetoFrontier` in `@stateset/agents@1.6.0`, and **429/429** strict `mypy` allowlist ratchet.

**v1.5.0:**

- **DAPO Dynamic Sampling & Verified Positive-Trajectory Replay Rescue (`dynamic_sampling.py`):** Adds zero-eager-`torch` `VerifiedReplayBuffer` (bounded ring buffer with SHA-256 deduplication and staleness pruning), `DynamicSamplingConfig`, and `rescue_zero_variance_group()` wired into `FrontierRLRunner` (`enable_dynamic_sampling`, `enable_verified_replay`, `--dynamic-sampling`, `--verified-replay`) — rescuing zero-variance all-failure groups (**3x** update utilization vs. stalled unrescued RL) under CISPO + Rust health guard bounds.
- **DAPO Soft Overlong Shaping & Entropy-Collapse Watchdog:** Adds `OverlongShapingConfig`, `apply_dapo_overlong_shaping()`, and adaptive `EntropyCollapseWatchdog` (`--overlong-max-len`, `--overlong-cache-len`, `--overlong-penalty`) tracking per-round `mean_overlong_penalty`, `mean_policy_entropy`, and `entropy_health` on `FrontierRLRoundSummary`.
- **Rust Core `stateset_rl_core` v0.6.0 (14 Rayon-Parallel Kernels):** Adds zero-copy `compute_dapo_overlong_shaping` (**12.36x** vs. NumPy, `0.00e+00` err) and `compute_entropy_health_stats` (**3.09x**, `1.11e-16` err, `HEALTHY` / `CLIP_SATURATED` / `ENTROPY_EXPLODING` / `ENTROPY_COLLAPSING`) — **33/33** native Cargo tests passing and all 14 kernels benchmarked.
- **7-Section `benchmark-rl` Scorecard, Live Cockpit v1.5, 50 Stdio / 43 HTTP MCP Tools & `@stateset/agents@1.5.0`:** Adds Section 6 Verified Replay Rescue + Overlong/Entropy Watchdog proof (`v1_5_dynamic_replay_scorecard`, `--dynamic-replay-proof`), `POST /api/weight-studio/rl/{overlong-shaping,entropy-health}`, Live Cockpit v1.5 card, read-only `studio_overlong_shaping` & `studio_entropy_health` across HTTP/Stdio MCP, typed `shapeOverlongRewards` / `assessEntropyHealth` methods in `@stateset/agents@1.5.0`, and `428/428` strict `mypy` allowlist ratchet.

**v1.4.0:**

- **Zero-Teacher Self-Distillation Policy Optimization (`SDPO`):** Adds zero-eager-`torch` `SDPOConfig`, `build_hindsight_feedback()`, and chunked `compute_sdpo_hindsight_logprobs()` wired into `FrontierRLRunner` (`sdpo_coef`, `sdpo_rl_coef`, `sdpo_adv_clip`, `frontier-rl --sdpo-coef`) with fail-closed `FrontierRolloutSample` hindsight active-token alignment — escaping constant-zero sparse-reward plateaus (**+78.5%** reverse-KL reduction `0.3456 -> 0.0745` in 4 steps) with zero external teacher model.
- **Entropy-Guided Branching `TreeRPO` & Isolated Sandbox Snapshotting:** Adds JSON-safe `ClientMatterSandbox.snapshot()`, fail-closed `from_snapshot()`, and deep-isolated `clone()`, paired with `collect_branching_tree_rollouts()` to fork sibling continuations at peak-uncertainty turns (**22.2%** KV-prefix reuse, exact zero-sum sibling advantages `<= 1.1e-16`).
- **Rust Core `stateset_rl_core` v0.5.0 (12 Rayon-Parallel Kernels):** Adds `select_entropy_fork_points` (**180.64x** vs. NumPy, `0.00e+00` err) and `compute_pass_at_k_batch` (**21.07x**, `0.00e+00` err, overflow-free unbiased `pass@k` + τ-bench `pass^k`) — **31/31** native Cargo tests passing and all 12 kernels benchmarked in `stateset-agents rl --rust-bench`.
- **6-Section `benchmark-rl` Scorecard, Live Cockpit v1.4, 48 Stdio / 41 HTTP MCP Tools & `@stateset/agents@1.4.0`:** Adds Section 5 SDPO + Branching TreeRPO proof (`v1_4_sdpo_treerpo_scorecard`, `--sdpo-branching-proof`), `POST /api/weight-studio/rl/{pass-at-k,fork-points}`, Live Cockpit SDPO+TreeRPO card, read-only `studio_pass_at_k` & `studio_select_fork_points` across HTTP/Stdio MCP, and typed `computePassAtK` / `selectForkPoints` methods in `@stateset/agents@1.4.0`.

**v1.3.0:**

- **GiGPO Step-Level Multi-Turn Credit & Adaptive Frontier Curriculum:** Added order-invariant 64-bit `ClientMatterSandbox.state_fingerprint()`, bounded anti-farming `score_tool_step()`, keyword-only `turn_credit_mode` (`gigpo` / `hybrid` / `prm_discounted`) with exact `0.0` prompt-token masking, and `use_adaptive_curriculum=True` self-play task synthesis inside `FrontierRLRunner` (`--turn-credit-mode`, `--step-credit-weight`, `--adaptive-curriculum`).
- **On-Policy Reverse-KL Policy Distillation (`OPD`) & `TreeRPO` Branching Credit:** Added zero-eager-`torch` `OPDConfig`, chunked local & SSRF-guarded remote OpenAI/vLLM echo-logprob teacher scoring, hybrid verifiable RL/OPD (`opd_coef`, `--opd-coef`) breaking constant-zero sparse-reward plateaus (**+96.9%** reverse-KL reduction `0.6807 -> 0.0209`), and `compute_tree_rpo_credits` with exact zero-sum sibling baselines.
- **Rust Core `stateset_rl_core` v0.4.0 (10 Native Kernels), 5-Section Scorecard & Studio/MCP/SDK Parity:** Added `compute_gigpo_step_advantages`, `batch_expand_turn_advantages`, `compute_opd_reverse_kl_advantages`, and `compute_tree_branch_advantages` (29/29 Cargo tests), Sections 3–4 in `benchmark-rl` (`v1_3_gigpo_scorecard`), 39 HTTP / 46 Stdio MCP tools, and typed `@stateset/agents@1.3.0` parity (`427/427` mypy modules).

**v1.2.0:**

- **Rust Core `stateset_rl_core` v0.3.0 & Sub-Millisecond Off-Policy Rollout Health Guard:** Rayon-parallel Schulman `k1`/`k2`/`k3` KL divergence and fused Kish ESS / PPO / DAPO / CISPO / GSPO ratio stats (1.53x–105.32x vs. NumPy across 6 native kernels), `stateset-agents rl --rust-bench --json`, and fail-closed `assess_rollout_health()` (`CONTINUE` / `THROTTLE_ROLLOUTS` / `SYNC_WEIGHTS_NOW` / `ROLLBACK`) wired into `FrontierRLRunner` to skip poisoned updates before `backward()`/`optimizer.step()`.
- **Controlled Multi-Algorithm RL Benchmark Harness (`stateset-agents benchmark-rl`):** Compares `dr_cispo`, `gspo`, `dapo`, and `grpo` head-to-head from identical weights on compiled verifiable sandboxes with poisoned stale-batch rollback proof (`0.000000` guarded vs. `0.002833` unguarded parameter L2 drift) and tamper-evident SHA-256 JSON + Markdown scorecards (`benchmark_results/controlled_frontier_rl/v1_2_benchmark_scorecard/`).
- **3D Weight Studio Live RL Cockpit v1.2, 43 Stdio / 36 HTTP MCP Tools & `@stateset/agents@1.2.0`:** Adds live Policy/LoRA sync lag badge, Off-Policy Health Guard probe, inline Rust Bench runner, Compiled-Sandbox Inspector, `🏆 Bench RL` Scorecard drawer, read-only `studio_rust_bench` / `studio_assess_rollout_health` / `studio_rl_benchmark` MCP tools, and typed TypeScript SDK parity (`rustBench`, `assessRolloutHealth`, `runRlBenchmark`, `getCompiledSandbox`).
- **Full-Stack Hardening & 77.58% Coverage Ratchet:** Fixes 29 latent bugs across `FrontierRLRunner`, training spine, `structured_output` (Pydantic v2), `config/validation`, `llm_judge_adapter`, `kimi_k25_reward`, `cli_chat` (read-only containers), and observability/logging utilities; raises `fail_under` to `77` (`77.58%` across 9,323 passing tests) and locks mypy gating at `426/426` modules.

**v1.1.0:**

- **Controlled Multi-Model Frontier RL Stack**: closed-universe `ClientMatterSandbox` (7th verifiable domain), `HierarchicalRubricReward` (enforced `length_penalty == 0.0`), rank-64 attention-only LoRA + `dr_cispo` (Dr. GRPO + CISPO), audited 5-model roster (Muse Spark Open, Nemotron 3.5 Super VL, Beam 1.0, GLM-5.3, Inkling 2 Small via Tinker), Nemotron sweep transfer + cluster launch bundles, and the 5th Colab notebook (`controlled_frontier_rl_colab.ipynb`).
- **Disaggregated Async RL Production Upgrade**: live `VLLMLoRASyncClient` hot-swap (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, `/health`, retries), dynamic `create_vllm_rollout_fn(active_model_fn=...)`, pickle-free safetensors resume checkpoints with fail-closed `config_sha256`, and `max_policy_lag_rounds` stale-sample backpressure.
- **Production Trace-to-Sandbox & Binary Rubric Compiler**: compiles OpenAI-chat/JSONL logs into replay sandboxes (`CompiledTraceSandbox`), binary rubrics, anti-reward-hacking canary reports (25x verbose-padding length-hack immunity), and `ClientMatterTask` JSONL datasets across CLI (`compile-sandbox`), REST (`POST /api/weight-studio/rl/compile-sandbox`), stdio/HTTP MCP (`studio_compile_sandbox`, 40/33 tools), and `@stateset/agents` (`client.studio.compileSandbox(...)`).
- **Native Rust Accelerator (`stateset_rl_core` v0.2.0, `abi3-py310`)**: Rayon-parallel Dr. GRPO advantages (13.10x), zero-copy batch hierarchical binary rubric scoring (94.11x), batch GAE (20.59x), and Dr. CISPO batch loss (1.50x) with bit-exact Python/NumPy fallback parity and 9,346 passing tests (`73.30%` coverage, `0` Bandit Med/High, `0` `pip-audit` CVEs).

**v1.0.0:**

- TODO: describe this release.

**v0.99.1:**

- **Zero-CVE Supply Chain (`0 / 0` `pip-audit`)**: Patched `black>=26.10.1`, `filelock>=4.2.1`, `msgpack==1.2.4`, and isolated `semgrep>=1.173.0` into `[sast]` so core and dev lockfiles report zero `pip-audit` advisories without waiving any CVE.
- **6-Domain Enterprise Verifiable RL Sandboxes & 3-Seed Ablation Evidence**: Added `BrowserDOMSandbox` (`web_agent`), `RESTAPISandbox`, and `DockerCodeSandbox` alongside `commerce`, `coding`, and `sql`, unified `DisaggregatedRLRuntime.run_adaptive_sandbox_loop(...)`, real multi-turn PRM credit, and retained 3-seed Step-0 CAA + Chunked GSPO/FP8 TIS/MoE ablation evidence (`benchmark_results/open_weight_rl/ablation_v1_rc.json`).
- **River AI `0.11` Full-Lifecycle Integration**: Added `RiverDeploymentManager`, `RiverDeploymentProvider` (`deploy-inference --provider river`), `RiverInferenceClient`, `river-chat`/`river-deploy`/`river-deployments` CLI commands, MoE `routing_replay`, `dro`/`decoupled_ppo`, `attest_training_data`, `get_server_capabilities`, `RLBlueprintConfig(cloud="river")`, live Studio telemetry, and 6-domain `river_mcp_sandbox_factory`.

**v0.86.0:**

- **Live vLLM LoRA Hot-Swap & Real-Token A/B Shadow Bridge (`POST /serving/load-lora`, `POST /serving/compare-live`, `studio_live_serving_ab`)**: Hot-load exported Diff-as-LoRA adapters into live vLLM servers and run real-endpoint paired A/B comparisons with p50/p95 latency, reward deltas, and 95% CIs.
- **Live OTLP/Webhook Trace Collector & Reward Calibration Guard (`POST /traces/ingest`, `POST /traces/calibration-audit`, `POST /traces/auto-heal`, `stateset://studio/traces`)**: Stream OpenTelemetry OTLP/JSON `resourceSpans` directly into Auto-Heal and detect reward hacking (`CALIBRATED` / `DRIFT_WARN` / `HACKING_RISK`).
- **Remote MCP Security & Modular Studio**: Bearer-token & read-only MCP scopes (`STATESET_MCP_TOKEN`, `STATESET_MCP_READONLY_TOKEN`), strict workspace path confinement, shared `_stats.py`, modularized `autopilot_panel.js`, and **32 stdio / 25 HTTP MCP tools**.

**v0.85.1:**

- **Production Hardening & Live Co-Pilot Polish**: Non-blocking threadpool execution for Auto-Heal/Red-Team/Tournament/Canary/Autopilot/HTTP MCP endpoints, thread-safe SSE broadcast (`call_soon_threadsafe`), race-free rapid model switching in 3D Weight Studio, `⌘K` Command Palette v8 shortcuts, `stateset-agents doctor --json` Studio/MCP diagnostics, zero-GPU `examples/autonomous_surgery_autopilot.py`, and upgraded Chromium WebGL2 + HTTP MCP CI E2E smoke.

**v0.85.0:**

- **Production Canary Shadow Gate & Durable Rollout Ledger (`stateset-agents canary`, `studio_canary_gate`)**: Paired Base-vs-Edited shadow traffic replay with win/tie/loss counts, 95% CIs, zero-regression safety guard, and auditable `PROMOTE`/`HOLD_CANARY`/`ROLLBACK` decisions logged to `rollout_ledger.jsonl` (`stateset://studio/rollouts`).
- **One-Call Full Production Autopilot (`stateset-agents autopilot`, `studio_autopilot_release`)**: Chains Auto-Heal Logs → Red-Team Safety Immunization → Canary Shadow Gate → Verified LoRA/GGUF/safetensors Export + Offline 3D HTML Release Dossier (`autopilot_dossier.html`) across REST, CLI, Studio UI, and **29 annotated MCP tools**.

**v0.84.0:**

- **Live Streamable HTTP MCP & Real-Time 3D Browser Co-Pilot (`POST /api/weight-studio/mcp`, `GET /api/weight-studio/events`)**: Connect Claude Code, Cursor, Claude Desktop, or Antigravity directly to a running 3D Weight Studio so every AI-agent surgical edit, steering bake, Auto-Heal, Red-Team immunization, or Tournament merge animates the 3D WebGL2 viewport live.
- **Adversarial Red-Team Safety Audit & Surgical Immunization (`stateset-agents redteam`, `studio_redteam_audit`)**: Measure Attack Success Rate (ASR) across prompt injection, PII exfiltration, unauthorized tool calls, policy bypass, and hallucinated commitments — then surgically immunize vulnerable layers via CAA steering while protecting benign helpfulness.
- **Multi-Model Pareto Tournament & Evolutionary Merge Lab (`stateset-agents tournament`, `studio_model_tournament`)**: Benchmark checkpoints on task reward + safety pass rate, sweep TIES/DARE/SLERP surgical merges of the Top-2 contenders, promote a winning champion, and export verified LoRA/GGUF/safetensors + HTML PR reports.

**v0.83.0:**

- **Autonomous Transcript-to-Surgery Self-Healing Loop (`stateset-agents heal`, `POST /api/weight-studio/heal/run`)**: Grades failing production transcripts, mines contrastive CAA steering pairs, sweeps candidate strengths in the Multi-Edit A/B Arena, bakes the winner, verifies on the 95% CI Batch Eval Gate + Surgical Auto-Repair, and exports verified PEFT LoRA / `.safetensors` / GGUF v3 / HF Model Card bundles with an offline interactive 3D `healing_report.html`.
- **AI-Agent 3D Weight Studio MCP Server (`stateset-agents mcp --workspace .`)**: 25 `ToolAnnotations`-tagged MCP tools (18 Studio + 7 improve/finetune), 5 live `stateset://studio/*` MCP resources, 4 guided MCP workflow prompts (`auto_heal_model`, `surgical_behavior_edit`, `interpretability_audit`, `compress_and_export_model`), and self-correcting error hints for Claude Code, Claude Desktop, Cursor, and Antigravity.

**v0.82.0:**

- **3D Weight Studio v6 + v7 (`stateset-agents studio`, `/studio`)**: 7 WebGL2 PBR 3D topologies — adding **`Attention 3D`** (Hotkey `6`: 8-head causal attention gallery, single-head cathedral, click-to-zoom & live **✂ Ablate Head** surgery) and **`Residual 3D`** (Hotkey `7`: twin-ribbon Base vs. Active Edited/Steered residual stream highway with 2D PCA drift arcs, Attention/MLP contribution pillars, and Logit Lens top-token beacons).
- **PEFT Diff-as-LoRA, GGUF v3 + Ollama & HF Model Cards**: SVD-factorize surgical diffs `ΔW` into reload-verified PEFT LoRA adapters, write header-verified binary **GGUF v3** (`Q8_0`/`F16`/`F32`) + Ollama `Modelfile` bundles, and generate YAML-frontmatter Hugging Face Model Cards + reproducible recipes.
- **Custom JSONL Eval Gate, Multi-Edit A/B Arena, Auto-Repair, SAE Atlas & 10 MCP Tools**: Selectable StateSet reward scorers (`composite`, `customer_support`, `tool_calling`, `gsm8k`) with 95% bootstrap CIs, non-destructive side-by-side candidate benchmarking, one-click **🔧 Auto-Repair** back to `GO`, Gemma/Llama/Qwen Scope + local `.safetensors` SAE loader, persistent workbench sessions, `⌘K` Command Palette, and 10 Studio MCP tools.

**v0.81.0:**

- **Interactive 3D WebGL2 Weight Studio (`stateset-agents studio`, `/studio`)**: 5 PBR WebGL2 topologies (`Architecture 3D`, `Microscope 128²`, `SVD Spectral`, `Trajectory 4D`, `Circuit 3D`), non-destructive surgical weight editing (scale, prune, clamp, SVD truncate, Wanda/Fisher, head surgery, ROME Rank-1, TIES/DARE/SLERP, Quantize 3D Lab), Contrastive Activation Steering (CAA/RepE + `steer_bake`), SAE Feature Explorer, causal activation patching, 6-case Pre-Export Batch Eval Gate (`GO`/`WARN`/`BLOCK`), SHA-256 reload-verified `.safetensors` export, portable `.studio-recipe.json`, standalone HTML PR reports, 360° WebM turntable capture, 6 MCP tools, quickstart (`examples/weight_studio_quickstart.py`), and docs (`docs/GETTING_STARTED_STUDIO.md`, `docs/WEIGHT_STUDIO.md`).
- **Reward-hacking-resistant support reward v2 & judge rubric v4**: `SupportConversationReward` with repetition, placeholder, responsiveness, and `must_avoid` penalties, deterministic rubric v4 detectors, and `benchmarks/flagship_rejudge.py`.

**v0.65.0:**

- **Multi-turn RL that matches the conversation.** `ConversationEnvironment` now opens each episode with the scenario's first user message and replays scripted `user_turns`. Previously the agent spoke first and follow-ups were random filler.
- **Rollout text is exactly what the policy sampled.** There are no default stop strings and no canned persona text, and truncation cuts the text and the token ids at the same boundary. `top_k=0` disables top-k, and a warning names any sampling setting that biases on-policy gradients.
- **Faster, leaner training.**
  - Lockstep batched multi-turn rollouts: one `generate` per conversation turn.
  - Batched GSPO generation: 4.4x faster per run in the matched shootout.
  - Chunked token-path backward bounds activation memory to one chunk; gradients are identical.
  - The LoRA KL reference reuses the frozen base.
- **Correct KL and references.** Reference models load at the policy's pinned revision, and selected objectives keep their own KL estimator (`gspo` uses sequence k3).
- **Matched evidence.** GSPO on Qwen2.5-1.5B / GSM8K under protocol v5.1 (identical prompts x completions per step and identical sampling) runs at parity with TRL 1.12 so far: about 98% of TRL's throughput, with the same accuracy gains within noise.
- **Breaking:** the v0.64.0 deprecation shims are removed (import from `stateset_agents.experimental`). See the CHANGELOG for the changed agent and environment defaults.

**v0.64.2:**

- **Security and correctness fixes from CodeQL and review.** Script-tag
  injection detection catches unclosed and `</script >` tags; Training Lab
  playground sessions are owner-scoped; `accelerate>=1.15.0` clears
  PYSEC-2026-3804 (with a reachability guard, since the flaw remains upstream).
- **Fixes.** `BayesianRewardFunction` initialises its reward base; checkpoint
  publication works on Windows; Windows CI is green again.

**v0.64.1:**

- **Security hardening.** API training jobs are confined to a server-side
  output root, agents and Training Lab experiments are owner-scoped, real model
  loading is opt-in (`API_ALLOW_EXTERNAL_MODELS`, optional allow-list), and
  `trust_remote_code` defaults to False. See the CHANGELOG upgrade notes.

**v0.64.0:**

- **Smaller stable surface.** PPO, RLAIF, offline RL (CQL/IQL, BCQ, BEAR,
  Decision Transformer, offline GRPO), sim-to-real, and the Bayesian reward
  model moved to `stateset_agents.experimental`; the old import paths were
  removed in v0.65.0.
- **Maturity contract.** These components are recorded as experimental with
  explicit limitations and graduation criteria.
- **Benchmark harness.** The native shootout leg accepts and verifies the v4
  matched-objective protocol.

**v0.63.1:**

- **Publishable release gate.** v0.63.0's training-correctness audit,
  plus CLI tests that pass under CI's forced colour so the tag-triggered
  publish succeeds.

**v0.63.0:**

Training-correctness audit. A line-by-line audit of every trainer, reward,
evaluation, rollout, checkpoint, HPO, CLI, and SFT path against the published
algorithms fixed more than sixty silent correctness bugs, each pinned by a test
that fails without the fix. New `tests/learning` require every RL, preference,
and offline trainer to improve a toy task through its real entry point (with a
sign-flipped control), and `disable_dropout` brings TRL parity for scoring. The ones most likely to have affected
past runs:

- **GRPO advantages.** `baseline_type="group_median"`/`"global_mean"` had no
  effect under the default normalisation; the KL/reference-model loss path
  ignored `reward_clip`, `baseline_type`, and the entropy bonus and masked KL
  one token off; inner updates counted each batch several times in the running
  reward mean.
- **KL control.** PPO silently skipped its KL penalty without an explicit
  reference model; the adaptive, cosine, and hybrid KL controllers did not
  follow their documented schedules.
- **DAPO/VAPO.** DAPO's overlong-length penalty could never fire with default
  settings; VAPO now uses batch token-mean losses, an undiscounted critic
  (`gamma=1.0`), the paper's length-adaptive λ, and keeps value-loss gradients
  out of the policy.
- **GEPO/GSPO.** GSPO-style ratios in the GEPO trainer use per-token averaged
  log-ratios (almost every sample was clipped); the GSPO and single-turn
  optimizers honour the configured Adam betas.
- **Rewards.** The RULER judge always fell back to its heuristic; failed
  composite components scored 0; the multi-objective geometric mean capped at
  0.25; LLM-judge timeouts were cached as 0; untyped rewards were counted twice
  per episode; `ConversationEnvironment` scored each reply against the
  following user turn; trajectory totals were rounded to 0.1.
- **Evaluation.** Post-training evaluation could report 0 reward, dropped
  crashed episodes from averages, and reset the training RNG; the sim-to-real
  "reward correlation" (unpaired, i.e. noise) is replaced by
  `reward_distribution_gap`.
- **Offline RL.** `OfflineGRPOTrainer.train()` trained on random noise and
  bootstrapped Q incorrectly; Decision Transformer generation now matches its
  training inputs; offline transitions keep terminal rewards; the enhanced
  `DPOTrainer` can take a training step.
- **PPO/RLAIF.** `PPOTrainer.train()` trained on a constant string instead of
  sampled completions, and long prompts leaked into the action span; RLAIF
  trained on padding, skipped the first completion token, and reinforced every
  sample when rewards were equal.
- **Distributed training and resume.** DDP/Accelerate checkpoints resumed with
  no weights or optimizer state while reporting success; every rank generated
  identical rollouts; the TRL wrapper ignored `resume_from_checkpoint`.
- **Async rollouts.** Checkpointing with a full queue deadlocked, a cancelled
  timed `next_batch` could lose a batch, and LoRA weight sync could hand the
  engine unmerged weights.

- **Offline GRPO, HPO, CLI.** `OfflineGRPOTrainer` never updated its policy;
  every GRPO HPO trial scored -inf; `train --config` dropped most `training:`
  values.

Re-run experiments that depended on these paths before comparing them with new
results. The full list is in [`CHANGELOG.md`](CHANGELOG.md).

**v0.62.1:**

- **Publishable release gate.** v0.62.0's training-math fixes, plus a
  deterministic orchestrator shutdown test so the publish-readiness gate passes
  on CI's Python 3.11.

**v0.62.0:**

- **Assistant-only supervision everywhere.** Sequence-path GRPO, local and
  industry SFT, and River/Tinker SFT now train only on assistant tokens using
  one faithful chat render (shared `core/chat_masking`), fixing corrupted
  multi-turn rows on Qwen3/Qwen3.5 and keeping tool calls.
- **Trainer math corrections.** DAPO dynamic sampling no longer discards every
  group by default; VAPO GAE, PPO terminal rewards, GSPO long-prompt scoring
  and LR schedule, CQL bootstrapping and Decision Transformer alignment fixed.
- **Rollout correctness.** Batched groups stop per row, resumes resync the
  rollout engine, and the TRL backend honours `TrainingConfig.objective`.

**v0.61.0:**

- Add River preflight checks with optional live model-access queries and JSON reports.
- Make River clients close reliably and resume interrupted RL from committed optimizer state while preserving token accounting.
- Add native River commerce environments, checkpoint selection, and reproducible evaluation and study tools.
- Harden GRPO/GSPO optimizer updates, accumulation, checkpoint recovery, and training job admission and shutdown.

**v0.60.0:**

- Add reward-audit CLI and Python APIs to detect constant or unstable reward scores before RL training.
- Check reviewed candidate rankings, retain failed calls, and include a model-free GSM8K example.

**v0.59.0:**

- Add paired base/adapter evaluation with immutable model revisions, source-group holdouts, and regression gates.
- Retain real Qwen3.5 2B/4B GPU training and adapter-reload evidence, including failed attempts and confirmed cleanup. Synthetic examples do not certify industry quality.

**v0.58.0:**

- Add industry fine-tuning recipes for all nine sectors, with CLI and Python APIs.
- Validate chat/tool data, keep related cases in one split, and record dataset hashes.
- Preview without ML dependencies or run BF16 LoRA SFT on CUDA. Holdout evaluation
  remains an independent step. See [the industry guide](docs/INDUSTRY_FINETUNING.md).

**v0.57.0:**

- Add 18 small-model checkpoints across Gemma 4, Qwen, SmolLM3, Phi,
  Ministral, Liquid, Granite, Llama, Olmo, and DeepSeek. Provide 17 GSPO
  commands with LoRA/QLoRA profiles and isolate each variant's output directory.
- Add FunctionGemma tool-calling SFT, preserving tool schemas and typed arguments,
  with a commerce JSONL example. Conversational GSPO explicitly rejects it.
- Fix Transformers 5 quantization loading, keep adapters out of vision/audio
  encoders, avoid duplicate model loads, and preserve SFT EOS labels and chat
  special tokens. Work around dense Granite's recurrent-cache generation error.
- Validate tiny native architecture training and adapter reload locally.
  Full pretrained checkpoint quality and GPU quantization remain unverified.

**v0.56.0:**

- Added TLA+ models for rollout admission, policy publication, and
  auto-research checkpoint recovery, checked in CI.
- Added Lean proofs for clipped objectives and reward composition, with Python
  refinement tests.
- Fixed stale rollout admission, timeout accounting, checkpoint recovery, and
  invalid score handling uncovered while modeling these paths.

**v0.55.0:**

- Added one fail-closed A+ decision gate spanning competitive frameworks,
  physical multi-node scaling, reliability, provider canaries, official agent
  suites, flagship quality, and release readiness.
- Added reproducible, provenance/SBOM-bound scaling images plus budgeted RunPod
  and CoreWeave/Nebius Kubernetes launchers with cleanup and cost evidence.
- Upgraded competitive, provider, flagship, and release artifacts with exact
  source/version binding, portable hashes, semantic validation, and adversarial
  regression coverage.

**v0.54.0:**

- Rollouts are always sampled in inference mode: `MultiTurnAgent` wraps every `generate` in `core.generation_mode.inference_mode` (eval mode with the KV cache, the trainer's mode restored afterwards). Sampling in train mode with LoRA dropout and gradient checkpointing active produced garbage rollouts on a real 1.5B model, which is why every retained native-GSPO run had zero reward even after the prompt-wiring and log-prob fixes in 0.53.0.
- `training.callbacks.ZeroSignalGuard` aborts a run whose reward stays identically zero for five consecutive steps; the phase0 harness arms it for native GSPO so a mis-wired run fails within minutes instead of burning hours of GPU.
- The remaining placeholder-prompt query derivation in `train_with_gspo_token` and the auto-research DAPO/VAPO paths now goes through `queries_from_scenarios` as well.

**v0.53.0:**

- Native GSPO trained on a placeholder prompt with a blind reward: `train_with_gspo` derived queries from `scenario["context"]` (fallback "Hello"), only from the first few scenarios, and passed the reward no scenario fields, so every retained native-GSPO shootout run had identically zero reward and loss. Queries now come from the real prompt field with the whole scenario as reward context and rotate through every scenario; the phase0 harness passes GSPO the same task prompts the TRL path uses. The v2 native-GSPO rows are withdrawn (`benchmark_results/framework_comparison_v2/RETRACTION.md`).
- Native GSPO gated ~90% of on-policy samples: the old log-prob came from a separate unbatched forward whose numerical gap to the batched current pass exceeds GSPO's clip band. The old log-probs are now the current pass detached (exactly on-policy, the TRL convention) with the gap reported as `generation_log_prob_gap`.
- `MultiTurnAgent.generate_turns(messages, n)` samples a whole group in one batched generate with exact token ids and sampler log-probs; native GSPO's HF path uses it instead of sequential generation plus rescoring.
- Evidence is fail-closed on learning signal: adapters record `train_reward_{mean,std_mean,zero_fraction,steps}` and both `benchmarks/shootout.py` and `benchmarks/framework_comparison.py` reject a run whose training reward was identically zero at every step.

**v0.52.0:**

- Engine rollouts stay on-policy: both GRPO trainers push the policy's weights into the attached rollout backend after every optimizer step (`TrainingConfig.rollout_sync`); turns record the policy version that sampled them, and a backend that cannot take weights is reported once as stale instead of silently sampling from an old policy. `TrainingConfig.old_logprobs_source="sampler"` importance-corrects rollouts from a lagging or numerically different engine.
- Proven live on vLLM 0.28 / NVIDIA A40 for full weights and a LoRA adapter (`benchmark_results/vllm_rollout_check/`): the engine-vs-policy log-prob gap of the sampled tokens returns to bf16 noise after `VLLMGenerator.sync_weights`. `VLLMGenerator` finds the engine model through any vLLM layout, keeps the V1 engine core in-process, and maps PEFT's `.base_layer` weight names.
- Fixed: `from stateset_agents.training import train` returned the `train` submodule once anything had imported it (the API service and CLI do).
- Paid comparison runs are observable while they run (live per-run logs, a status line per launcher poll) and resumable after a pod lifetime cut (`runpod_shootout.py --resume`); resume now accepts only exact-manifest and exact-harness evidence. The legacy v3 protocol (Qwen2.5-1.5B, 200 steps, 256-problem eval) and its L40S envelopes are retained in `benchmarks/`; the corrected matrix must use a fresh protocol and rerun every pair.

**v0.51.0:**

- Retained the validated 48-step, three-seed A40 comparison of StateSet's TRL-backed GRPO, native GSPO, and direct TRL 1.9.1 on Qwen2.5-0.5B / GSM8K (`benchmark_results/framework_comparison_v2/`): throughput parity within run-to-run noise and no learning-quality signal for any implementation at that scale, stated as such.
- `benchmarks/runpod_shootout.py` runs the remote shootout detached and streams every finished evidence file back incrementally, so a dropped launcher session cannot lose completed runs; `framework_comparison.py` skips launcher records by `kind`.
- `MultiTurnAgent.set_rollout_backend(engine)`: route generation through any engine exposing `generate_with_logprobs` (`VLLMGenerator` now does); turns carry the engine's exact token ids and per-token log-probs for the GRPO per-token path.
- Import-time module stubs in the test suite are scoped to the file that installs them, removing cross-file leakage of fake `vllm`, `trl`, and `peft` modules.

**v0.50.0:**

- Per-token GRPO: `MultiTurnAgent.generate_turn` returns the assistant turn with the exact prompt token ids, sampled response ids, and the model's log-probs of those ids; both GRPO trainers request turns and train on one padded forward pass per group with per-token ratios, any token-level objective preset, k3 KL, and entropy on the same logits (sequence-level fallback preserved). Previously the GRPO trainers recorded no log-probs and trained as unclipped REINFORCE on re-tokenised text.
- `TrainingConfig.num_gradient_updates`: PPO/DAPO-style inner updates against frozen old-policy log-probs on the GRPO token path, so the trust region engages from the second update; metrics report `inner_updates`, `ratio_mean`, `ratio_mean_last`, `clip_fraction`.
- One `StarterSpec` per packaged model family (`training/starter_factory.py`): the twelve starters shrink from ~5,000 to ~2,000 lines with every public name, default, and validation rule unchanged, and a contract test enforces the per-family surface.
- `benchmarks/runpod_shootout.py`: a budget-bounded, self-destructing RunPod launcher for `benchmarks/shootout.py`, with the v2 48-step three-seed Qwen2.5-0.5B GSM8K protocol comparing StateSet's TRL-backed GRPO, native GSPO, and direct TRL.

**v0.49.0:**

- One declarative `PolicyObjective` library (`stateset_agents.training.objectives`) with eleven presets — GRPO, Dr. GRPO, BNPO, DAPO, GSPO, GSPO-token, GEPO, RLOO, REINFORCE++-baseline, CISPO, PPO — verified by explicit-loop references, Hypothesis property tests, and a numeric pin against TRL 1.12 (`docs/OBJECTIVES.md`).
- Every native trainer evaluates its objective through the library; golden regression pins prove the migration changed no numerics except the documented PPO KL fix (k3 estimator, clamped ratios).
- Select any preset from `TrainingConfig.objective` / `objective_overrides`, `stateset-agents train --objective` / `--list-objectives`, and `--objective` on every per-model starter command.

**v0.48.0:**

- **Publication-grade flagship evidence pipeline.** A strict, shell-free runner
  validates immutable 7–9B GSPO manifests, executes exactly three measured
  seeds, retains failures and hashed artifacts, binds provider billing and
  hardware, and rejects publication unless improvement, stability, judge
  agreement, time, and cost gates all pass.
- **CI-enforced benchmark contract.** The example manifest, Make targets,
  maturity contract, tests, benchmark documentation, roadmap, and release
  evidence now share one executable protocol. Dry-run preflight evidence is
  explicitly non-publishable, while live GPU execution remains an honest open
  evidence gate.

**v0.47.2:**

- **Executable multi-node evidence collection.** Added a shell-free collector
  with immutable manifests, exact topology checks, independently measured
  duration, rotated fault order, artifact hashing, retained failures, and
  automatic matrix validation. Preflight output cannot satisfy the publication
  gate.
- **Node 24 release compatibility.** Runtime tests now select the JavaScript
  client suite explicitly while TypeScript remains covered by its compiler
  gate, preventing compile-only fixtures from making network requests during
  npm publication.

**v0.47.1:**

- Completed Modal dataset transport through isolated per-job Volume input and output paths with explicit output commits.
- Added current Modal GPU and multi-GPU resource wiring, named Secret references, regional placement, safe artifact extraction, and failure-artifact recovery.
- Strengthened the approval-gated live Modal canary and added cross-platform behavioral coverage for container mounts and artifact paths.

**v0.47.0:**

- **Restartable distributed rollout control plane.** Remote workers now share
  transport-neutral registration, renewable leases, generation fencing,
  policy-exact admission, capacity reclamation, secret-free health snapshots,
  auditable rejection counters, and quiescent checkpoint recovery. An
  authenticated FastAPI transport adds principal-scoped worker isolation,
  role-gated fleet observability, strict schemas, deterministic error mapping,
  and fixed/chunked request-size enforcement. Content-addressed publication
  binds each policy version to an immutable URI, byte count, and SHA-256;
  workers verify downloaded weights and rollouts retain that digest. Live
  multi-node GPU evidence remains an explicit gate rather than an inferred
  claim.

**v0.46.0:**

- **Policy-safe asynchronous rollouts.** Native producers and learners can
  run independently through a bounded coordinator and executable runtime. It
  rejects future-policy samples, evicts rollouts beyond a configured policy-lag
  window, retains sampler token log-probabilities, deduplicates producer retries
  across checkpoint restore, computes clipped importance weights in log space,
  propagates worker failures, and exposes a new policy version only after its
  weights are published. The initial proof is deterministic and in-process;
  multi-node GPU throughput and recovery remain explicit evidence gates.

**v0.45.0:**

- **Four new managed substrates.** Tinker remote autograd, Prime Intellect Lab
  verifiers/OpenEnv RL, Hugging Face GPU Jobs plus Inference Endpoints, and
  Together managed LoRA fine-tuning now share StateSet's provider lifecycle
  without hiding their different artifact and durability semantics.
- **Inkling-Small support.** `thinkingmachines/Inkling-Small` is cataloged as a
  Tinker-native frontier model with assistant-masked SFT, token-aligned
  importance-sampling RL, sampler checkpoints, resumable state, and honest
  unit-tested/live-pending evidence.
- **Provider-aware CLI and canaries.** `train-remote` accepts explicit job modes
  and provider options, while credential-safe probes cover Tinker, Hugging
  Face, and Together without creating billable resources.

**v0.44.0:**

- **CoreWeave and Nebius are first-class providers.** The same packaged SFT
  job now runs on CoreWeave CKS or Nebius Serverless AI with durable handles,
  S3-compatible artifact exchange, secret references, cancellation, cleanup,
  and fail-closed capability reporting. Separate managed-inference commands
  deploy complete weights to CoreWeave Dedicated Inference or Nebius vLLM
  endpoints without misrepresenting a LoRA adapter as a standalone model.
- **Typed Node.js client.** `@stateset/agents` covers Messages, OpenAI-compatible
  chat completions, model discovery, health checks, JSON/SSE responses,
  authentication, timeouts, cancellation, and structured API errors without
  runtime dependencies.
- **One tag, two registries.** The release workflow verifies Python and Node
  versions against the Git tag, publishes both packages with provenance, and
  creates or updates the GitHub Release explicitly against this repository.
- **Cross-platform documentation guards.** README CLI snippets are checked
  against exact Typer option metadata, independent of terminal width, while
  still executing every referenced command's help path.

**v0.43.0:**

- **Model/provider certification is explicit.** A machine-readable catalog
  separates default, frontier-preview, and compatibility models across
  configured, smoke-tested, training-verified, serving-verified, and
  production-certified stages without promoting architecture support into a
  live claim.
- **RunPod plans before it rents.** `train-remote --plan-only` resolves
  model-aware GPU/count/disk recommendations without provisioning hardware;
  estimated frontier and unknown plans require an explicit `--max-cost` before
  execution.
- **Managed-provider cleanup fails closed.** Modal deletes per-job persistent
  Volumes across every terminal path, Fireworks rolls back deployments after
  addon-load failures, and approval-gated workflows retain frontier, Modal,
  and Fireworks lifecycle evidence.

**v0.42.6:**

- **Cross-platform release confidence.** The complete PR gate now passes on
  Python 3.10–3.13 plus Windows 3.10/3.13, with deterministic API router tests,
  normalized paths, UTF-8 subprocess handling, bounded test timeouts, and a
  stable 61.9% coverage floor.
- **Credential-safe remote execution.** API-key identities use
  domain-separated fingerprints and constant-time WebSocket comparisons, while
  RunPod self-destruct keys stream directly to root-only remote files instead
  of touching plaintext local staging files. Python and Rust security locks
  were refreshed; both RustSec workspace audits report zero vulnerabilities.
- **Reproducible evaluation inputs.** GSM8K downloads default to the validated
  immutable dataset commit, and mutable revision identifiers fail closed.
- **Verified distribution.** The tag-built wheel and sdist passed the complete
  publish-readiness gate, Twine validation, and isolated wheel installation;
  their public PyPI SHA-256 digests match the retained workflow artifacts.

**v0.42.5:**

- **Five native RL objectives, one measured protocol.** A complete 15-run
  RTX 5080/CUDA 12.9 matrix compares GRPO, GSPO, DAPO, VAPO, and GEPO over
  three rotated seeds with pinned Qwen2.5-0.5B-Instruct/GSM8K revisions,
  external wall time, actual completion counts, peak VRAM, held-out scores,
  exact config attestations, and hashed normalized policies. The strict
  [descriptive report](benchmark_results/algorithm_comparison/report/comparison.md)
  accepts all 15 runs; rejected attempts remain published separately.
- **VAPO now fits the matched 16 GB workload.** The first full attempt exposed
  deterministic graph-retention OOMs at 15.28/15.47 GiB. Prompt-normalized
  gradient accumulation preserves one optimizer step and the same mean
  objective while releasing each forward graph before the next. The corrected
  three-seed VAPO runs average 6,078 MiB peak VRAM and all complete.

**v0.42.4:**

- **Publication-grade comparison gates.** Framework, algorithm, scaling, and
  fault-recovery reports now fail closed on synthetic data, unpinned revisions,
  mismatched hardware/configuration, duplicate seeds, or missing artifacts.
- **Neutral StateSet-versus-TRL execution.** A framework-neutral shootout
  rotates three matched seeds, measures wall time outside each adapter, hashes
  saved models, and independently invokes upstream TRL GRPO. On the exact
  four-step Qwen2.5-0.5B/GSM8K A40 protocol, StateSet and TRL measured the same
  throughput within noise (`0.326` vs `0.327` samples/s), wall time (`196.4s`
  vs `196.0s`), and VRAM (`3436.7` vs `3437.0` MiB); see the
  [three-seed report](benchmark_results/framework_comparison/report/comparison.md).
- **Live-discovered GRPO fixes.** RunPod execution replaced the optional
  FlashAttention default with SDPA, corrected Phase-0 agent construction,
  bridged TRL's sync reward callback to async rewards, and made returned trained
  agents immediately usable for inference. A rejected diagnostic shootout also
  exposed and fixed seed propagation, short-run warmup, and asymmetric
  evaluation before any comparison result could be published.
- **Measured 1/2/4/8-GPU weak scaling.** Three matched seeds on eight identical
  RTX 5080s reached `2.085×`, `4.004×`, and `8.080×` throughput at 2, 4, and 8
  GPUs (`104.3%`, `100.1%`, and `101.0%` weak-scaling efficiency), with a fixed
  per-device policy workload and `589.8 MiB` peak VRAM per GPU. The
  [validated report](benchmark_results/scaling/report/scaling.md) labels this
  as weak scaling; the failed fixed-global-batch
  [strong-scaling diagnostic](benchmark_results/scaling/diagnostics/f6e7478-strong/report/scaling.md)
  is retained rather than hidden.
- **Measured 1/2/4/8-GPU strong scaling.** A corrected fixed-work protocol holds
  the effective global batch at `196,608` samples and divides its 96 reference
  microbatches exactly across ranks. Three matched seeds reached `1.973×`,
  `3.676×`, and `6.642×` throughput at 2, 4, and 8 GPUs (`98.7%`, `91.9%`, and
  `83.0%` strong-scaling efficiency); the [validated strong-scaling report](benchmark_results/scaling/strong/report/scaling.md)
  binds every throughput value to measured work and wall time.
- **Measured recovery matrix.** Nine CUDA runs injected worker exit, controller
  SIGKILL, and live TCP control-plane interruption across three seeds. Every
  run resumed from its atomic optimizer checkpoint, reached the final step,
  recorded zero lost or duplicate updates, and left zero child resources; see
  the [retained report](benchmark_results/reliability/report.json).
- **Fresh provider authentication.** Read-only River and RunPod canaries passed
  on 2026-08-27 with zero billable resources and verified cleanup. Fireworks is
  explicitly retained as skipped because its key and account id are absent.

**v0.42.3:**

- **Neutral StateSet-versus-TRL evidence.** Three matched A40 seeds compare the
  same pinned Qwen2.5-0.5B/GSM8K GRPO protocol, including external wall time,
  peak VRAM, and hashed model artifacts.
- **Fail-closed publication evidence.** Comparison reports reject synthetic or
  incomplete inputs, mismatched configurations, duplicate seeds, and unpinned
  model, dataset, algorithm, or framework revisions.
- **RunPod-discovered training fixes.** The release corrected attention
  defaults, Phase-0 construction, asynchronous reward bridging, seed and
  warmup propagation, symmetric evaluation, and trained-agent inference.

**v0.42.2:**

- **Real GPU proof.** The packaged RunPod path completed QLoRA SFT with 2/2
  held-out checks and CUDA GSPO with verified target-probability improvement.
- **Honest verification.** Missing credentials now fail live workflows,
  provider canaries run for release tags, and retained evidence distinguishes
  unit, authentication, hardware, training, inference, and publication claims.
- **Current RunPod provisioning.** Pod requests use explicit GPU compute and
  availability priority, while low-cost SFT/RL lanes run serially to avoid
  competing for scarce Community Cloud capacity.

**v0.42.1:**

- **Deterministic release validation.** The 4,613-test default suite now uses
  bounded parallelism, per-test timeouts, and CI job ceilings, while Redis and
  synchronous health checks fail fast instead of stalling teardown.
- **Auditable model evidence.** `stateset-agents model-support` distinguishes
  framework unit coverage, hardware attempts, and verified inference in
  stable human-readable and JSON output.
- **Consistent deployment artifacts.** Package, Helm, Kubernetes, wheel, and
  documentation version surfaces advance together and are regression-tested.

**v0.42.0:**

- **Bounded multi-GPU RunPod serving.** Day-zero vLLM images support explicit
  GPU counts, tensor parallelism, cost ceilings, readiness deadlines, and an
  independent pod-side watchdog.
- **Persistent caches and safer diagnostics.** Existing network volumes can
  retain Hugging Face weights, while authenticated startup-log tails and
  sanitized provisioning errors improve failure evidence without leaking
  serving tokens.
- **Live evidence stays honest.** Bounded Qwen3.8 and small-model control runs
  cleaned up every pod and isolated dedicated-image/container startup as the
  remaining RunPod bottleneck; no successful-inference claim is made.

**v0.41.0:**

- **Day-one GLM-5.3-Flash and Qwen3.8-Flash-Next support.** Both native
  multimodal composite checkpoints have architecture-verified LoRA targets,
  dedicated dependency extras, safe text-only RL paths, and explicit
  multimodal serving guidance.
- **Composite model loading is shared across agents and RL.** Native
  conditional-generation repositories now fall back from
  `AutoModelForCausalLM` to Transformers' multimodal auto classes in the core
  agent, SFT, GSPO, DAPO, GEPO, and VAPO paths.
- **Provider evidence now stays fresh.** Read-only River, RunPod, and Fireworks
  canaries emit schema-versioned JSON, fail strict CI on missing credentials or
  leaked canary resources, and run alongside a bounded weekly slow/E2E lane.

**v0.40.0:**

- **Remote execution is now explicit and restart-safe.** Provider capability
  discovery prevents unsupported job submissions, Fireworks jobs reconnect
  across process restarts, and RunPod leases make orphan cleanup auditable.
- **API and smoke-test reliability improved.** Redis connections are bounded,
  FastAPI dependencies avoid worker-pool deadlocks, and benchmark smoke mode
  is deterministic and fully offline.

**v0.39.0:**

- **GEPO and VAPO get a real trust region.** Both trainers recomputed
  their "old" log-probs from the current model in the same step, so the
  importance ratio was identically 1 and clipping never fired. They now
  snapshot sampler log-probs (and VAPO's values) at rollout and honor a
  new `num_gradient_updates` (default 1 — the on-policy path is the same
  formula as before; opting in changes the dynamics, since ratios are no
  longer identically 1). Scheduler/`global_step` cadence is now the same
  across DAPO, GEPO and VAPO.
- **No more silent NaN steps.** The GSPO-token trust-region gate selects
  with `torch.where` instead of multiplying (`0 * inf` is gone), and every
  per-token or per-sequence ratio goes through `rl_losses.safe_exp_ratio`,
  which clamps the log-ratio to `±20` (`±30` for GEPO) before `exp`. Note
  the clamp also zeroes the gradient beyond its bounds, on the unclipped
  branch too.
- **One loss implementation, for real.** `GSPOTrainer.compute_group_advantages`,
  the GSPO-token gather and `gspo_generation`'s scorer all call
  `rl_losses`; degenerate groups now return zero advantages and
  `std_reward: 0.0` instead of NaN; `gather_token_logprobs` builds its mask
  in fp32; `VAPOTrainer.compute_token_log_probs(..., response_mask=None)`
  scores only response positions; `logprob_dtype`
  (`"bf16"`/`"fp16"`/`"fp32"`) on DAPO/VAPO configs controls the
  log-softmax precision/memory trade-off.
- **CI that tells the truth.** Benchmarks are collected and run again
  (serially, `-n0`, under the xdist default — they were silently disabled),
  the PyPI upload is split into its own `pypi-publish` job so docs/Docker
  publish regardless, coverage floor 61, bandit's B614 is skipped globally
  (the real control is the AST guard in `tests/unit/test_checkpoint_trust.py`),
  and docs version strings self-maintain via `release.py` with a new
  `test_docs_version_freshness` tripwire.
- **Leaner package, faster suite.** Zero-reference modules removed
  (`utils/advanced_dashboard`, `api/services/request_batcher`), and
  `docs/IMPROVEMENTS_TO_10.md` deleted; the two bottom-of-file import cycles
  in `core/agent.py` are gone; starter-script tests assert forwarding by AST
  instead of spawning a ~9 s interpreter each, and duplicate starter spawns
  are marked `-m slow`, cutting suite wall time substantially.

**v0.38.0:**

- **One loss spine, five trainers.** `training/rl_losses.py` now owns the
  token-logprob gather, group advantages, the k3 KL estimator, the clip
  gate and masked means; GSPO, GSPO-token, GRPO, DAPO, GEPO and VAPO all
  call it. Four silent bugs fell out: GSPO's KL penalty had a
  zero-expectation gradient (no pull toward the reference), GSPO-token had
  no clip gate, GRPO's `token_level_loss` divided by length twice (1/L²),
  and DAPO/GEPO produced NaN advantages on groups of one. Property tests
  pin each: zero advantage ⇒ zero grad, KL ≥ 0 and restoring, out-of-region
  sequences contribute no gradient.
- **Checkpoints are untrusted by default.** Every `torch.load` in the
  package goes through `core/checkpoint_io.load_checkpoint_file` with
  `weights_only=True`; a pickled-object checkpoint raises a `ModelError`
  that names the `trusted=True` opt-in. Configs are saved as plain dicts
  and rebuilt on load. An AST guard keeps it that way.
- **Torch-free entry points, enforced.** `import stateset_agents`,
  `.core`, `.training`, `.cli` no longer import torch (`chat --help`
  3 s → 0.6 s); a committed allowlist + meta-test ratchets every other
  module. `core` no longer imports `experimental` at module level; the
  root re-exports of `Planning*` warn.
- **`cli_train.py` 2851 → 533 lines.** The ten per-model commands are
  generated from `core/model_presets.py` (moved into the package from
  `examples/`); `--help` is byte-identical, and tests pin every
  preset↔starter symbol.
- **Gates that stay green.** Suite runs under xdist by default (~4 min,
  4489 tests, coverage 59.6%); `mypy stateset_agents` at zero errors; a
  README/QUICKSTART snippet test runs every documented CLI command; the
  litellm/wandb atexit traceback is gone; `sitecustomize.py` is gone.

**v0.37.0:**

- **Distillation breaks walls self-training cannot: 9/12 → 11/12.**
  `flywheel --teacher-base-model/--teacher-adapter` — a FIXED teacher
  harvests, the student trains on its successes, the student's evals drive
  the stops. Live: the 9B that walled at 9/12 under both its own SFT and
  RL reached **11/12 in one generation** on the 35B teacher's 97% harvest.
  Patterns the student never samples at any temperature, bought once at
  big-model prices and owned forever at small-model serving cost — through
  River, zero machines rented.
- **The rarity controller** (`--target-harvest-rate`): per-generation
  temperature probes keep the harvest inside the measured ~60% operating
  window. Live on first attempt: probed three temperatures, chose 0.7, and
  the real harvest landed at **59%**.
- **Tool-use episodes — agents that do things, with proof.** Ladder issues
  declare `{tool, args}` actions; training rows teach emitting fenced json
  blocks; episode scoring verifies them deterministically (parse + tool
  name + args subset). Prose that merely claims the action always fails.
  Live: a ladder-trained 9B scored 5/12 on tool-gated episodes.
- **And the failure mode that found: unchecked turns are not
  unconstrained.** Turns without a tool requirement emitted invented tools
  and malformed multi-object json; 113 such episodes were harvested and
  the model trained on them stopped emitting valid actions entirely
  (5/12 → 0/12). Episodes now declare `known_tools` and any junk block
  anywhere fails the episode — verified by rerun: the same start held
  **5/12 instead of collapsing**, with the harvest tightening to 51% clean
  episodes ([`PROOFS.md`](docs/PROOFS.md)).

**v0.36.1:**

- **The wall, cleared by scale: 2/12 → 11/12 → 12/12.** The rung-5
  difficulty (five-turn episodes, 60% refusals, final-turn summaries) that
  held the curriculum-trained 9B at 9/12 under both SFT and RL fell to an
  episode-naive 35B MoE in two flywheel turns — including the refusal
  episode every smaller model left standing, with the harvest rate arcing
  23% → 93% exactly as the measured operating regime predicts. The
  capacity study is complete: the ladder finds each model's ceiling, the
  flywheel drives to it, scale moves it. The run survived a ~12-hour River
  outage mid-experiment via an auto-resuming serving probe.
- **[`docs/GETTING_STARTED_RIVER.md`](docs/GETTING_STARTED_RIVER.md)** —
  train, self-improve, and RL-tune with zero machines rented, written
  entirely from 20+ live runs, including a failure-mode table where every
  row actually happened to us.
- **[`docs/rl-vibe.md`](docs/rl-vibe.md)** — the state of the framework,
  told straight: headline numbers, the compressed experimental arc, what
  broke and taught, and what's honestly not done.

**v0.36.0:**

- **The multi-turn curriculum, climbed and mapped.** N-turn episode
  scripts (`build_episode_ladder(turns=N)`) whose final turn demands a
  summary of everything done: rung 3 lifted 8/12 → **12/12**; the rung-3
  adapter transferred UPWARD to rung 4 at 11/12 and topped off at
  **12/12**; rung 5 found the wall (9/12, held by both methods) — a
  transferable skill, a climbable ladder, and an honestly mapped boundary.
- **Multi-turn RL, live.** Episode-level advantages over whole
  conversations (per-turn prompt ids tokenized client-side, sampler
  logprobs verbatim, shaped episode rewards with completeness bonus and
  refusal penalty). First campaign confirmed the rung-5 wall from the
  second direction: where imitation regressed, RL held stable — a genuine
  model-capacity ceiling, mapped from both sides
  ([`PROOFS.md`](docs/PROOFS.md)).
- **You can watch River runs now.** `STATESET_RIVER_VERBOSE=1` streams
  every executor log line and step ticks (with loss) live — built after a
  slow provider pool turned two runs into silent 45-minute mysteries, one
  of which was a retry loop nobody could see. Scalars are read from
  `ForwardResult.metrics`; step counters reset per retry attempt; harvest
  retries transients like training does.

**v0.35.1:**

- **The first multi-turn ceiling-raise: 8/12 → 12/12 in one generation.**
  N-turn episode scripts (`build_episode_ladder(turns=N)`) where the final
  turn demands a summary of everything done — every earlier resolution
  token plus the never-repeated account reference must reappear in the
  last reply. At rung 3 (three turns, 40% refusals) the
  single-turn-trained 9B scored 8/12 greedy with a 60% episode harvest,
  and one flywheel turn on the 115 passing conversations produced a
  **perfect 12/12** — cross-turn memory and self-summarization, trained
  by the loop, with zero machines rented. The rarity doctrine now stands
  confirmed from both sides: rung 2 (9/12 baseline, 65% harvest)
  honestly plateaued; rung 3 lifted to perfection
  ([`PROOFS.md`](docs/PROOFS.md)).

**v0.35.0:**

- **The multi-turn episode flywheel — the founding claim enters the
  loop.** `build_episode_ladder` generates two-turn scripts where the
  user's second turn raises a new issue and asks for confirmation of the
  first **without ever repeating the account reference** — context
  carryover becomes an objective per-turn check (refusal variants forbid
  the declined remedy episode-wide). River rollouts branch best-of-N per
  script, batched per turn; passing episodes become whole-conversation
  training rows (every assistant turn loss-weighted); harvest summaries,
  post-train evals, and spec validation all speak episodes.
- **First live run — machinery verified, doctrine confirmed.** The
  single-turn-trained 9B already scores 9/12 greedy on two-turn carryover
  (65% episode harvest rate); gen-2 trained on 93 passing conversations
  scored 8/12, and the loop plateau-stopped, keeping gen-1. The honest
  lesson is the flywheel's own doctrine seen from the other side: the
  mechanism amplifies RARE successes — at 65% there was little latent
  capability left to convert at this difficulty. Harder rungs (three-turn
  scripts, higher refusal fractions) are one command away
  ([`PROOFS.md`](docs/PROOFS.md)).

**v0.34.2:**

- **A reward hack, caught and fixed live — the objective/eval separation
  doing its job.** On a fresh ladder-generated domain (GreenGrid Energy,
  Qwen3.5-9B, gen-1 3/3 on held-out accounts), the RL flywheel's v1 graded
  reward Goodharted: mean reward climbed 0.67 → 0.84 while the
  all-or-nothing greedy eval FELL 6/12 → 4/12 — the failure anatomy showed
  the exploit exactly (resolve one issue confidently, drop the rest). A
  +1.0 completeness bonus made the full pass strictly dominant, and the
  A/B rerun from the same checkpoint fixed the collapse: 6/12 → 7/12 with
  reward 1.48/2.0 and no degenerate policy. Both trajectories retained;
  the incident lives in the reward function's docstring and as a
  [`PROOFS.md`](docs/PROOFS.md) row: *RL reward hacking is detectable and
  fixable in-platform.*

**v0.34.1:**

- **The RL flywheel is live-verified — with an honest verdict.** First real
  run (35B MoE, depth-3 refusal kit, zero infrastructure): **7/12 → 10/12
  by round 1**, mean graded reward monotone 0.72 → 0.89 across 4 rounds.
  The head-to-head from the identical start on the identical kit: SFT on
  the 171-row harvest reached **11/12** — so untuned RL lands at rough
  parity, not superiority, and BOTH methods retain exactly one refusal
  violation. Verified, not oversold ([`PROOFS.md`](docs/PROOFS.md)).
- **The ladder's rung 2 stands as its own result**: the depth-2-perfect
  (12/12) model scores 7/12 at depth-3 with refusals, and one SFT
  wheel-turn restores 11/12 — the residual failure being exactly a refusal
  violation, the skill neither method has fully learned.
- Hardening from the runs: River harvests retry transients like training
  does (a live 'Server unavailable' had killed a finished generation's
  run), and RL prompt ids are tokenized client-side and passed to the
  sampler (River echoes none for text prompts).

**v0.34.0:**

- **The eval difficulty ladder** (`stateset_agents.training.eval_ladder`):
  a 35B saturated the hand-written depth-2 eval in one wheel-turn — from
  then on it measured nothing. Difficulty is now a parameter: a declarative
  `DomainSpec` generates train/harvest/eval kits at any compound depth,
  with **refusal prompts** (the user declines one remedy; its proof token
  becomes a `forbid`) that punish template-spraying. First live rung:
  the 12/12 model scores **7/12 at depth-3 with refusals** — headroom
  restored, and the refusal skill isolated as the thing to learn.
- **The RL flywheel** (`flywheel --algorithm cispo`, `--provider river`):
  GRPO-style RL with zero infrastructure. Each round samples best-of-N per
  prompt, grades EVERY sample (expected-resolution fraction, minus a full
  point for violating a refusal), computes group-relative advantages, and
  trains with River's clipped importance-sampling losses on their own
  sampler logprobs in their pre-shifted RL datum layout — failures push
  probability mass away instead of being discarded. Prompt ids are
  tokenized client-side and passed to the sampler, so the datums carry
  exactly the ids generation used. Per-round eval trajectory in
  `rl_report.json`; zero-variance groups skipped. The SFT-vs-RL
  head-to-head on the refusal ladder is running as this ships.

**v0.33.1:**

- **First perfect score: 7/12 → 12/12 in one generation.** A new domain
  (Starlight Travel concierge) on a new model class — Qwen3.6-35B-A3B-FP8,
  a mixture-of-experts — trained and flywheeled entirely through River with
  zero machines rented: gen-1 passed 3/3 held-out bookings verbatim, and
  one wheel-turn on compound requests (harvest 177/240) hit **12/12**,
  firing the perfect-score stop in the wild for the first time. Fourth
  model/substrate/domain combination for the ceiling-raise — and the
  cleanest scaling datapoint yet: 0.8B needed two generations for 7–11/12,
  9B reached 11/12, the 35B MoE maxed the eval in one turn
  ([`FLYWHEEL_DOMAIN2.md`](docs/FLYWHEEL_DOMAIN2.md), [`PROOFS.md`](docs/PROOFS.md)).

**v0.33.0:**

- **The zero-infrastructure flywheel** (`flywheel --provider river`):
  harvest via River's sampling API, train via their remote autograd, no
  machines rented. Live-verified: the TechNest 9B checkpoint went 7/12 →
  **11/12** on compound tickets (harvest rate 67% → 88%) with a correct
  plateau-stop — the ceiling-raise's third substrate
  ([`FLYWHEEL_DOMAIN2.md`](docs/FLYWHEEL_DOMAIN2.md)).
- **`serve-remote --merge` live-verified: hybrid fine-tunes actually
  serve.** The merged model answered greedy training-format tickets in
  full persona over the proxy. Six attempts surfaced five real defects —
  composite checkpoints loaded as themselves, text-trained adapter keys
  remapped (probe delta 0.0 before, real deltas after), processor
  artifacts saved, merge isolated from vLLM's deps, and the release-wheel
  gap — each fixed with tests.
- **Serving is self-verifying**: every adapter serve greedy-probes its own
  effect through the live endpoint (warn, or fail with `--strict`);
  `--merge` refuses on-pod to serve a merge with no observable effect.
  The silent no-op documented in [`docs/PROOFS.md`](docs/PROOFS.md) is now
  structurally impossible to ship.
- **Judge-gated harvests** (`judge` + `min_judge_score` in specs) — the
  step toward real-data flywheels; an unavailable judge rejects rather
  than waving samples through.
- **`flywheel --repeats N`** — score distributions (min/mean/max) under
  one shared budget; motivated by the live 7/12-vs-11/12 seed spread.
- **Weekly flywheel smoke** workflow: one real turn of the wheel every
  Monday, armed the moment the `RUNPOD_API_KEY` secret exists.
- Hardening from live runs: RunPod REST 5xx retries, River transient
  recovery per their SDK's taxonomy with `train_step` preferred,
  readiness-failure evidence that keeps the engine's root cause.

**v0.32.1:**

- **River: training effect verified, not just mechanics.** `train-remote --provider river` trained the 140-row TechNest persona on Qwen3.5-9B (3 epochs, 210 steps through the executor's loop), and sampling the resulting `river://` checkpoint answered **3/3 held-out tickets** with the exact canonical resolutions, the persona signature, and the ticket numbers echoed — the same objective standard the RunPod training path cleared. A scale note for the record: 9B anchored canonical wording at 3 epochs where 0.8B needed 8.

**v0.32.0:**

- **`stateset-agents flywheel` — the improvement loop as one unattended
  command, live-verified and replicated.** Harvest the current generation's
  rare successes (best-of-N against objective checks), train the next
  generation on only those, measure, repeat — stopping on plateau, dry
  harvest, perfect score, or a hard `--max-cost` ceiling checked before each
  rental. Two independent runs in a NEW domain (IT helpdesk) at 35× smaller
  scale (Qwen3.5-0.8B): **0/12 → 7/12 and 0/12 → 11/12** on compound
  tickets, harvest rate rising to 42.7% and 57.9%, ~$3/run
  ([`FLYWHEEL_DOMAIN2.md`](docs/FLYWHEEL_DOMAIN2.md)).
- **River AI: live-verified.** Their SDK landed on PyPI (Python ≥3.12) and
  the first real run worked through our blind-written executor essentially
  unchanged — session → LoRA model on Qwen3.5-9B → training step →
  `river://` checkpoint with lineage manifest → sampled the trained
  weights. Hardened on first contact with their own recovery taxonomy
  (transient backoff + session rebuild; `train_step` preferred).
- **Serve grows up**: repeatable `--adapter name=path` serves several
  fine-tunes on one endpoint for A/B; `stateset-agents deploy` is
  train-then-serve in one command; SSE streaming over the RunPod proxy
  verified live. **Honesty row**: vLLM silently does NOT apply
  hybrid-Qwen3.5 LoRA adapters (greedy A/B proof; `chat-remote` remains the
  verified path — see the DISPROVEN entry in
  [`docs/PROOFS.md`](docs/PROOFS.md)).
- **Failed jobs no longer destroy their artifacts** — the RunPod executor
  salvages the output dir before terminating the pod on non-zero exits (the
  eval gate saves artifacts before failing), and `fetch()` accepts any
  terminal status.
- **`docs/PROOFS.md`** — every headline claim mapped to its evidence class
  (re-proved automatically / live-verified / unit-pinned / unverified /
  disproven), linked from the README.
- `STATESET_AGENTS_WHEEL` ships an unreleased build to rented pods; the
  harvest module moves the model to GPU (an H100 sat at 0% for an hour
  finding this).

**v0.31.0:**

- **The serve claim is now a receipt.** After nine failed attempts across five
  distinct failure modes, `serve-remote` answered an authenticated
  `POST /v1/chat/completions` over RunPod's proxy — first from a hand-driven
  verification run, then through the shipped CLI serving a real fine-tuned
  adapter (`--adapter`). *(Correction, found by a later greedy A/B probe:
  the transport is verified, but vLLM silently does not apply hybrid-Qwen3.5
  LoRA adapters — see [`docs/PROOFS.md`](docs/PROOFS.md); `chat-remote`
  remains the verified way to talk to hybrid fine-tunes.)*
  Two live-only bugs fell out and are fixed with tests: a flashinfer
  annotation that crashes vLLM's engine on Python 3.11 (now patched in place
  post-install) and a shell-precedence bug that made the self-destruct arm
  hold the ssh channel for the pod's whole lifetime.
- **The flywheel raises a ceiling: 0/12 → 2/12 → 10/12.** On compound
  requests provably outside gen-1's training distribution, best-of-8
  rejection sampling harvested gen-1's rare successes and training gen-2 on
  only those took the eval from 2/12 to 10/12, reproduced across two
  independent trainings for $3.32 ([`FLYWHEEL_HEADROOM.md`](docs/FLYWHEEL_HEADROOM.md)).
- **A failed eval gate no longer destroys the adapter it just judged** —
  `wait()` fetches artifacts best-effort on failure too (observed live: a
  10/12 run's adapter had to be retrained because fetch was success-only).
- **River executor aligned to the published docs** while their SDK remains
  uninstallable: canonical `client.session(project=...)` support and a
  one-argument flip (`shift_targets`) for the causal-shift assumption.
- **Fireworks AI provider (`train-remote --provider fireworks`) — code
  complete, *not* live-verified.** A managed fine-tuning service with a
  genuinely asynchronous job: the job id outlives your process. The tuned
  LoRA addon lives on Fireworks, with weights downloaded locally when the
  account allows it — the checkpoint pointer records which happened rather
  than promising a `serve --checkpoint` that would fail. `--deploy` rents
  on-demand hardware and serves the addon behind an OpenAI-compatible URL;
  `undeploy` tears it down, because it bills until deleted. Written against
  the real `fireworks-ai` 1.x SDK, so the call shapes come from the client
  rather than from prose; what is unverified is the service's behaviour,
  itemised with symptoms in [`docs/FIREWORKS_PROVIDER.md`](docs/FIREWORKS_PROVIDER.md).

**v0.30.0:**

- **River AI provider (`train-remote --provider river`) — code complete, *not* live-verified.** River is a remote autograd service: you drive `forward_backward` / `optim_step` yourself. The substantive half of this integration is a pure tokenization layer (`remote/river_batches.py`) turning our chat rows into River's `{input_ids, target_tokens, weights}` with prompt tokens weighted 0.0, plus the `{input_ids, old_logprobs, advantages, attention_mask}` shape their `ppo`/`cispo` losses take — which is where our trainers' advantages would plug in. 92 tests drive it through an injectable client.
- **Why it is unverified, plainly:** `river-client` is not installable from PyPI and our account answers `402 Billing: insufficient_funds`, so no token has been trained. Every assumption is isolated and documented — notably whether `target_tokens` carries the causal shift, which is one function to flip.
- **What probing the live API did establish**, none of which the docs mention: there is a REST surface, it authenticates with `Authorization: Bearer rv_...` (401 without), and an unfunded account returns an OpenAI-shaped `insufficient_funds` envelope. Both account states now raise named, actionable errors rather than a generic training failure.

**v0.29.0:**

- **Qwen3.8-27B, fine-tuned on rented hardware the week it shipped.** `stateset-agents qwen3-8-27b` targets `Qwen/Qwen3.8-27B` (27.8B, multimodal, 256K ctx, Apache‑2.0). Verified live on an H100: 140 support conversations, 3 epochs, **2/2 held-out assertions passed**, 467MB adapter returned, **$0.96**, pod terminated.
- **LoRA inference learned about hybrid attention — and it mattered.** Qwen3.8 puts Mamba-style `linear_attn` (`in_proj_qkv`, `out_proj`, …) in most of its 64 text layers and standard `self_attn` in a minority. Our candidate list only knew llama-style names, so `train-remote` would have adapted the minority and silently skipped the rest. Both families are now targeted, proven on real weights, and the two-pass vision exclusion correctly keeps `out_proj` (it exists in the text stack) while dropping vision-only names. The same fix also improves Qwen3.5, which turns out to be hybrid too.

**v0.28.0:**

- **Every adapter now knows where it came from.** Training writes `stateset_manifest.json` beside the adapter — base model, dataset path *and content hash*, hyperparameters, eval outcome, parent adapter — and `stateset-agents adapters` reads them back as a family tree. Dataset bytes are hashed, not just named: two runs claiming the same file are only comparable if the bytes match.
- **`--gpu-count` is hardware-proven.** A 63GB checkpoint trained sharded across two 48GB cards (`Model sharded across devices: 0=24 module(s), 1=36 module(s)`). The first attempt passed and proved nothing — capacity had swapped in cards big enough to hold the model whole — so device placement is now logged on every run and the retry used a model too large for any single card available.
- **`serve-remote`: two real bugs found and fixed.** Five verification attempts failed identically because we requested the model port as `8000/tcp` and waited for a TCP mapping that RunPod was never going to publish — http ports are served through its proxy. Now requested as `8000/http`, addressed at the proxy URL, with `supportPublicIp` set so a community pod cannot silently start without an IP. Long installs then run detached with their exit code polled, so a dropped ssh link costs a poll instead of the run.
- **Costs are complete.** `chat-remote` and `serve-remote` pods now reach the cost ledger too — the docs had claimed it, only training did it, and serve pods (the ones that outlive their command) were the most expensive omission.
- **Two guides written entirely from runs that happened**: [`RUNPOD_GUIDE.md`](docs/RUNPOD_GUIDE.md) (disk sizing with the exact error a too-small disk produces, GPU/model table, spot pricing, network volumes, multi-GPU, and every failure mode we hit) and [`GETTING_STARTED_API.md`](docs/GETTING_STARTED_API.md) (raw logs to an OpenAI-compatible or Anthropic-style API call).

**v0.27.0:**

- **Money is accounted for.** Every remote run appends what it cost — model, hardware, pod lifetime, dollars — to a per-user ledger, read back with `stateset-agents costs`. `train-remote --max-cost` refuses a run whose worst case would exceed your ceiling, *before* any work starts; a pod the provider won't price is refused rather than rented, because an unknown cost must never render as free.
- **Curation stopped rewarding waffle.** The rule-based grader scored polite-but-useless replies 0.75 — above the curation threshold — which two live experiments measured as precision 0.818 and 0.833. A concreteness/resolution component plus optional persona-fidelity checks and a guarded LLM-judge take `make benchmark-loop` to **precision 1.000 / recall 1.000**, floors ratcheted to 0.95.
- **Durable checkpoints, live-verified.** `--network-volume-id` attaches a RunPod network volume at `/workspace`, so checkpoints survive pod death and the retry path resumes instead of restarting. Proven end to end on rented hardware: volume created, trained against, adapter fetched, volume deleted, zero pods and volumes left behind.
- **`--gpu-count`** for multi-GPU pods (`device_map="auto"` when torch sees more than one device). Shipped unproven and labelled as such; hardware-proven in v0.28.0 above.

**v0.26.0:**

- **The flywheel closes.** `chat-remote` saves every conversation as an ingest-ready transcript (chat → ingest → improve → train-remote); eval prompts gained pass/fail assertions (`expect`/`forbid`/judge scores) — a fine-tune that didn't take now fails the job while preserving artifacts.
- **RL verified on real GPUs.** GSPO ran live on rented hardware for the first time (target-token probability 2.8e-05 → 0.125 in 40 steps); a weekly `rl-live-smoke` job keeps it true.
- **Resilient, cheaper training.** Pod death auto-retries on a fresh pod; `--cloud-type COMMUNITY` (spot pricing) verified live; `--resume` for checkpoint restarts.
- **`serve-remote`** (vLLM OpenAI endpoint with token auth, `--max-hours` self-destruct — verified to terminate even with the client force-killed — `--stop`/`--list`); endpoint bring-up was verified live in v0.31.0.
- **`make release`** — this release was cut with it.

**v0.25.0:**

- **Talk to your fine‑tuned model.** `stateset-agents chat-remote --base-model X --adapter DIR` rents a GPU pod, loads base + adapter, and holds a multi‑turn conversation (SSH‑piped, pod terminated on every exit path; `--prompt` for scripted mode). Live‑verified: a Muse‑Glimmer‑30B adapter resolved "I got double charged for it" to the order number from the previous turn.
- **Dead pods fail fast.** SSH keepalives bound peer-loss detection to ~2 minutes (a pod restarting under a running job previously hung the executor indefinitely).

**v0.24.0:**

- **Fine‑tune and call it, one command.** `train-remote` gains `--eval-prompts FILE` (the job generates base‑vs‑finetuned completions for held‑out prompts, greedy for comparability, returning `eval_results.json` beside the adapter) and `--container-disk-gb` (pod disk sized to the checkpoint — a 63GB model needs ~160). Verified live on an H100: Muse‑Glimmer‑30B tuned on 140 support conversations answers held‑out order numbers in the trained persona while the base model stalls in its reasoning channel.
- **Vision‑exclusion that actually works.** LoRA target inference is two‑pass — leaf names existing only in vision/audio stacks are dropped (peft matches names model‑wide), shrinking multimodal adapters ~13%; base‑eval generation now runs on GPU.

**v0.23.1:**

- **`train-remote` handles large multimodal checkpoints** — four fixes found and verified by training `meta-models/Muse-Glimmer-30B` end-to-end on a rented H100 (63GB BF16 download, LoRA on the text stack, 258MB adapter returned): multimodal-architecture fallback in the SFT loader, configurable RunPod pod disk (`container_disk_gb`), transformers-5.x-proof `TrainingArguments` construction, and vision-tower exclusion from LoRA target inference.

**v0.23.0:**

- **Three new first-class starters.** `stateset-agents qwen3-coder` (`Qwen/Qwen3-Coder-30B-A3B-Instruct`, 256K ctx, Apache‑2.0), `stateset-agents gpt-oss` (`openai/gpt-oss-20b`, 128K, Apache‑2.0; 120B variant flagged multi‑GPU), and `stateset-agents deepseek-v4` (`deepseek-ai/DeepSeek-V4-Flash`, 1M ctx, MIT — GLM‑style QLoRA+vLLM path with MLA‑correct LoRA targets verified from the weight map).

**v0.22.0:**

- **Architecture consolidation.** The four flagship trainers (GSPO/DAPO/GEPO/VAPO) share one model-loading/checkpoint runtime (`training/trainer_runtime.py`); the seven model starters are thin definition layers over `training/starter_common.py`; research modules moved to `stateset_agents.experimental` (old paths warn for one cycle). All RL math and public APIs unchanged — the full suite passes unmodified.
- **NVIDIA Nemotron 3.5 Lightning starter.** `stateset-agents nemotron-3-5` targets `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (hybrid Mamba‑2 + MoE, 30B total / 3B active, 256K ctx, OpenMDW‑1.1) with Mamba-aware LoRA targets. [`docs/nemotron_3_5_starter.rst`](docs/nemotron_3_5_starter.rst)
- **Quality gates that enforce themselves.** Coverage and mypy-allowlist ratchets fail CI when floors fall behind reality; the security workflow's scanners now actually gate (45 HIGH/CRITICAL findings cleared); `make benchmark-loop` scores the improvement loop against planted ground truth (precision 0.818 / recall 1.0); a weekly `gpu-verify` workflow re-proves the training job on rented hardware.
- **Slimmer repo.** `dashboard/` and `mobile/` moved to their own repositories.

**v0.21.0:**

- **Muse Glimmer 30B first‑class starter.** `stateset-agents muse-glimmer` targets `meta-models/Muse-Glimmer-30B` — Meta's open agentic model (Aug 2026; dense 30B, 131K ctx, Apache‑2.0) — with the standard balanced/memory/quality QLoRA profiles, `init --preset muse-glimmer`, and a `muse-glimmer` preset in the unified finetune driver. [`docs/muse_glimmer_starter.rst`](docs/muse_glimmer_starter.rst)
- **RunPod provider for `train-remote`.** `--provider runpod` rents a GPU pod over SSH, runs the same packaged job every other provider runs, and copies the adapter back. GPU defaults are now per‑provider — `RemoteJobSpec.gpu` no longer hard‑codes a Modal‑specific name.

**v0.20.0:**

- **Run the fine‑tune step without a GPU.** `stateset-agents train-remote` runs the SFT job from `improve` on rented compute (`--provider local|modal`), closing the last gap in the improvement loop. The job itself is unchanged whichever provider runs it, and remote runs install a pinned published package rather than syncing your working tree. [`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md)

**v0.19.0:**

- **MCP server.** `stateset-agents mcp` (`pip install stateset-agents[mcp]`) exposes the improvement loop as tools for any MCP client — Claude Code/Desktop or your own agent. Seven tools, stdio transport, dry‑run‑only training. [`docs/MCP_SERVER.md`](docs/MCP_SERVER.md)

**v0.18.0:**

- **Bring your own agent's logs.** `stateset-agents ingest` converts OpenAI chat‑format and LangChain conversation dumps into framework trajectories — logs from agents built *anywhere* plug straight into the loop.
- **The improvement loop in one command.** `stateset-agents improve run` grades, curates, and emits verified‑runnable training commands (a regression test executes every suggestion against the real CLI parsers).
- **Flagship benchmark recipe.** `make flagship-benchmark-all` — a reproducible 3‑seed GSPO run on an 8B model with publish gates ([`benchmarks/FLAGSHIP.md`](benchmarks/FLAGSHIP.md)).

**v0.16.0 – v0.17.3 (correctness and distribution):**

- **RL‑core correctness overhaul.** All five trainers fixed and behaviorally tested: DAPO freezes rollout‑time old log probs and honors µ inner updates; GEPO runs in log space; GSPO scores exactly the text it sampled and rescores vLLM rollouts; GSPO‑token regained its gradient path; VAPO clips values against rollout predictions with terminal‑token rewards and decoupled GAE; the GRPO loss path uses length‑normalized ratios. A cross‑trainer ratio‑invariant suite guards all of it.
- **Convergence proof in CI.** A nightly job trains a real (tiny) model and asserts the target‑token probability strictly increases — verified against zero‑signal and reversed‑reward controls.
- **API hardening.** Training‑lab routes auth‑gated behind `API_ENABLE_TRAINING_LAB` (off outside development), bounded in‑memory state, fail‑closed production config validation, constant‑time key comparison, identity‑keyed rate limiting.
- **Distribution repaired.** PyPI is current again, wheels ship the runtime config presets, [`stateset-rl-core`](https://pypi.org/project/stateset-rl-core/) is published so `[rust]` and `[full]` resolve, and CI is green across 4 Python versions + Windows.
- **Unified finetune driver.** `examples/finetune_gspo.py --model <preset>` replaced the per‑model script maze with a 12‑model preset registry.

Earlier highlights: v0.15.3 shipped Rust accelerator wheels (abi3‑py310) and model‑level Prometheus inference metrics; v0.15.0 added the getting‑started ladder; v0.13.2 shipped the whitepaper §11.7 three‑seed canonical benchmark (judge improvement **+0.079**, [artifact](benchmark_results/whitepaper_v1/customer_support_3seed_judge_qwen25_05b_instruct.json)).

Full breakdown in [CHANGELOG.md](CHANGELOG.md).

---

## Renting GPUs, and knowing what it cost

Model/provider support is now tiered as `default`, `frontier-preview`, or
`compatibility`, with separate configured, smoke, training, serving, and
production certification stages. `stateset-agents model-support --json`
returns the auditable catalog and its dated evidence. See
[`docs/MODEL_PROVIDER_CERTIFICATION.md`](docs/MODEL_PROVIDER_CERTIFICATION.md).

Before renting anything, resolve a non-billable RunPod plan:

```bash
stateset-agents train-remote --provider runpod \
  --dataset data/train.jsonl --base-model Qwen/Qwen3.8-Flash-Next \
  --plan-only
```

Known measured models automatically select catalog GPU/count/disk defaults.
Frontier or unknown plans are explicitly labeled estimates and require a
`--max-cost` ceiling before execution. `--plan-only` provisions nothing;
`--dry-run` runs on the selected provider and may still allocate compute.

Four commands cover the whole rented-hardware lifecycle. Every pod is
terminated on every exit path — success, failure, timeout, or your laptop
dying mid-run — and every pod records what it cost.

| Command | What it does |
|---|---|
| `train-remote` | Rents a GPU, fine-tunes, returns the adapter plus `eval_results.json`, gives the hardware back |
| `chat-remote` | Multi-turn conversation with a tuned model; saves every transcript in the format `ingest` accepts |
| `serve-remote` | Persistent vLLM endpoint with a bearer token, `--max-hours` self-destruct, `--list` / `--stop` |
| `costs` | What every remote run actually cost — model, hardware, duration, dollars |

Cost control is built in rather than bolted on: `--max-cost N` refuses to
start a run whose worst case would exceed N dollars, and a pod the provider
will not price is refused rather than rented. `--cloud-type COMMUNITY` uses
spot pricing, `--network-volume-id` keeps checkpoints alive across pod death,
and `--gpu-count 2` shards a checkpoint too large for one card (verified: 63GB
across two 48GB cards).

Adapters are not anonymous either — each carries a manifest with its base
model, dataset **content hash**, hyperparameters, eval outcome, and parent
adapter, which `stateset-agents adapters` reads back as a family tree.

See [`docs/RUNPOD_GUIDE.md`](docs/RUNPOD_GUIDE.md) for sizing, capacity
behaviour, and a troubleshooting table covering every failure mode this
project actually hit.

## Why group‑based optimization?

Traditional RLHF/PPO trains on one sampled response at a time. In long conversations this leads to high‑variance updates and brittle behavior.  
StateSet Agents implements **group‑relative methods**:

- **GRPO (Group Relative Policy Optimization)**: sample a group of trajectories per prompt, compute advantages relative to the group baseline, then apply clipped policy‑gradient updates.
- **GSPO (Group Sequence Policy Optimization)**: a more stable sequence‑level variant (Alibaba Qwen team) that avoids token‑level collapse on long outputs and MoE models.

The result is steadier learning for dialogue tasks.

---

## Core concepts

- **Agent**: wraps a causal LM and exposes `initialize()` and `generate_response()`.
  - `MultiTurnAgent` handles conversation history and state.
  - `ToolAgent` adds function/tool calling.
- **Environment**: defines episode reset/step logic and optional reward hooks.
  - `ConversationEnvironment` ships with scenario‑driven multi‑turn conversations.
  - `TaskEnvironment` is for goal‑oriented tasks.
- **Trajectory**: a multi‑turn record of turns, rewards, and metadata (`MultiTurnTrajectory`).
- **Rewards**: `RewardFunction` subclasses and factories; combined via `CompositeReward` or multi‑objective reward models.
- **Training**: trainers in `stateset_agents.training` implement GRPO‑family updates, GAE/value heads, KL regularization, LoRA support, and optional distributed/vLLM execution.

---

## Reward semantics

Reward functions can be evaluated per-step or only at episode end. Set
`reward_type` on your `RewardFunction` to control how the environment applies it:

- `RewardType.IMMEDIATE` or `RewardType.DENSE`: compute per-step rewards only.
- `RewardType.CUMULATIVE` or `RewardType.SPARSE`: compute a final reward only.

A reward without `reward_type` is applied exactly once per decision: per step
in environments that score steps (such as `ConversationEnvironment`, where each
reply is scored against the conversation it answers), otherwise once at episode
end. Set `reward_type` explicitly when you need a specific phase.

---

## Tool calling (ToolAgent)

`ToolAgent` lets a model request a tool via a JSON block, which the agent executes:

```python
import asyncio
from stateset_agents.core.agent import AgentConfig, ToolAgent

def add(a: int, b: int) -> int:
    return a + b

async def main():
    agent = ToolAgent(
        AgentConfig(model_name="stub://tools", use_stub_model=True),
        tools=[
            {
                "name": "add",
                "description": "Add two integers",
                "parameters": {"a": "int", "b": "int"},
                "function": add,
            }
        ],
    )
    await agent.initialize()
    # The model should respond with a JSON tool call like:
    # {"tool": "add", "parameters": {"a": 1, "b": 2}}
    print(await agent.generate_response("Please calculate 1 + 2"))

asyncio.run(main())
```

---

## Installation

### Core (lightweight, stub‑ready)

```bash
pip install "stateset-agents==1.16.1" # current stable release
pip install "stateset-agents @ git+https://github.com/stateset/stateset-agents.git@v1.16.1"
```

That's enough for the [five-minute demo](#the-improvement-loop), the stub
backend, and the CLI. Training real models needs `[training]` below.

> PyPI tracks the release tags. For unreleased work on master:
>
> ```bash
> pip install "git+https://github.com/stateset/stateset-agents@master"
> ```

### Training / real models

```bash
pip install "stateset-agents[training]"
```

### Optional extras

```bash
pip install "stateset-agents[auto-research]" # Autonomous experiment loop + Optuna
pip install "stateset-agents[trl]"           # TRL GRPO integration + bitsandbytes
pip install "stateset-agents[vllm]"          # vLLM generation backend
pip install "stateset-agents[hpo]"           # Optuna/Ray Tune HPO
pip install "stateset-agents[api]"           # FastAPI service
pip install "stateset-agents[distributed]"   # DeepSpeed / multi‑GPU helpers
pip install "stateset-agents[coreweave]"     # CKS training + Dedicated Inference
pip install "stateset-agents[nebius]"        # Serverless AI jobs + endpoints
pip install "stateset-agents[rust]"          # Rust-accelerated GAE/advantage kernels (stateset-rl-core)
pip install "stateset-agents[full]"          # Most extras in one go
```

### Node.js API client

The dependency-free, typed Node.js client lives in [`npm/`](npm/) and targets
the stable Messages and OpenAI-compatible API surfaces. It supports JSON and
SSE streaming, bearer authentication, timeouts, structured errors, and custom
`fetch` implementations. Until its first registry publication, validate or use
the workspace package directly:

```bash
npm --prefix npm ci
npm --prefix npm test
```

The tagged release workflow publishes it as `@stateset/agents` only when its
version exactly matches the Git tag. See [`npm/README.md`](npm/README.md) for
the client API.

> This repository also contains an internal, unpublished Rust crate at the repo root (a StateSet
> commerce daemon) that is unrelated to the `stateset-rl-core` accelerator behind `[rust]` above.
> See `docs/RUST_CRATES.md` for how the two Rust crates in this repo relate.

### Model starter paths

One driver covers every supported model — `--dry-run` is the default, so nothing
trains until you ask:

```bash
pip install "stateset-agents[training,trl]"
python examples/finetune_gspo.py --list-models              # 20 presets
python examples/finetune_gspo.py --model qwen3.5-0.8b       # dry run: show the resolved config
python examples/finetune_gspo.py --model qwen3.5-0.8b --no-dry-run   # actually train
```

Useful flags: `--starter-profile {balanced,memory,quality}` (the `memory` profile
uses 4‑bit quantization and smaller context/group sizes), `--use-lora/--no-lora`,
`--use-4bit/--use-8bit`, `--use-vllm`, `--wandb`, `--export-merged`,
`--write-config PATH`.

Several models ship a dedicated starter with tuned defaults. Other checkpoints use
the unified GSPO preset or frontier training commands. A ✅ marks a completed
fine-tuning run on rented hardware.

| Model | Training entry point | Live-verified | Notes |
|---|---|---|---|
| `ibm-granite/granite-4.0-micro` | `stateset-agents granite-4-micro` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `meta-llama/Llama-3.2-1B-Instruct` | `stateset-agents llama-3-2-1b` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `meta-llama/Llama-3.2-3B-Instruct` | `stateset-agents llama-3-2-3b` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `Qwen/Qwen3-4B-Instruct-2507` | `stateset-agents qwen3-4b-instruct` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `allenai/Olmo-3-7B-Instruct` | `stateset-agents olmo-3-7b` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `stateset-agents deepseek-r1-1-5b` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `stateset-agents deepseek-r1-7b` | | LoRA/QLoRA; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `google/functiongemma-270m-it` | `python -m stateset_agents.training.sft --base-model google/functiongemma-270m-it ...` | | Tool-calling SFT only; [guide](examples/README.md#additional-small-models-and-functiongemma) |
| `Qwen/Qwen3.5-0.8B` | `stateset-agents qwen3-5-0-8b` | ✅ | Cheapest path to a first run (~$0.30) |
| `meta-models/Muse-Glimmer-30B` | `stateset-agents muse-glimmer` | ✅ | Meta's open agentic model; dense 30B, multimodal, 131K ctx, Apache‑2.0 |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `stateset-agents nemotron-3-5` | ✅ | Hybrid Mamba‑2 + MoE reasoning model, 3B active params |
| `Qwen/Qwen3.8-27B` | `stateset-agents qwen3-8-27b` | ✅ | Hybrid linear/standard attention, multimodal, 256K ctx, Apache‑2.0 — ~56GB BF16 |
| `Qwen/Qwen3.8-Flash-Next` | `python examples/finetune_gspo.py --model qwen3.8-flash-next` | | Qwen4 architecture preview; 125B main / 6B active + 51B n-gram embeddings; native multimodal, 262K ctx |
| `Qwen/Qwen4-35B-A3B` | `stateset-agents frontier-sft --model qwen4-35b-a3b --dry-run` | Tiny CPU model | Text LoRA SFT and GSPO with the `[qwen4]` extra. [Supported models](docs/SUPPORTED_MODELS.md) |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | `stateset-agents qwen3-coder` | | 128 experts / 8 active, 256K ctx, Apache‑2.0 |
| `openai/gpt-oss-20b` | `stateset-agents gpt-oss` | | 32 experts / 4 active, 128K ctx, Apache‑2.0 |
| `deepseek-ai/DeepSeek-V4-Flash` | `stateset-agents deepseek-v4` | | MLA attention, 256 experts, 1M ctx, MIT — QLoRA + vLLM |
| `google/gemma-4-31B-it` | `stateset-agents gemma-4-31b` | | Use `--starter-profile memory` on tighter GPU budgets |
| `google/gemma-4-E2B-it` | `stateset-agents gemma-4-e2b` | | Text-only LoRA/QLoRA; install `[gemma4]`; [guide](examples/README.md#small-gemma-models-e2b-and-e4b) |
| `google/gemma-4-E4B-it` | `stateset-agents gemma-4-e4b` | | Same profiles; E4B includes about 8B parameters with embeddings |
| `Qwen/Qwen3.5-2B` | `stateset-agents qwen3-5-2b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `Qwen/Qwen3.5-4B` | `stateset-agents qwen3-5-4b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `Qwen/Qwen3.5-9B` | `stateset-agents qwen3-5-9b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `HuggingFaceTB/SmolLM3-3B` | `stateset-agents smollm3-3b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `microsoft/Phi-4-mini-instruct` | `stateset-agents phi-4-mini` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `mistralai/Ministral-3-3B-Instruct-2512-BF16` | `stateset-agents ministral-3-3b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `stateset-agents ministral-3-8b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `LiquidAI/LFM2.5-2.6B` | `stateset-agents lfm2-5-2-6b` | | Text-only LoRA/QLoRA; install `[small-models]`; [guide](examples/README.md#more-small-models-qwen-smollm-phi-ministral-and-liquid) |
| `moonshotai/Kimi-K2.6` | `stateset-agents kimi-k2-6` | | |
| `moonshotai/Kimi-K3` | `stateset-agents kimi-k3` | | **Provisional** — HF weights unpublished as of 2026‑07‑16 |
| `zai-org/GLM-5.1` | `python examples/finetune_glm5_1_gspo.py` | | 754B MoE, QLoRA‑only + vLLM |
| `zai-org/GLM-5.2` | `python examples/finetune_glm5_2_gspo.py` | | 754B MoE, QLoRA‑only + vLLM |
| `zai-org/GLM-5.3-Flash` | `python examples/finetune_gspo.py --model glm5.3-flash` | | 320B / 18B active, native multimodal, FP8, 1M ctx |
| `thinkingmachines/Inkling-Small` | `stateset-agents train-remote --provider tinker --base-model thinkingmachines/Inkling-Small ...` | | Tinker-native 276B / 12B-active multimodal MoE; remote-autograd SFT/RL, hosted sampler/state pointers |

Every CLI starter accepts the same flags: `--json-output`, `--list-profiles`,
`--starter-profile NAME`, `--write-config PATH`, `--config PATH --no-dry-run`.
The GLM starters are importable too (`from stateset_agents.training.glm5_2_starter
import get_glm5_2_config, run_glm5_2_config`), as are the others.

### Supported models

First-class starters ship for **Qwen 3.5 0.8B**, **Muse Glimmer 30B**, **Nemotron 3.5 Lightning**, **Qwen3.8 27B**, **Qwen3-Coder 30B**, **gpt-oss 20B**, **DeepSeek V4 Flash**, **Gemma 4 31B IT**, **Kimi-K2.6**, **Kimi-K3** *(provisional)*, **GLM 5.1**, and **GLM 5.2**. Architecture-aware unified presets additionally cover **GLM-5.3-Flash**, **Qwen3.8-Flash-Next**, and **Qwen4-35B-A3B**. Reference examples and hosting plans cover Qwen 3.5 27B, Qwen 3, Qwen 2.5, Kimi-K2.5, Gemma 3 / Gemma 2 27B IT, Llama 3, Llama 2 7B, and Mistral 7B. Compatible Hugging Face causal LMs work through the generic flow; native multimodal conditional-generation repositories use StateSet's composite-loader fallback for text-only RL.

See [`docs/SUPPORTED_MODELS.md`](docs/SUPPORTED_MODELS.md) for the full matrix, algorithm compatibility, and instructions for adding a new starter.

### Experimental namespace

Research-grade modules (neural architecture search, multimodal processing,
long-term planning, few-shot adaptation, the intelligent orchestrator,
adaptive learning controller, and multi-agent coordination) live in
`stateset_agents.experimental`. They carry **no API-stability guarantees**
and may change or be removed in any release. The former
`stateset_agents.core.<module>` import paths still work for one deprecation
cycle and emit a `DeprecationWarning`.

### Stable v1 compatibility contract

The supported top-level Python exports and production HTTP operations are
frozen in [`contracts/public_api_v1.json`](contracts/public_api_v1.json).
Every pull request and release runs `make api-compatibility`; an unreviewed
addition, removal, signature-schema change, or response-schema change fails
closed. See [`docs/API_COMPATIBILITY.md`](docs/API_COMPATIBILITY.md) for the
covered surface, deprecation window, and migration process. Experimental and
opt-in training-lab APIs are intentionally outside this guarantee.

### Component maturity and security response

Every canonical product domain has an evidence-backed Stable, Beta, or
Experimental designation in the
[`component maturity policy`](docs/COMPONENT_MATURITY.md). CI rejects missing
tests, documentation, evidence, limitations, graduation criteria, or invalid
stable-contract references. The public [`security policy`](SECURITY.md) defines
private reporting, severity-based response targets, coordinated disclosure,
and safe harbor; the independent third-party review remains explicitly pending.
Run the same fail-closed validation locally with:

```bash
make release-governance
```

### Dashboard and mobile app (separate repos)

The React + Vite dashboard and Expo mobile app — working clients for the
simulator-backed `/api/lab/*` "Training Lab" router — live in their own
repositories:
[stateset-agents-dashboard](https://github.com/stateset/stateset-agents-dashboard)
and
[stateset-agents-mobile](https://github.com/stateset/stateset-agents-mobile)
(extracted from this repo with full history, 2026-08-11). Both are runnable
locally but have no deployment path today — the router is gated behind auth
and the `API_ENABLE_TRAINING_LAB` flag (off by default).

### API serving (/v1/messages)

```bash
export INFERENCE_BACKEND=vllm
export INFERENCE_BACKEND_URL=http://localhost:8001
export INFERENCE_DEFAULT_MODEL=moonshotai/Kimi-K2.5
# Optional: ask the backend to include token usage in streaming chunks when supported.
export INFERENCE_STREAM_INCLUDE_USAGE=true
```

```bash
curl http://localhost:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moonshotai/Kimi-K2.5",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

OpenAI-compatible endpoint:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moonshotai/Kimi-K2.5",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

### Helm deployment

```bash
helm upgrade --install stateset-agents deployment/helm/stateset-agents \
  --namespace stateset-agents
```

---

## Quick start

### 1) Stub hello world (no downloads)

Runs without Torch/transformers and is ideal for CI or prototyping.

```python
import asyncio
from stateset_agents import MultiTurnAgent
from stateset_agents.core.agent import AgentConfig

async def main():
    agent = MultiTurnAgent(AgentConfig(model_name="stub://demo"))
    await agent.initialize()
    reply = await agent.generate_response([{"role": "user", "content": "Hi!"}])
    print(reply)

asyncio.run(main())
```

### 2) Chat with a real model

```python
import asyncio
from stateset_agents import MultiTurnAgent
from stateset_agents.core.agent import AgentConfig

async def main():
    agent = MultiTurnAgent(
        AgentConfig(
            model_name="your-real-model-id",
            max_new_tokens=128,
            temperature=0.7,
        )
    )
    await agent.initialize()
    messages = [{"role": "user", "content": "What is GRPO?"}]
    print(await agent.generate_response(messages))

asyncio.run(main())
```

For the zero-download onboarding path, run `python examples/quick_start.py`.

---

## Train a multi‑turn agent with GRPO

The high‑level `train(...)` helper chooses single‑turn vs multi‑turn GRPO automatically.

```python
import asyncio
from stateset_agents import (
    MultiTurnAgent,
    ConversationEnvironment,
    CompositeReward,
    HelpfulnessReward,
    SafetyReward,
    train,
)
from stateset_agents.core.agent import AgentConfig

async def main():
    # 1) Agent
    agent = MultiTurnAgent(
        AgentConfig(
            model_name="stub://quickstart",
            use_stub_model=True,
            system_prompt="You are a helpful customer support assistant.",
        )
    )
    await agent.initialize()

    # 2) Environment
    scenarios = [
        {
            "id": "refund",
            "topic": "refunds",
            "context": "User wants a refund for a delayed order.",
            "user_responses": [
                "My order is late.",
                "I'd like a refund.",
                "Thanks for your help.",
            ],
        }
    ]
    env = ConversationEnvironment(scenarios=scenarios, max_turns=6)

    # 3) Reward
    reward_fn = CompositeReward(
        [HelpfulnessReward(weight=0.7), SafetyReward(weight=0.3)]
    )

    # 4) Train
    trained_agent = await train(
        agent=agent,
        environment=env,
        reward_fn=reward_fn,
        num_episodes=4,
        profile="balanced",
        training_mode="single_turn",
        save_path="./outputs/refund_agent",
    )

    # 5) Try the trained model
    resp = await trained_agent.generate_response(
        [{"role": "user", "content": "My order was delayed, what can you do?"}]
    )
    print(resp)

asyncio.run(main())
```

With a real model, `train(...)` asks the agent for full turns
(`MultiTurnAgent.generate_turn`), so each trajectory carries the exact
prompt and response token ids the policy sampled. The loss then takes one
padded forward pass per trajectory group and evaluates the configured
[`PolicyObjective`](docs/OBJECTIVES.md) on per-token log-probs; stub and
text-only agents fall back to the sequence-level path. Pick any preset and
PPO-style inner updates through the config:

```python
trained_agent = await train(
    agent=agent,
    environment=env,
    reward_fn=reward_fn,
    num_episodes=4,
    config_overrides={
        "objective": "dapo",          # or dr_grpo, cispo, rloo, gspo, ...
        "objective_overrides": {"clip_high": 0.3},
        "num_gradient_updates": 2,    # inner updates against frozen old log-probs
    },
)
```

Rollouts can come from an inference engine instead of Hugging Face
`generate`: `agent.set_rollout_backend(VLLMGenerator(...))`. The trainers
push the policy's weights into the engine after every optimizer step
(`rollout_sync`), and `old_logprobs_source="sampler"` importance-corrects
rollouts from an engine that lags the policy (`docs/OBJECTIVES.md`).

`stateset-agents train --list-objectives` prints every preset with its
advantage estimator, ratio level, clip, aggregation, and KL estimator.

More end‑to‑end scripts live in `examples/complete_grpo_training.py` and `examples/production_ready_customer_service.py`.

---

## Continual learning + long‑term planning (optional)

Enable planning context and replay/LwF in the trainer with config overrides:

```python
agent = MultiTurnAgent(
    AgentConfig(
        model_name="stub://quickstart",
        use_stub_model=True,
        enable_planning=True,
        planning_config={"max_steps": 4},
    )
)

trained_agent = await train(
    agent=agent,
    environment=env,
    reward_fn=reward_fn,
    num_episodes=4,
    training_mode="single_turn",
    # resume_from_checkpoint="./outputs/checkpoint-100",
    config_overrides={
        "continual_strategy": "replay_lwf",
        "continual_kl_beta": 0.1,
        "replay_buffer_size": 500,
        "replay_ratio": 0.3,
        "replay_sampling": "balanced",
        "task_id_key": "task_id",
        "task_schedule": ["task_a", "task_b"],
        "task_switch_steps": 25,
    },
)

context = {"conversation_id": "demo-trip", "goal": "Plan a 4-day trip to Kyoto"}
resp = await trained_agent.generate_response(
    [{"role": "user", "content": "Can you draft a plan?"}],
    context=context,
)

followup = await trained_agent.generate_response(
    [{"role": "user", "content": "Great. What should we do next?"}],
    context={"conversation_id": "demo-trip", "plan_update": {"action": "advance"}},
)

# To update the plan goal explicitly:
# context={"conversation_id": "demo-trip", "plan_goal": "Plan a 4-day trip to Osaka"}
```

---

## Other training algorithms

These algorithms are available when training deps are installed. GSPO, GEPO,
DAPO, and VAPO live under `stateset_agents.training`; PPO and RLAIF are
**experimental** and live under `stateset_agents.experimental` (since v0.64.0;
the old `stateset_agents.training` import paths were removed in v0.65.0):

- **GSPO**: stable sequence‑level GRPO variant (`GSPOTrainer`, `GSPOConfig`, `train_with_gspo`)
- **GEPO**: expectation‑based group optimization for heterogeneous/distributed setups
- **DAPO**: decoupled clip + dynamic sampling for reasoning‑heavy tasks
- **VAPO**: value‑augmented group optimization (strong for math/reasoning)
- **PPO baseline** (experimental): standard PPO trainer for comparison (`stateset_agents.experimental.ppo`)
- **RLAIF** (experimental): RL from AI feedback via judge/reward models (`stateset_agents.experimental.rlaif`)

Every trainer above evaluates a named [`PolicyObjective`](docs/OBJECTIVES.md)
and accepts `objective="<preset>"` on its config to swap the advantage
estimator, ratio level, clipping, aggregation, and KL estimator; trainers
whose rollouts store sequence-level log-probs reject token-level presets at
construction with the compatible names.

Minimal GSPO sketch:

```python
from stateset_agents.training import get_config_for_task, GSPOConfig, train_with_gspo
from stateset_agents.rewards.multi_objective_reward import create_customer_service_reward

base_cfg = get_config_for_task("customer_service", model_name="your-real-model-id")
gspo_cfg = GSPOConfig.from_training_config(base_cfg, num_outer_iterations=5)

trained_agent = await train_with_gspo(
    config=gspo_cfg,
    agent=agent,
    environment=env,
    reward_model=create_customer_service_reward(),
)
```

See `docs/GSPO_GUIDE.md`, `docs/ADVANCED_RL_ALGORITHMS.md`, and `examples/train_with_gspo.py` for full configs.

---

## Scaffold a fine‑tuning project in 30 seconds

If you're building a fine‑tune for a client, start from a template instead of from scratch:

```bash
# See what's available
stateset-agents starter list

# Multi-turn customer support agent (the framework's differentiator)
stateset-agents starter customer-support ./my-client

# Single-turn math reasoner with verifiable rewards
stateset-agents starter gsm8k-math ./math-bench

# Agent that learns to invoke tools/APIs (weather, calculator, search stubs)
stateset-agents starter tool-calling-agent ./tool-agent

# Bare scaffold — edit everything
stateset-agents starter minimal ./hack
```

Each scaffold lands a runnable project: `config.yaml`, `scenarios.jsonl` (where applicable), `reward.py`, `train.py`, `eval.py`, `serve.sh`, plus a tailored `README.md`. From clone to running endpoint in three commands:

```bash
cd my-client
pip install -r requirements.txt
python train.py                          # trains on the bundled sample data
./serve.sh outputs/customer_support_v1   # serves via FastAPI gateway
```

Replace `scenarios.jsonl` with your client's data — same schema — and you're consulting.

---

## Chat with your fine‑tune locally

```bash
# Interactive REPL — no API server needed, exits cleanly with /quit or Ctrl+D
stateset-agents chat --model Qwen/Qwen3.5-0.8B --checkpoint outputs/acme_v1

# With live reward grading — see scores after every assistant turn
stateset-agents chat --grade customer_support --history conversation.jsonl
```

The chat REPL is the fastest path from "did my fine-tune even load?" to "let me feel how it behaves on the queries that matter." The optional `--history` flag captures every turn to JSONL for later grading or replay; `--grade` shows live composite-reward scores so you can spot reward-function disagreements with your intuition in real time.

## Curate good examples — build the next training set

After capturing many conversations, score them with the same reward function used during training, and curate the high-scoring ones as new training data:

```bash
# Grade every transcript in a directory + collect good examples into one JSONL
make grade-batch DIR=transcripts/ REWARD=customer_support \
                 CURATED=curated.jsonl THRESHOLD=0.7

# One-shot summary across all graded sessions
make grade-batch-summary GRADED_DIR=transcripts/graded
```

The curated file is **idempotent across reruns** — duplicate (prompt, response) pairs are skipped, so you can re-grade as your reward function evolves without polluting the curated set.

This closes the **human-in-the-loop curation cycle**: train → eval → chat → capture → grade → curate → train again.

## Benchmark your fine‑tune

After training, you usually want a defensible number: *did this actually improve over the base model, by how much, and is it reproducible?* The framework ships a Phase‑0 benchmark pipeline across **three tasks** (GSM8K, the bundled customer‑support corpus, and the tool‑calling corpus). Results become publication-grade only after the strict provenance and replication gates below pass.

**Quick path:** open one of the bundled Colab notebooks. The whitepaper §11.7 canonical result was produced by `customer_support_3seed_judge.ipynb` — judge improvement **+0.079** with three-seed agreement on Qwen2.5-0.5B-Instruct ([artifact](benchmark_results/whitepaper_v1/customer_support_3seed_judge_qwen25_05b_instruct.json)).

| Notebook | Task | Runtime on A100 |
|---|---|---|
| **`notebooks/customer_support_3seed_judge.ipynb`** | **Whitepaper §11.7 publication-gate notebook — 3 seeds × dual eval (rubric + LLM judge)** | ~25 min |
| `notebooks/whitepaper_v1_comparative_trainers.ipynb` | TRL GRPO vs GSPO vs DAPO head-to-head on §11.7 protocol | ~45 min |
| `notebooks/whitepaper_v1_gsm8k_benchmark.ipynb` | GSM8K (single‑turn math) — binary reward | ~45 min |
| `notebooks/whitepaper_v1_gsm8k_benchmark_v2.ipynb` | GSM8K — dense-reward A/B variant | ~45 min |
| `notebooks/customer_support_4h.ipynb` | Multi‑turn customer support (single-seed) | ~3 h |
| `notebooks/vllm_speedup_benchmark.ipynb` | HF generate vs vLLM throughput sweep for §6.4 | ~20 min |

See [`notebooks/README.md`](notebooks/README.md) for all ten core notebooks (the four above plus quickstart, tool-calling, curate, SFT-closure, and the standard GSM8K variant). Every notebook is JSON-validated **and lint-checked** in CI via [`scripts/lint_notebooks.py`](scripts/lint_notebooks.py) — pre-flighting against the eight foot-gun patterns from [issue #16](https://github.com/stateset/stateset-agents/issues/16) (asyncio.run in Jupyter, abstract `Agent` base, flash-attn defaults, etc.).

**CLI path** (local A100 / H100):

```bash
# 6-second pipeline health check (no GPU)
make benchmark-smoke

# Run one configuration
make benchmark-phase0 TRAINER=gspo SEED=42

# Full matrix: 3 trainers × 3 seeds × 1 task = 9 runs
make benchmark-phase0-all

# Aggregate JSONs → markdown + CSV + PNG figures + gate report
make release-whitepaper-v1
```

The pipeline:

- **Reproducibility.** `set_all_seeds()` covers Python random, NumPy, PyTorch (CPU + CUDA), and Transformers in one call. Publication evidence carries full source, model, and dataset commits.
- **Schema.** Each run produces a single JSON conforming to `benchmark_results/SCHEMA.md`. Every published number traces back to a file.
- **Publication gates.** Three unique seeds, σ ≤ 0.10, +0.03 improvement, one full source/model revision, real hardware/VRAM/wall-clock evidence, and bounded gradient stability. Synthetic demo rows are excluded by default and can never pass.
- **Figures.** `make benchmark-plot` produces two whitepaper‑ready PNGs (pass@1 per trainer, improvement ranking) plus a matplotlib‑free text fallback.
- **One‑shot release.** `make release-whitepaper-v1` now fails closed unless every gate passes, then aggregates → plots → generates the whitepaper §11.7 markdown snippet → copies figures into `docs/figures/` → writes a release manifest.
- **Neutral comparison.** `benchmarks/shootout.py` executes framework adapters
  from one attested configuration, rotates run order, attempts the entire
  matrix even after individual failures, and writes complete attempt
  accounting. StateSet-versus-TRL evidence is retained today; verl, NeMo RL,
  and OpenRLHF remain required evidence gates rather than implied wins. See
  [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

See `benchmark_results/README.md` for the full pipeline reference.

---

## Offline RL: Learn from logged conversations

> **Experimental.** The offline RL algorithms live in
> `stateset_agents.experimental.offline_rl` (moved from `stateset_agents.training`
> in v0.64.0; the old paths were removed in v0.65.0). They carry no API
> stability guarantee until they pass a learning test on a realistic dialogue
> task — see [component maturity](docs/COMPONENT_MATURITY.md).

Train agents from historical conversation logs without online interaction. Useful when:
- You have existing customer service transcripts
- Online training is expensive or risky
- You want to bootstrap before online fine‑tuning

### Available Algorithms

| Algorithm | Best For | Key Innovation |
|-----------|----------|----------------|
| **BCQ** | Conservative learning | VAE‑constrained action space |
| **BEAR** | Distribution matching | MMD kernel regularization |
| **CQL** | Pessimistic Q‑values | Conservative Q‑function penalty |
| **IQL** | Expectile regression | Implicit value learning |
| **Decision Transformer** | Sequence modeling | Return‑conditioned generation |

### Quick Start

```python
from stateset_agents.data import ConversationDataset, ConversationDatasetConfig
from stateset_agents.experimental.offline_rl.bcq import BCQConfig, BCQTrainer

# Load historical conversations
config = ConversationDatasetConfig(quality_threshold=0.7)
dataset = ConversationDataset.from_jsonl("conversations.jsonl", config)

# Train with BCQ
bcq_config = BCQConfig(
    hidden_dim=256,
    latent_dim=64,
    num_epochs=100,
)
trainer = BCQTrainer(bcq_config)
await trainer.train(dataset)
```

### Offline Value Baselines

Fit value and Q functions to logged conversations, for use as baselines in
online training:

```python
from stateset_agents.experimental.offline_rl.offline_grpo import (
    OfflineGRPOConfig,
    OfflineGRPOTrainer,
)

config = OfflineGRPOConfig(offline_algorithm="cql", pretrain_value_epochs=10)
trainer = OfflineGRPOTrainer(config, dataset=dataset)  # dataset with an EmbeddingCache
await trainer.pretrain_value_functions()
value = trainer.get_value_estimate(state_embedding)  # one state -> float
```

See `docs/OFFLINE_RL_SIM_TO_REAL_GUIDE.md` for complete documentation.

---

## Sim‑to‑Real Transfer

> **Experimental.** Sim-to-real lives in `stateset_agents.experimental.sim_to_real`
> (moved from `stateset_agents.training`, `.evaluation`, and `.environments` in
> v0.64.0; the old paths were removed in v0.65.0, and the deprecated root
> `stateset_agents.SimToRealMetrics`/`SimToRealEvaluator`/`ConversationSimulator`/
> `ConversationSimulatorConfig` exports are removed in v0.66.0). Public benchmark
> evidence is still pending — see [component maturity](docs/COMPONENT_MATURITY.md).

Train in simulation, deploy to real users. The framework provides:

### Domain Randomization

Generate diverse training scenarios with randomized user personas:

```python
from stateset_agents.experimental.sim_to_real.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizer,
)

config = DomainRandomizationConfig(
    persona_variation=0.3,
    topic_variation=0.2,
    style_variation=0.2,
)
randomizer = DomainRandomizer(config)

# Randomize during training
persona = randomizer.sample_persona()
scenario = randomizer.sample_scenario(topic="returns")
```

### Conversation Simulator

Calibratable simulator with adjustable realism:

```python
from stateset_agents.experimental.sim_to_real.conversation_simulator import (
    ConversationSimulator,
    ConversationSimulatorConfig,
)

simulator = ConversationSimulator(ConversationSimulatorConfig(
    base_model="gpt2",
    realism_level=0.8,
))

# Calibrate to real data
await simulator.calibrate(real_conversations)

# Measure sim‑to‑real gap
gap = simulator.compute_sim_real_gap(real_data, sim_data)
```

### Progressive Transfer

Gradually transition from simulation to real interactions:

```python
from stateset_agents.experimental.sim_to_real.transfer import (
    SimToRealConfig,
    SimToRealTransfer,
)

transfer = SimToRealTransfer(SimToRealConfig(
    transfer_schedule="cosine",  # linear, exponential, step
    warmup_steps=100,
    total_steps=1000,
))

# Get current sim/real mixing ratio
sim_ratio = transfer.get_sim_ratio(current_step)
```

See `docs/OFFLINE_RL_SIM_TO_REAL_GUIDE.md` for complete documentation.

---

## Hyperparameter optimization (HPO)

Install with `stateset-agents[hpo]`, then:

```python
from stateset_agents.training import TrainingConfig, TrainingProfile
from stateset_agents.training.hpo import quick_hpo

base_cfg = TrainingConfig.from_profile(
    TrainingProfile.BALANCED, num_episodes=100
)

summary = await quick_hpo(
    agent=agent,
    environment=env,
    reward_function=reward_fn,
    base_config=base_cfg,
    n_trials=30,
)
print(summary.best_params)
```

See `docs/HPO_GUIDE.md` and `examples/hpo_training_example.py`.

---

## Custom rewards

Use the decorator for quick experiments:

```python
from stateset_agents.core.reward import reward_function

@reward_function(weight=0.5)
async def politeness_reward(turns, context=None) -> float:
    return 1.0 if any("please" in t.content.lower() for t in turns) else 0.0
```

Combine with built‑ins via `CompositeReward`.

Before training, exercise the real reward on reviewed candidate groups:

```bash
stateset-agents reward-audit examples/data/reward_audit_gsm8k.json \
  --reward stateset_agents.data.gsm8k:GSM8KReward \
  --output reward-report.json
```

The [reward audit guide](docs/REWARD_AUDIT.md) covers constant rewards, unstable
scores, failed calls, and expected rankings. This checks reward behavior on
supplied examples; keep model quality evaluation independent.

---

## Custom environments

Subclass `Environment` for task‑specific dynamics:

```python
from stateset_agents.core.environment import Environment, EnvironmentState
from stateset_agents.core.trajectory import ConversationTurn

class MyEnv(Environment):
    async def reset(self, scenario=None) -> EnvironmentState:
        ...

    async def step(
        self, state: EnvironmentState, action: ConversationTurn
    ):
        ...
```

---

## Checkpoints

- `train(..., save_path="...")` saves an agent checkpoint.
- Load later:

```python
from stateset_agents.core.agent import load_agent_from_checkpoint

agent = await load_agent_from_checkpoint("./outputs/refund_agent")
```

---

## Auto‑Research

Run autonomous hyperparameter experiments overnight. The loop proposes configurations, trains with a time budget, evaluates on held‑out scenarios, and keeps only improvements.

```bash
# Quick test (no GPU)
stateset-agents auto-research --stub --max-experiments 5

# Real training with smart proposer
stateset-agents auto-research --proposer smart --improvement-patience 10

# From a config file
stateset-agents auto-research --config config.yaml
```

7 proposer strategies (perturbation, smart, adaptive, random, grid, bayesian, LLM), 5 search spaces, early abort on bad experiments, resume from checkpoint, W&B logging, and post‑run analysis with parameter importance.

```python
# Load and analyze results after a run
from stateset_agents.training.auto_research import ExperimentTracker, compare_runs
tracker = ExperimentTracker.load("./auto_research_results")
tracker.print_summary()
print(compare_runs("./run_a", "./run_b"))
```

See `docs/AUTO_RESEARCH_GUIDE.md` for the full guide.

---

## CLI

The CLI is a thin wrapper around the Python API:

```bash
stateset-agents version
stateset-agents doctor
stateset-agents train --stub
stateset-agents train --config ./config.yaml --no-dry-run --save ./outputs/ckpt
stateset-agents evaluate --checkpoint ./outputs/ckpt --message "Hello"
stateset-agents serve --host 0.0.0.0 --port 8001
stateset-agents studio --port 8765 --open
stateset-agents auto-research --proposer smart --max-experiments 50
```

For complex runs prefer the Python API and the examples folder.

---

## Examples and docs

**Start here:**
- [`docs/WHITEPAPER.md`](docs/WHITEPAPER.md) — the v0.13.4 technical whitepaper. Anchored to a specific git commit; every claim is verifiable via Appendix C.
- [`docs/WHITEPAPER_ERRATA.md`](docs/WHITEPAPER_ERRATA.md) — corrections published after each whitepaper revision.
- [`docs/PLATFORM_TOUR.md`](docs/PLATFORM_TOUR.md) — a guided walk from `pip install` to a published v1.0 whitepaper revision (linear, journey-style).
- [`docs/COOKBOOK.md`](docs/COOKBOOK.md) — copy-paste recipes for 8 common workflows (look up what you need).
- [`notebooks/README.md`](notebooks/README.md) — a map of the **ten bundled Colab notebooks**: which to open when.
- [`benchmark_results/whitepaper_v1/`](benchmark_results/whitepaper_v1/) — first-party result artifacts including the §11.7 canonical positive result.
- [`CHANGELOG.md`](CHANGELOG.md) — what changed in each release (latest release `v1.16.1`).
- [`docs/RELEASE_EVIDENCE.md`](docs/RELEASE_EVIDENCE.md) — exact test,
  provider, GPU, cleanup, and publication claims for the current release.

Other entry points:

- **[`examples/getting_started/`](examples/getting_started/)** — **start here after `pip install`**: five small examples (stub hello, custom reward, first GSPO fine-tune, LLM-judge eval, serve via FastAPI). All target the published PyPI version; the GPU-free three smoke-test the install end-to-end. Run `make getting-started-smoke` to verify all three at once.
- `examples/finetune_gspo.py` – **unified finetune driver**: `--model <preset>` over the 20-model registry (`--list-models`), safe `--dry-run` by default, `--no-dry-run` to train
- `examples/hello_world.py` – stub mode walkthrough
- `examples/quick_start.py` – stub-backed onboarding example with training + smoke test
- `examples/complete_grpo_training.py` – end‑to‑end GRPO training
- `examples/train_with_gspo.py` – GSPO + GSPO‑token training
- `examples/train_with_trl_grpo.py` – Hugging Face TRL GRPO integration
- `examples/auto_research_quickstart.py` – autonomous experiment loop
- `examples/weight_studio_quickstart.py` – runnable 3D Weight Studio v5 workflow (edit, steer, circuit discovery, eval gate, recipe, HTML report)

Key docs:

- `docs/GETTING_STARTED_STUDIO.md` — interactive 3D Weight Studio getting-started walkthrough
- `docs/WEIGHT_STUDIO.md` — 3D Weight Studio reference manual (API, MCP tools, architecture)
- `docs/AUTO_RESEARCH_GUIDE.md`
- `docs/RL_FRAMEWORK_GUIDE.md` — canonical usage guide
- `docs/GSPO_GUIDE.md`
- `docs/OFFLINE_RL_SIM_TO_REAL_GUIDE.md`
- `docs/HPO_GUIDE.md`
- `docs/CLI_REFERENCE.md`
- `docs/ARCHITECTURE.md`

---

## Related Projects

- [stateset-nsr](https://github.com/stateset/stateset-nsr) - Neuro‑symbolic reasoning engine for explainable tools.
- [stateset-api](https://github.com/stateset/stateset-api) - Commerce/operations API that agents can drive.
- [stateset-sync-server](https://github.com/stateset/stateset-sync-server) - Multi‑tenant orchestration and integrations.
- [core](https://github.com/stateset/core) - Cosmos SDK blockchain for on‑chain commerce.
- Public API docs: https://docs.stateset.com

---

## Industry fine-tuning

Create task-specific training data for financial services, retail, travel,
healthcare, services, media, telecommunications, technology, and the public sector:

```bash
stateset-agents industry init retail ./retail-source
stateset-agents industry prepare retail ./retail-source/examples.jsonl ./retail-run
stateset-agents industry train ./retail-run --dry-run
```

The starters contain synthetic format demonstrations. Replace them with reviewed
conversations; preparation validates tool calls, groups related cases, and records
dataset hashes. Paired evaluation checks base-versus-adapter reference and tool
agreement, retains per-case regressions, and gates on independent source groups
and optional latency/cost limits. Synthetic starter data cannot pass this gate.
See [Industry fine-tuning](docs/INDUSTRY_FINETUNING.md) for training, prediction
callbacks, CLI evaluation, and the distinction from autonomous task success.

## Contributing

See `CONTRIBUTING.md`. Please run `pytest -q` and format with `black`/`isort` before opening a PR.

---

## License

Business Source License 1.1. Non‑production use permitted until **2029‑09‑03**, then transitions to Apache 2.0. See `LICENSE`.
