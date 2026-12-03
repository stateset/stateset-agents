# `@stateset/agents`

Typed, dependency-free Node.js / TypeScript client for the StateSet Agents API,
**3D Weight Studio & Live RL Cockpit**, and **Streamable HTTP MCP** control plane.

```bash
npm install @stateset/agents
```

## Inference (Messages & OpenAI-Compatible Chat)

```js
import { StateSet } from "@stateset/agents";

const stateset = new StateSet({
  baseURL: "https://agents.example.com",
  apiKey: process.env.STATESET_API_KEY,
});

// Anthropic-style Messages API
const response = await stateset.messages.create({
  model: "Qwen/Qwen3.8-27B",
  messages: [{ role: "user", content: "Where is order 77701?" }],
  max_tokens: 200,
});
console.log(response.content);

// OpenAI-compatible Chat Completions
const completion = await stateset.chat.completions.create({
  model: "Qwen/Qwen3.8-27B",
  messages: [{ role: "user", content: "Hello" }],
});

// Server-Sent Events streaming
for await (const event of stateset.chat.completions.stream({
  model: "Qwen/Qwen3.8-27B",
  messages: [{ role: "user", content: "Hello" }],
})) {
  process.stdout.write(event.choices?.[0]?.delta?.content ?? "");
}
```

## 3D Weight Studio, Live RL Cockpit v1.2 & 7-Domain Verifiable Sandboxes

Connect to a running `stateset-agents studio --port 8765` instance via `stateset.studio`:

```js
const studio = new StateSet({ baseURL: "http://127.0.0.1:8765" });

// Plan a reproducible Open-Weight RL run (local, Modal, RunPod, K8s, or River AI)
const plan = await studio.studio.planRlRun({
  model: "Qwen/Qwen3.6-35B-A3B-FP8",
  algorithm: "dr_cispo",
  cloud: "river",
});

// Run concurrent verifiable enterprise RL sandboxes (all 7 domains)
const pool = await studio.studio.runSandboxPool({
  domains: ["commerce", "coding", "sql", "rest_api", "docker_code", "web_agent", "client_matter"],
});

// Compile production traces into binary rubrics + canary separation proofs
const compiled = await studio.studio.compileSandbox({ demo: true });

// Benchmark Rust stateset_rl_core v0.12.0 kernels (26 kernels), assess Kish ESS/KL rollout health,
// apply disaggregated async policy-lag staleness decay & audit MoE expert router collapse,
// score multi-step PRM beams with early pruning & audit FP8/MXFP4 rollout-vs-BF16 trainer mismatch,
// run DPO/SimPO/ORPO/IPO preference alignment & Verifier Ensemble meta-judges, Bradley-Terry Elo arena
// ratings & paired bootstrap promotion gating, CVaR tail-safe advantages & Best-of-N test-time scaling,
// Primal-Dual Lagrangian SLA steps & Pareto frontier selection, DAPO overlong/entropy watchdog,
// GiGPO/TreeRPO/pass@k, OPD & compare RL objectives
const rustBench = await studio.studio.rustBench({ repeats: 2 });
const health = await studio.studio.assessRolloutHealth({
  logp_cur: [[-1.05, -0.82, -1.21, -0.94]],
  logp_old: [[-1.0, -0.8, -1.15, -0.9]],
  kl_estimator: "k3",
});
const credit = await studio.studio.auditTurnCredit({
  episodes: [
    { terminal_reward: 0.25, turn_process_rewards: [0.3, -0.1], turn_state_hashes: [1001, 2001] },
    { terminal_reward: 0.5, turn_process_rewards: [-0.25, 0.15], turn_state_hashes: [1001, 2002] },
  ],
  episode_weight: 0.5,
  step_weight: 1.0,
});
const opd = await studio.studio.previewOpdDistillation({
  student_logprobs: [[-2.0, -1.0]],
  teacher_logprobs: [[-1.0, -1.0]],
  opd_coef: 0.5,
});
const tree = await studio.studio.auditTreeCredit({
  nodes: [
    { parent_id: -1, reward: 0, is_leaf: false },
    { parent_id: 0, reward: 1.0, is_leaf: true },
    { parent_id: 0, reward: 0.2, is_leaf: true },
  ],
});
const passK = await studio.studio.computePassAtK({
  total_samples: [8, 8],
  correct_samples: [4, 2],
  ks: [1, 2, 4, 8],
});
const forks = await studio.studio.selectForkPoints({
  token_uncertainties: [[0.1, 0.2, 1.9, 2.1, 0.2]],
  turn_spans: [[[0, 2], [2, 4], [4, 5]]],
  max_forks_per_episode: 1,
  min_uncertainty: 0.8,
});
const shaped = await studio.studio.shapeOverlongRewards({
  base_rewards: [1.0, 1.0, 1.0],
  response_lengths: [80, 90, 120],
  max_length: 100,
  cache_length: 20,
  max_penalty: 1.0,
});
const entropy = await studio.studio.assessEntropyHealth({
  token_entropies: [[0.65, 0.72, 0.58, 0.61]],
  logp_cur: [[-1.0, -1.0, -1.0, -1.0]],
  logp_old: [[-1.0, -1.0, -1.0, -1.0]],
  advantages: [[1.0, -1.0, 1.0, -1.0]],
});
const constrained = await studio.studio.evaluateConstrainedStep({
  specs: [{ name: "policy_violation", cost_limit: 0.1, init_lambda: 0.5, dual_lr: 0.4 }],
  task_rewards: [0.8, 0.95],
  constraint_costs: [{ policy_violation: 0.0 }, { policy_violation: 0.8 }],
});
const pareto = await studio.studio.rankParetoFrontier({
  candidates: [
    { id: "ckpt_balanced", reward: 0.88, safety: 0.94 },
    { id: "ckpt_dominated", reward: 0.72, safety: 0.75 },
  ],
  objective_keys: ["reward", "safety"],
});
const cvar = await studio.studio.computeCvarAdvantages({
  rewards: [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45],
  group_sizes: [4, 4],
  alpha: 0.25,
  risk_weight: 0.5,
});
const tts = await studio.studio.evaluateTestTimeScaling({
  candidate_scores: [[0.1, 0.2, 0.85, 0.95]],
  verifier_labels: [[0.0, 0.0, 1.0, 1.0]],
  ns: [1, 2, 4],
});
const arena = await studio.studio.computeArenaRatings({
  model_ids: ["ckpt_rl_champ", "ckpt_base"],
  matches: [{ model_a: "ckpt_rl_champ", model_b: "ckpt_base", winner: "a", weight: 16 }],
});
const gate = await studio.studio.evaluatePromotionGate({
  candidate_scores: [0.78, 0.82, 0.75, 0.80],
  baseline_scores: [0.52, 0.55, 0.50, 0.53],
});
const pref = await studio.studio.computePreferenceLosses({
  chosen_logps: [-10.0, -8.5],
  rejected_logps: [-18.0, -16.0],
  chosen_lengths: [20, 20],
  rejected_lengths: [20, 20],
  method: "simpo",
  beta: 2.0,
  gamma: 0.5,
});
const ensemble = await studio.studio.aggregateVerifierEnsemble({
  judge_scores: [
    [0.95, 0.92, 0.05],
    [0.1, 0.12, 0.92],
  ],
  judge_names: ["rubric", "sandbox", "adversarial"],
  auto_calibrate: true,
});
const prmBeam = await studio.studio.scorePrmBeam({
  step_scores: [
    [0.95, 0.94, 0.92, 0.96],
    [0.9, 0.15, 0.85, 0.8],
  ],
  aggregation: "product",
  prune_threshold: 0.25,
});
const mismatch = await studio.studio.assessRolloutMismatch({
  trainer_logps: [[-1.0, -1.2, -0.9]],
  rollout_logps: [[-1.01, -1.19, -0.91]],
  tis_cap: 2.0,
  warn_p95_gap: 0.08,
});
const staleness = await studio.studio.computeAsyncStaleness({
  policy_lags: [0, 1, 2, 6],
  raw_advantages: [1.0, -1.0, 0.8, -0.8],
  half_life: 2.0,
  max_lag: 4.0,
});
const moeHealth = await studio.studio.assessMoERouterHealth({
  router_probs: [
    [0.7, 0.1, 0.1, 0.1],
    [0.1, 0.7, 0.1, 0.1],
  ],
  top_k: 1,
  aux_loss_coef: 0.01,
});
const budgetAudit = await studio.studio.evaluateReasoningBudget({
  thinking_tokens: [320, 440, 2100],
  rewards: [1.0, 1.0, 0.0],
  default_budget: 1024,
});
const specGate = await studio.studio.assessSpeculativeRollout({
  accepted_tokens: [4, 3, 4],
  proposed_tokens: [4, 4, 4],
  target_cost_ratio: 4.0,
});
const kvSchedule = await studio.studio.scheduleKvCacheRollouts({
  prompt_tokens: [8192, 8192, 8192, 8192],
  completion_tokens: [1024, 1024, 1024, 1024],
  prefix_group_ids: [1, 1, 1, 1],
  kv_budget_gb: 4.0,
});
const multiAgent = await studio.studio.attributeMultiAgentCredit({
  agent_local_rewards: [0.8, 0.85, 0.82, 0.8],
  team_reward: 1.0,
});
const compaction = await studio.studio.planContextCompaction({
  turn_tokens: [600, 1400, 1300, 500, 400, 400],
  turn_reward_signals: [0.2, 0.0, 0.0, 1.0, 0.5, 0.8],
  context_budget_tokens: 2500,
});
const loraAudit = await studio.studio.auditLoraPlasticity({
  singular_values: [[1.0, 0.45, 0.1, 0.05], [0.95, 0.4, 0.12, 0.04]],
  base_norms: [28.0, 28.0],
});
const hackingAudit = await studio.studio.auditRewardHacking({
  proxy_rewards: [0.92, 0.85, 0.4, 0.88],
  response_lengths: [120, 140, 220, 110],
});
const toolSla = await studio.studio.routeToolSlaBudget({
  tool_latencies_ms: [[120, 140, 130], [200, 220, 210]],
  sla_p95_ms: 1500,
});
const divAudit = await studio.studio.auditTrajectoryDiversity({
  trajectory_embeddings: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  trajectory_rewards: [0.9, 0.7, 0.5],
});
const curriculum = await studio.studio.scheduleCurriculumFrontier({
  task_pass_rates: [0.5, 0.95, 0.02],
  task_attempts: [6, 8, 8],
});
const scorecard = await studio.studio.runRlBenchmark({
  objectives: ["dr_cispo", "gspo", "dapo", "grpo"],
  rounds: 2,
  group_size: 4,
  include_turn_credit_ablation: true,
  include_opd_proof: true,
  include_sdpo_branching_proof: true,
  include_dynamic_replay_proof: true,
  include_constrained_pareto_proof: true,
  include_risk_tts_proof: true,
  include_arena_promotion_proof: true,
  include_preference_ensemble_proof: true,
  include_prm_mismatch_proof: true,
  include_async_moe_proof: true,
  include_reasoning_spec_proof: true,
  include_kv_multi_agent_proof: true,
  include_context_lora_proof: true,
  include_reward_hacking_sla_proof: true,
  include_diversity_curriculum_proof: true,
});

// Inspect RL telemetry, query SQLite WAL ledger, and send live Pause/Rollback controls
const telemetry = await studio.studio.getRlTelemetry({ limit: 40 });
const trajectories = await studio.studio.queryRlTrajectories({ limit: 20 });
await studio.studio.controlRlRun({ action: "pause", reason: "Inspect entropy dip" });

// Autonomous Auto-Heal, Red-Team Immunization, Canary Gate & OTLP Trace Calibration
const traces = await studio.studio.queryTraces({ failed_only: true, limit: 25 });
const calibration = await studio.studio.auditRewardCalibration();
```

## Streamable HTTP MCP Client

Invoke any of StateSet's 65 canonical annotated Weight Studio MCP tools and 8 live `stateset://studio/*` resources over HTTP JSON-RPC via `stateset.mcp`:

```js
await studio.mcp.initialize();
const { tools } = await studio.mcp.listTools();
const result = await studio.mcp.callTool("studio_rl_benchmark", {
  objectives: ["dr_cispo", "gspo", "dapo", "grpo"],
  rounds: 1,
  group_size: 2,
});
const snapshot = await studio.mcp.readResource("stateset://studio/models");
```

Requires Node.js 18 or newer. Pass a custom `fetch` implementation to the
constructor for compatible runtimes, testing, proxies, or instrumentation.
