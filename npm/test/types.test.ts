import StateSet, {
  type ChatCompletionRequest,
  type MessagesRequest,
  StateSetError,
} from "@stateset/agents";

const client = new StateSet({
  baseURL: "https://agents.example.com",
  apiKey: "test-key",
  timeout: 1_000,
});

const message: MessagesRequest = {
  model: "Qwen/Qwen3.8-27B",
  messages: [{ role: "user", content: "hello" }],
};

const completion: ChatCompletionRequest = {
  model: "Qwen/Qwen3.8-27B",
  messages: [{ role: "user", content: "hello" }],
};

void client.messages.create(message);
void client.messages.stream(message);
void client.chat.completions.create(completion);
void client.chat.completions.stream(completion);
void client.models.list();
void client.health();
void client.studio.listModels();
void client.studio.runAutopilot({ model_id: "preset:deepseek-r1-1.5b" });
void client.studio.queryTraces({ failed_only: true, limit: 20 });
void client.studio.queryRollouts({ decision: "PROMOTE" });
void client.studio.getRlTelemetry({ limit: 40 });
void client.studio.postRlTelemetry({ step: 1, reward: 0.85 });
void client.studio.controlRlRun({ action: "rollback", reason: "hacking guard" });
void client.studio.planRlRun({ model: "Qwen/Qwen3-8B", algorithm: "gspo", cloud: "modal" });
void client.studio.runSandboxPool({ domains: ["commerce", "coding", "sql"] });
void client.studio.recordRlTrajectory({ trajectory_id: "t1", domain: "sql", verified: true });
void client.studio.queryRlTrajectories({ domain: "sql", failed_only: false, limit: 10 });
void client.studio.compileSandbox({ demo: true, min_separation: 0.25 });
void client.studio.getCompiledSandbox();
void client.studio.rustBench({ repeats: 2 });
void client.studio.assessRolloutHealth({
  logp_cur: [[-1.05, -0.82]],
  logp_old: [[-1.0, -0.8]],
  kl_estimator: "k3",
  policy_lag: 0,
});
void client.studio.getRlBenchmark();
void client.studio.runRlBenchmark({
  objectives: ["dr_cispo", "gspo", "dapo", "grpo"],
  rounds: 2,
  group_size: 4,
  include_turn_credit_ablation: true,
  include_constrained_pareto_proof: true,
  include_risk_tts_proof: true,
  include_arena_promotion_proof: true,
});
void client.studio.auditTurnCredit({
  episodes: [
    { terminal_reward: 0.25, turn_process_rewards: [0.3, -0.1], turn_state_hashes: [1001, 2001] },
    { terminal_reward: 0.5, turn_process_rewards: [-0.25, 0.15], turn_state_hashes: [1001, 2002] },
  ],
  episode_weight: 0.5,
  step_weight: 1.0,
  gamma: 0.9,
  turn_spans: [[[1, 3], [4, 6]], [[1, 3], [4, 6]]],
  seq_len: 8,
});
void client.studio.previewOpdDistillation({
  student_logprobs: [[-2.0, -1.0]],
  teacher_logprobs: [[-1.0, -1.0]],
  mask: [[1, 1]],
  rl_advantages: [[0.5, -0.2]],
  opd_coef: 0.5,
});
void client.studio.auditTreeCredit({
  nodes: [
    { parent_id: -1, reward: 0, is_leaf: false },
    { parent_id: 0, reward: 1.0, is_leaf: true },
    { parent_id: 0, reward: 0.2, is_leaf: true },
  ],
  gamma: 1.0,
  leave_one_out: true,
});
void client.studio.computePassAtK({
  total_samples: [8, 8],
  correct_samples: [4, 2],
  ks: [1, 2, 4],
});
void client.studio.selectForkPoints({
  token_uncertainties: [[0.1, 0.2, 1.9, 2.1, 0.2]],
  turn_spans: [[[0, 2], [2, 4], [4, 5]]],
  max_forks_per_episode: 1,
  min_uncertainty: 0.8,
});
void client.studio.shapeOverlongRewards({
  base_rewards: [1.0, 1.0],
  response_lengths: [80, 95],
  max_length: 100,
  cache_length: 20,
  max_penalty: 1.0,
});
void client.studio.assessEntropyHealth({
  token_entropies: [[0.5, 0.6]],
  logp_cur: [[-1.0, -1.0]],
  logp_old: [[-1.0, -1.0]],
  advantages: [[1.0, -1.0]],
  clip_high: 0.28,
});
void client.studio.evaluateConstrainedStep({
  specs: [{ name: "policy_violation", cost_limit: 0.1, dual_lr: 0.4 }],
  task_rewards: [0.8, 0.95],
  constraint_costs: [{ policy_violation: 0.0 }, { policy_violation: 0.8 }],
  update_duals: true,
});
void client.studio.rankParetoFrontier({
  candidates: [
    { id: "safe", reward: 0.8, safety: 0.95 },
    { id: "dom", reward: 0.7, safety: 0.8 },
  ],
  objective_keys: ["reward", "safety"],
  weights: [0.5, 0.5],
});
void client.studio.computeCvarAdvantages({
  rewards: [1.0, 1.0, 1.0, -1.0],
  group_sizes: [4],
  alpha: 0.25,
  risk_weight: 0.5,
});
void client.studio.evaluateTestTimeScaling({
  candidate_scores: [[0.1, 0.2, 0.85, 0.95]],
  verifier_labels: [[0.0, 0.0, 1.0, 1.0]],
  ns: [1, 2, 4],
  num_bins: 5,
});
void client.studio.computeArenaRatings({
  model_ids: ["champ", "base"],
  matches: [{ model_a: "champ", model_b: "base", winner: "a", weight: 12 }],
});
void client.studio.evaluatePromotionGate({
  candidate_scores: [0.8, 0.82, 0.79, 0.81],
  baseline_scores: [0.55, 0.58, 0.52, 0.56],
  num_resamples: 500,
});
void client.studio.computePreferenceLosses({
  chosen_logps: [-10.0, -8.5],
  rejected_logps: [-18.0, -16.0],
  chosen_lengths: [20, 20],
  rejected_lengths: [20, 20],
  method: "simpo",
  beta: 2.0,
  gamma: 0.5,
});
void client.studio.aggregateVerifierEnsemble({
  judge_scores: [
    [0.95, 0.92, 0.05],
    [0.1, 0.12, 0.92],
  ],
  judge_names: ["rubric", "sandbox", "adversarial"],
  auto_calibrate: true,
});
void client.studio.scorePrmBeam({
  step_scores: [
    [0.95, 0.94, 0.92],
    [0.9, 0.15, 0.85],
  ],
  aggregation: "product",
  prune_threshold: 0.25,
  top_k: 2,
});
void client.studio.assessRolloutMismatch({
  trainer_logps: [[-1.0, -1.2, -0.9]],
  rollout_logps: [[-1.01, -1.19, -0.91]],
  tis_cap: 2.0,
  warn_p95_gap: 0.08,
  include_weights: true,
});
void client.studio.computeAsyncStaleness({
  policy_lags: [0, 1, 2, 6],
  raw_advantages: [1.0, -1.0, 0.8, -0.8],
  half_life: 2.0,
  max_lag: 4.0,
});
void client.studio.assessMoERouterHealth({
  router_probs: [
    [0.7, 0.1, 0.1, 0.1],
    [0.1, 0.7, 0.1, 0.1],
  ],
  top_k: 1,
  aux_loss_coef: 0.01,
});
void client.studio.evaluateReasoningBudget({
  thinking_tokens: [320, 440, 2100],
  rewards: [1.0, 1.0, 0.0],
  default_budget: 1024,
});
void client.studio.assessSpeculativeRollout({
  accepted_tokens: [4, 3, 4],
  proposed_tokens: [4, 4, 4],
  target_cost_ratio: 4.0,
});
void client.studio.scheduleKvCacheRollouts({
  prompt_tokens: [8192, 8192],
  completion_tokens: [1024, 1024],
  prefix_group_ids: [1, 1],
  kv_budget_gb: 4.0,
});
void client.studio.attributeMultiAgentCredit({
  agent_local_rewards: [0.8, 0.85],
  team_reward: 1.0,
});
void client.mcp.listTools();
void client.mcp.callTool("studio_list_models", {});
void client.mcp.readResource("stateset://studio/traces");

const error: StateSetError = new StateSetError("test");
void error.status;
