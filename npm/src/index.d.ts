export type MessageRole = "system" | "user" | "assistant" | "tool";

export interface Message {
  role: MessageRole;
  content?: string | Array<Record<string, unknown>> | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface MessagesRequest {
  model: string;
  messages: Message[];
  system?: string | Array<Record<string, unknown>>;
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  stop_sequences?: string[];
  stream?: boolean;
  tools?: Array<Record<string, unknown>>;
  tool_choice?: string | Record<string, unknown>;
  metadata?: Record<string, unknown>;
  response_format?: "anthropic" | "openai";
  [key: string]: unknown;
}

export interface ChatCompletionRequest {
  model: string;
  messages: Message[];
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  stream?: boolean;
  stop?: string | string[];
  tools?: Array<Record<string, unknown>>;
  tool_choice?: string | Record<string, unknown>;
  [key: string]: unknown;
}

export interface RequestOptions {
  headers?: HeadersInit;
  signal?: AbortSignal;
  timeout?: number;
}

export interface StateSetOptions {
  baseURL?: string;
  apiKey?: string;
  timeout?: number;
  fetch?: typeof fetch;
}

export class StateSetError extends Error {
  status?: number;
  requestId?: string;
  body?: unknown;
  cause?: unknown;
}

export interface TraceQueryParams {
  failed_only?: boolean;
  source?: string;
  search?: string;
  labeled_only?: boolean;
  limit?: number;
}

export interface RolloutQueryParams {
  decision?: "PROMOTE" | "HOLD_CANARY" | "ROLLBACK" | string;
  model_id?: string;
  stage?: string;
  limit?: number;
}

export interface RlControlRequest {
  action: "pause" | "resume" | "rollback";
  run_name?: string;
  reason?: string;
}

export interface RlPlanRequest {
  model?: string;
  algorithm?: "grpo" | "gspo" | "dapo" | "vapo" | "gepo" | "cispo" | "dr_cispo" | "dr_grpo";
  cloud?: "local" | "runpod" | "modal" | "k8s" | "river" | "colab" | "tinker";
  gpus?: number;
  chunked_loss_chunk_size?: number;
  live_vllm_endpoint?: string;
  [key: string]: unknown;
}

export interface SandboxPoolRequest {
  domains?: Array<
    "commerce" | "coding" | "sql" | "rest_api" | "docker_code" | "web_agent" | "client_matter"
  >;
  include_failure_pairs?: boolean;
  max_concurrency?: number;
}

export interface RlTrajectoryQueryParams {
  run_name?: string;
  domain?: string;
  failed_only?: boolean;
  limit?: number;
}

export interface RustBenchParams {
  repeats?: number;
}

export interface RolloutHealthRequest {
  logp_cur: number[][];
  logp_old: number[][];
  mask?: number[][];
  logp_ref?: number[][];
  policy_lag?: number;
  kl_estimator?: "k1" | "k2" | "k3";
  max_kl?: number;
  min_ess_ratio?: number;
  max_policy_lag?: number;
}

export type RlBenchmarkObjective =
  | "dr_cispo"
  | "cispo"
  | "dr_grpo"
  | "gspo"
  | "dapo"
  | "grpo";

export interface RlBenchmarkRequest {
  objectives?: RlBenchmarkObjective[] | string;
  rounds?: number;
  group_size?: number;
  seed?: number;
  rollout_health_guard?: boolean;
  include_poisoned_stress_test?: boolean;
  include_rust_kernel_bench?: boolean;
  rust_bench_repeats?: number;
  include_turn_credit_ablation?: boolean;
  include_opd_proof?: boolean;
  include_sdpo_branching_proof?: boolean;
  include_dynamic_replay_proof?: boolean;
  include_constrained_pareto_proof?: boolean;
  include_risk_tts_proof?: boolean;
  include_arena_promotion_proof?: boolean;
  include_preference_ensemble_proof?: boolean;
  include_prm_mismatch_proof?: boolean;
  include_async_moe_proof?: boolean;
  include_reasoning_spec_proof?: boolean;
  include_kv_multi_agent_proof?: boolean;
  include_context_lora_proof?: boolean;
  include_reward_hacking_sla_proof?: boolean;
  include_diversity_curriculum_proof?: boolean;
}

export interface TrajectoryDiversityRequest {
  trajectory_embeddings: number[][];
  trajectory_rewards?: number[];
  dup_sim_threshold?: number;
  collapse_dup_fraction?: number;
  min_effective_diversity?: number;
}

export interface CurriculumFrontierRequest {
  task_pass_rates: number[];
  task_reward_vars?: number[];
  task_attempts?: number[];
  task_staleness_rounds?: number[];
  mastery_threshold?: number;
  stuck_threshold?: number;
  min_attempts_for_retire?: number;
  exploration_floor?: number;
}

export interface RewardHackingAuditRequest {
  proxy_rewards: number[];
  response_lengths: number[];
  gold_rewards?: number[];
  repetition_ratios?: number[];
  max_length_corr?: number;
  max_goodhart_gap?: number;
  max_repetition_rate?: number;
}

export interface ToolSlaRoutingRequest {
  tool_latencies_ms: number[][];
  tool_success_flags?: number[][];
  tool_costs_usd?: number[];
  tool_reward_lifts?: number[];
  sla_p95_ms?: number;
  max_error_rate?: number;
  budget_usd_per_episode?: number;
}

export interface ContextCompactionRequest {
  turn_tokens: number[];
  turn_reward_signals?: number[];
  turn_novelty_scores?: number[];
  pinned_mask?: boolean[];
  context_budget_tokens?: number;
  recency_decay?: number;
  pin_recent_turns?: number;
  min_signal_retention?: number;
}

export interface LoraPlasticityRequest {
  singular_values: number[][];
  delta_norms?: number[];
  base_norms?: number[];
  anchor_sensitivities?: number[];
  nominal_ranks?: number[];
  rank_saturation_threshold?: number;
  max_relative_update?: number;
  max_forgetting_drift?: number;
}

export interface KvCacheScheduleRequest {
  prompt_tokens: number[];
  completion_tokens: number[];
  prefix_group_ids?: number[];
  kv_bytes_per_token?: number;
  kv_budget_gb?: number;
  warn_utilization?: number;
  critical_utilization?: number;
}

export interface MultiAgentCreditRequest {
  agent_local_rewards: number[];
  dependency_matrix?: number[][];
  team_reward?: number;
  agent_token_costs?: number[];
  dependency_prop_alpha?: number;
  team_weight?: number;
  free_rider_threshold?: number;
}

export interface ReasoningBudgetRequest {
  thinking_tokens: number[];
  answer_tokens?: number[];
  rewards?: number[];
  target_budgets?: number[];
  default_budget?: number;
  overthink_ratio_threshold?: number;
  efficiency_bonus_weight?: number;
  pass_threshold?: number;
}

export interface SpeculativeRolloutRequest {
  accepted_tokens: number[];
  proposed_tokens: number[];
  draft_step_ms?: number[];
  target_verify_ms?: number[];
  draft_kl_divs?: number[];
  target_cost_ratio?: number;
  min_acceptance_rate?: number;
  min_speedup?: number;
  max_draft_kl?: number;
}

export interface AsyncStalenessRequest {
  policy_lags: number[];
  raw_advantages: number[];
  seq_kls?: number[];
  half_life?: number;
  max_lag?: number;
  kl_decay?: number;
  min_weight?: number;
}

export interface MoERouterHealthRequest {
  router_probs: number[][];
  mask?: number[];
  top_k?: number;
  aux_loss_coef?: number;
  collapse_gini_threshold?: number;
  dead_expert_ratio?: number;
}

export interface PrmBeamRequest {
  step_scores: number[][];
  step_mask?: number[][];
  aggregation?: "product" | "min" | "geomean" | "last" | "discounted" | string;
  gamma?: number;
  prune_threshold?: number;
  top_k?: number;
}

export interface RolloutMismatchRequest {
  trainer_logps: number[][];
  rollout_logps: number[][];
  mask?: number[][];
  tis_cap?: number;
  warn_p95_gap?: number;
  critical_p95_gap?: number;
  min_tis_ess_ratio?: number;
  include_weights?: boolean;
}

export interface PreferenceLossesRequest {
  chosen_logps: number[];
  rejected_logps: number[];
  ref_chosen_logps?: number[];
  ref_rejected_logps?: number[];
  chosen_lengths?: number[];
  rejected_lengths?: number[];
  method?: "dpo" | "simpo" | "orpo" | "ipo" | string;
  beta?: number;
  gamma?: number;
  label_smoothing?: number;
}

export interface VerifierEnsembleRequest {
  judge_scores: number[][];
  judge_names?: string[];
  judge_reliabilities?: number[];
  abstention_std_threshold?: number;
  auto_calibrate?: boolean;
  pass_threshold?: number;
}

export interface ArenaMatchInput {
  model_a: string;
  model_b: string;
  winner?: "a" | "b" | "tie" | string;
  weight?: number;
}

export interface ArenaRatingsRequest {
  model_ids: string[];
  matches: ArenaMatchInput[];
  init_elo?: number;
  max_iters?: number;
  prior?: number;
}

export interface PromotionGateRequest {
  candidate_scores: number[];
  baseline_scores: number[];
  num_resamples?: number;
  alpha?: number;
  min_lift?: number;
  max_regression_rate?: number;
  severe_regression_threshold?: number;
  seed?: number;
}

export interface CvarAdvantagesRequest {
  rewards: number[];
  group_sizes?: number[];
  alpha?: number;
  risk_weight?: number;
  normalize_std?: boolean;
}

export interface TestTimeScalingRequest {
  candidate_scores: number[][] | number[];
  verifier_labels: number[][] | number[];
  ns?: number[];
  num_bins?: number;
}

export interface ConstraintSpecInput {
  name: string;
  cost_limit?: number;
  init_lambda?: number;
  dual_lr?: number;
  max_lambda?: number;
}

export interface ConstrainedStepRequest {
  specs: ConstraintSpecInput[];
  task_rewards: number[];
  constraint_costs: Array<Record<string, number>> | number[][];
  update_duals?: boolean;
}

export interface ParetoFrontierRequest {
  candidates: Array<Record<string, unknown>>;
  objective_keys: string[];
  weights?: number[];
  id_key?: string;
}

export interface OverlongShapingRequest {
  base_rewards: number[];
  response_lengths: number[];
  max_length?: number;
  cache_length?: number;
  max_penalty?: number;
}

export interface EntropyHealthRequest {
  token_entropies: number[][] | number[];
  logp_cur: number[][] | number[];
  logp_old: number[][] | number[];
  advantages: number[][] | number[];
  mask?: number[][] | number[];
  clip_low?: number;
  clip_high?: number;
  entropy_floor?: number;
  entropy_ceiling?: number;
  max_clip_high_pos_frac?: number;
}

export interface PassAtKRequest {
  total_samples: number[];
  correct_samples: number[];
  ks?: number[];
}

export interface SelectForkPointsRequest {
  token_uncertainties: number[][] | number[];
  turn_spans: Array<Array<[number, number]>>;
  mask?: number[][] | number[];
  max_forks_per_episode?: number;
  min_uncertainty?: number;
}

export interface OpdPreviewRequest {
  student_logprobs: number[][] | number[];
  teacher_logprobs: number[][] | number[];
  mask?: number[][] | number[];
  rl_advantages?: number[][] | number[];
  opd_coef?: number;
  rl_coef?: number;
  adv_clip?: number;
  center_per_token?: boolean;
}

export interface TreeRolloutNodeInput {
  parent_id: number;
  reward: number;
  is_leaf?: boolean;
}

export interface TreeCreditAuditRequest {
  nodes: TreeRolloutNodeInput[];
  gamma?: number;
  normalize_std?: boolean;
  leave_one_out?: boolean;
}

export interface TurnCreditEpisode {
  terminal_reward: number;
  turn_process_rewards: number[];
  turn_state_hashes?: Array<number | string>;
}

export interface TurnCreditAuditRequest {
  episodes: TurnCreditEpisode[];
  episode_weight?: number;
  step_weight?: number;
  gamma?: number;
  normalize_std?: boolean;
  turn_spans?: Array<Array<[number, number]>>;
  seq_len?: number;
}

export class WeightStudioClient {
  constructor(client: StateSet);
  listModels<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  autoHeal<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  runRedTeam<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  runTournament<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  runCanaryGate<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  runAutopilot<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  loadLoraAdapter<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  compareLiveEndpoints<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  ingestTrace<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  tracesSummary<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  auditRewardCalibration<T = Record<string, unknown>>(body?: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  healFromLiveTraces<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  queryTraces<T = Record<string, unknown>>(params?: TraceQueryParams, options?: RequestOptions): Promise<T>;
  queryRollouts<T = Record<string, unknown>>(params?: RolloutQueryParams, options?: RequestOptions): Promise<T>;
  storeStats<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  getRlTelemetry<T = Record<string, unknown>>(params?: { limit?: number; run_name?: string }, options?: RequestOptions): Promise<T>;
  postRlTelemetry<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  controlRlRun<T = Record<string, unknown>>(body: RlControlRequest, options?: RequestOptions): Promise<T>;
  planRlRun<T = Record<string, unknown>>(body?: RlPlanRequest, options?: RequestOptions): Promise<T>;
  runSandboxPool<T = Record<string, unknown>>(body?: SandboxPoolRequest, options?: RequestOptions): Promise<T>;
  recordRlTrajectory<T = Record<string, unknown>>(body: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  queryRlTrajectories<T = Record<string, unknown>>(params?: RlTrajectoryQueryParams, options?: RequestOptions): Promise<T>;
  compileSandbox<T = Record<string, unknown>>(
    body?: {
      traces?: Array<Record<string, unknown>>;
      demo?: boolean;
      output_subdir?: string;
      min_separation?: number;
      max_steps?: number;
      require_canary_pass?: boolean;
    },
    options?: RequestOptions,
  ): Promise<T>;
  getCompiledSandbox<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  rustBench<T = Record<string, unknown>>(params?: RustBenchParams, options?: RequestOptions): Promise<T>;
  assessRolloutHealth<T = Record<string, unknown>>(
    body: RolloutHealthRequest,
    options?: RequestOptions,
  ): Promise<T>;
  getRlBenchmark<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  runRlBenchmark<T = Record<string, unknown>>(
    body?: RlBenchmarkRequest,
    options?: RequestOptions,
  ): Promise<T>;
  auditTurnCredit<T = Record<string, unknown>>(
    body: TurnCreditAuditRequest,
    options?: RequestOptions,
  ): Promise<T>;
  previewOpdDistillation<T = Record<string, unknown>>(
    body: OpdPreviewRequest,
    options?: RequestOptions,
  ): Promise<T>;
  auditTreeCredit<T = Record<string, unknown>>(
    body: TreeCreditAuditRequest,
    options?: RequestOptions,
  ): Promise<T>;
  computePassAtK<T = Record<string, unknown>>(
    body: PassAtKRequest,
    options?: RequestOptions,
  ): Promise<T>;
  selectForkPoints<T = Record<string, unknown>>(
    body: SelectForkPointsRequest,
    options?: RequestOptions,
  ): Promise<T>;
  shapeOverlongRewards<T = Record<string, unknown>>(
    body: OverlongShapingRequest,
    options?: RequestOptions,
  ): Promise<T>;
  assessEntropyHealth<T = Record<string, unknown>>(
    body: EntropyHealthRequest,
    options?: RequestOptions,
  ): Promise<T>;
  evaluateConstrainedStep<T = Record<string, unknown>>(
    body: ConstrainedStepRequest,
    options?: RequestOptions,
  ): Promise<T>;
  rankParetoFrontier<T = Record<string, unknown>>(
    body: ParetoFrontierRequest,
    options?: RequestOptions,
  ): Promise<T>;
  computeCvarAdvantages<T = Record<string, unknown>>(
    body: CvarAdvantagesRequest,
    options?: RequestOptions,
  ): Promise<T>;
  evaluateTestTimeScaling<T = Record<string, unknown>>(
    body: TestTimeScalingRequest,
    options?: RequestOptions,
  ): Promise<T>;
  computeArenaRatings<T = Record<string, unknown>>(
    body: ArenaRatingsRequest,
    options?: RequestOptions,
  ): Promise<T>;
  evaluatePromotionGate<T = Record<string, unknown>>(
    body: PromotionGateRequest,
    options?: RequestOptions,
  ): Promise<T>;
  computePreferenceLosses<T = Record<string, unknown>>(
    body: PreferenceLossesRequest,
    options?: RequestOptions,
  ): Promise<T>;
  aggregateVerifierEnsemble<T = Record<string, unknown>>(
    body: VerifierEnsembleRequest,
    options?: RequestOptions,
  ): Promise<T>;
  scorePrmBeam<T = Record<string, unknown>>(
    body: PrmBeamRequest,
    options?: RequestOptions,
  ): Promise<T>;
  assessRolloutMismatch<T = Record<string, unknown>>(
    body: RolloutMismatchRequest,
    options?: RequestOptions,
  ): Promise<T>;
  computeAsyncStaleness<T = Record<string, unknown>>(
    body: AsyncStalenessRequest,
    options?: RequestOptions,
  ): Promise<T>;
  assessMoERouterHealth<T = Record<string, unknown>>(
    body: MoERouterHealthRequest,
    options?: RequestOptions,
  ): Promise<T>;
  evaluateReasoningBudget<T = Record<string, unknown>>(
    body: ReasoningBudgetRequest,
    options?: RequestOptions,
  ): Promise<T>;
  assessSpeculativeRollout<T = Record<string, unknown>>(
    body: SpeculativeRolloutRequest,
    options?: RequestOptions,
  ): Promise<T>;
  scheduleKvCacheRollouts<T = Record<string, unknown>>(
    body: KvCacheScheduleRequest,
    options?: RequestOptions,
  ): Promise<T>;
  attributeMultiAgentCredit<T = Record<string, unknown>>(
    body: MultiAgentCreditRequest,
    options?: RequestOptions,
  ): Promise<T>;
  planContextCompaction<T = Record<string, unknown>>(
    body: ContextCompactionRequest,
    options?: RequestOptions,
  ): Promise<T>;
  auditLoraPlasticity<T = Record<string, unknown>>(
    body: LoraPlasticityRequest,
    options?: RequestOptions,
  ): Promise<T>;
  auditRewardHacking<T = Record<string, unknown>>(
    body: RewardHackingAuditRequest,
    options?: RequestOptions,
  ): Promise<T>;
  routeToolSlaBudget<T = Record<string, unknown>>(
    body: ToolSlaRoutingRequest,
    options?: RequestOptions,
  ): Promise<T>;
  auditTrajectoryDiversity<T = Record<string, unknown>>(
    body: TrajectoryDiversityRequest,
    options?: RequestOptions,
  ): Promise<T>;
  scheduleCurriculumFrontier<T = Record<string, unknown>>(
    body: CurriculumFrontierRequest,
    options?: RequestOptions,
  ): Promise<T>;
}

export class McpHttpClient {
  constructor(client: StateSet, path?: string);
  rpc<T = Record<string, unknown>>(method: string, params?: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  initialize<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  listTools<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  callTool<T = Record<string, unknown>>(name: string, args?: Record<string, unknown>, options?: RequestOptions): Promise<T>;
  listResources<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  readResource<T = Record<string, unknown>>(uri: string, options?: RequestOptions): Promise<T>;
}

export class StateSet {
  constructor(options?: StateSetOptions);
  readonly baseURL: string;
  readonly apiKey?: string;
  readonly timeout: number;

  readonly messages: {
    create<T = Record<string, unknown>>(body: MessagesRequest, options?: RequestOptions): Promise<T>;
    stream<T = Record<string, unknown>>(body: MessagesRequest, options?: RequestOptions): AsyncGenerator<T>;
  };
  readonly chat: {
    completions: {
      create<T = Record<string, unknown>>(body: ChatCompletionRequest, options?: RequestOptions): Promise<T>;
      stream<T = Record<string, unknown>>(body: ChatCompletionRequest, options?: RequestOptions): AsyncGenerator<T>;
    };
  };
  readonly models: {
    list<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
  };
  readonly studio: WeightStudioClient;
  readonly mcp: McpHttpClient;

  request<T = unknown>(path: string, options?: RequestOptions & { method?: string; body?: unknown }): Promise<T>;
  stream<T = Record<string, unknown>>(path: string, options?: RequestOptions & { body?: unknown }): AsyncGenerator<T>;
  health<T = Record<string, unknown>>(options?: RequestOptions): Promise<T>;
}

export default StateSet;
