import assert from "node:assert/strict";
import test from "node:test";

import { StateSet, StateSetError } from "../src/index.js";

function jsonResponse(body, init = {}) {
  return new Response(JSON.stringify(body), {
    ...init,
    status: 200,
    headers: { "content-type": "application/json", ...(init.headers || {}) },
    ...(init.status === undefined ? {} : { status: init.status }),
  });
}

test("messages.create sends auth and JSON to the stable endpoint", async () => {
  let captured;
  const client = new StateSet({
    baseURL: "https://agents.example.com/",
    apiKey: "secret",
    fetch: async (url, init) => {
      captured = { url, init };
      return jsonResponse({ id: "msg_1", content: [] });
    },
  });

  const result = await client.messages.create({
    model: "test-model",
    messages: [{ role: "user", content: "hello" }],
  });

  assert.equal(captured.url, "https://agents.example.com/v1/messages");
  assert.equal(captured.init.method, "POST");
  assert.equal(captured.init.headers.get("authorization"), "Bearer secret");
  assert.equal(JSON.parse(captured.init.body).model, "test-model");
  assert.equal(result.id, "msg_1");
});

test("chat.completions.create and models.list use OpenAI-compatible paths", async () => {
  const paths = [];
  const client = new StateSet({
    fetch: async (url) => {
      paths.push(new URL(url).pathname);
      return jsonResponse({ data: [] });
    },
  });

  await client.chat.completions.create({ model: "m", messages: [] });
  await client.models.list();
  assert.deepEqual(paths, ["/v1/chat/completions", "/v1/models"]);
});

test("non-2xx responses preserve status, request id, and response body", async () => {
  const client = new StateSet({
    fetch: async () => jsonResponse(
      { detail: "model unavailable" },
      { status: 503, headers: { "x-request-id": "req_123" } },
    ),
  });

  await assert.rejects(
    () => client.models.list(),
    (error) => {
      assert.ok(error instanceof StateSetError);
      assert.equal(error.message, "model unavailable");
      assert.equal(error.status, 503);
      assert.equal(error.requestId, "req_123");
      assert.deepEqual(error.body, { detail: "model unavailable" });
      return true;
    },
  );
});

test("stream decodes SSE JSON and ignores the done marker", async () => {
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('data: {"delta":"hel"}\n\n'));
      controller.enqueue(encoder.encode('data: {"delta":"lo"}\n\ndata: [DONE]\n\n'));
      controller.close();
    },
  });
  const client = new StateSet({
    fetch: async (_url, init) => {
      assert.equal(JSON.parse(init.body).stream, true);
      return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
    },
  });

  const events = [];
  for await (const event of client.messages.stream({ model: "m", messages: [] })) {
    events.push(event);
  }
  assert.deepEqual(events, [{ delta: "hel" }, { delta: "lo" }]);
});

test("constructor rejects non-HTTP base URLs", () => {
  assert.throws(() => new StateSet({ baseURL: "file:///tmp/socket" }), /http/);
});

test("an already-aborted caller signal reaches fetch", async () => {
  const controller = new AbortController();
  controller.abort("cancelled");
  const client = new StateSet({
    fetch: async (_url, init) => {
      assert.equal(init.signal.aborted, true);
      throw new DOMException("aborted", "AbortError");
    },
  });

  await assert.rejects(
    () => client.health({ signal: controller.signal }),
    (error) => error instanceof StateSetError && error.message === "StateSet API request failed",
  );
});

test("request timeout produces a structured timeout error", async () => {
  const client = new StateSet({
    timeout: 5,
    fetch: async (_url, init) =>
      new Promise((_resolve, reject) => {
        init.signal.addEventListener(
          "abort",
          () => reject(new DOMException("aborted", "AbortError")),
          { once: true },
        );
      }),
  });

  await assert.rejects(
    () => client.health(),
    (error) =>
      error instanceof StateSetError &&
      error.message === "StateSet API request timed out after 5ms",
  );
});

test("studio client calls Weight Studio & SQLite store endpoints", async () => {
  const calls = [];
  const client = new StateSet({
    baseURL: "http://127.0.0.1:8765",
    apiKey: "studio-rw-token",
    fetch: async (url, init) => {
      calls.push({ url, method: init.method, auth: init.headers.get("authorization") });
      return jsonResponse({ ok: true });
    },
  });

  await client.studio.listModels();
  await client.studio.runAutopilot({ model_id: "preset:deepseek-r1-1.5b" });
  await client.studio.ingestTrace({ payload: { prompt: "hi", response: "hello" } });
  await client.studio.queryTraces({ failed_only: true, source: "otlp", limit: 10 });
  await client.studio.queryRollouts({ decision: "PROMOTE", limit: 5 });

  assert.equal(calls.length, 5);
  assert.equal(calls[0].url, "http://127.0.0.1:8765/api/weight-studio/models");
  assert.equal(calls[1].url, "http://127.0.0.1:8765/api/weight-studio/autopilot/run");
  assert.equal(calls[2].url, "http://127.0.0.1:8765/api/weight-studio/traces/ingest");
  assert.equal(
    calls[3].url,
    "http://127.0.0.1:8765/api/weight-studio/store/traces?failed_only=true&source=otlp&limit=10",
  );
  assert.equal(
    calls[4].url,
    "http://127.0.0.1:8765/api/weight-studio/store/rollouts?decision=PROMOTE&limit=5",
  );
  assert.equal(calls[0].auth, "Bearer studio-rw-token");
});

test("mcp HTTP client invokes JSON-RPC tools and surfaces JSON-RPC errors", async () => {
  const client = new StateSet({
    baseURL: "http://127.0.0.1:8765",
    apiKey: "ro-token",
    fetch: async (_url, init) => {
      const req = JSON.parse(init.body);
      if (req.method === "tools/call" && req.params.name === "studio_apply_edit") {
        return jsonResponse({
          jsonrpc: "2.0",
          id: req.id,
          error: { code: -32001, message: "Read-only token" },
        });
      }
      return jsonResponse({
        jsonrpc: "2.0",
        id: req.id,
        result: { tools: [{ name: "studio_list_models" }] },
      });
    },
  });

  const list = await client.mcp.listTools();
  assert.equal(list.tools[0].name, "studio_list_models");

  await assert.rejects(
    () => client.mcp.callTool("studio_apply_edit", { model_id: "m" }),
    (err) => err instanceof StateSetError && err.status === -32001,
  );
});

test("studio client calls Open-Weight RL Cockpit, Plan & Sandbox Pool endpoints", async () => {
  const calls = [];
  const client = new StateSet({
    baseURL: "http://127.0.0.1:8765",
    apiKey: "rl-token",
    fetch: async (url, init) => {
      calls.push({ url, method: init.method, body: init.body ? JSON.parse(init.body) : null });
      return jsonResponse({ ok: true });
    },
  });

  await client.studio.getRlTelemetry({ limit: 25, run_name: "gspo-1" });
  await client.studio.postRlTelemetry({ run_name: "gspo-1", step: 1, reward: 0.9 });
  await client.studio.controlRlRun({ action: "pause", reason: "guard" });
  await client.studio.planRlRun({ model: "Qwen/Qwen3-8B", algorithm: "dapo", cloud: "modal" });
  await client.studio.runSandboxPool({ domains: ["commerce", "coding", "sql", "client_matter"] });
  await client.studio.recordRlTrajectory({ trajectory_id: "t-1", domain: "commerce", verified: true });
  await client.studio.queryRlTrajectories({ domain: "commerce", failed_only: true, limit: 10 });
  await client.studio.compileSandbox({ demo: true, min_separation: 0.3 });
  await client.studio.getCompiledSandbox();
  await client.studio.rustBench({ repeats: 2 });
  await client.studio.assessRolloutHealth({
    logp_cur: [[-1.05, -0.82]],
    logp_old: [[-1.0, -0.8]],
    kl_estimator: "k3",
    policy_lag: 0,
  });
  await client.studio.getRlBenchmark();
  await client.studio.runRlBenchmark({
    objectives: ["dr_cispo", "gspo", "dapo", "grpo"],
    rounds: 1,
    group_size: 2,
    include_rust_kernel_bench: false,
    include_turn_credit_ablation: true,
  });
  await client.studio.auditTurnCredit({
    episodes: [
      { terminal_reward: 0.25, turn_process_rewards: [0.3, -0.1], turn_state_hashes: [1001, 2001] },
      { terminal_reward: 0.5, turn_process_rewards: [-0.25, 0.15], turn_state_hashes: [1001, 2002] },
    ],
    episode_weight: 0.5,
    step_weight: 1.0,
    gamma: 0.9,
  });
  await client.studio.previewOpdDistillation({
    student_logprobs: [[-2.0, -1.0]],
    teacher_logprobs: [[-1.0, -1.0]],
    mask: [[1, 1]],
    opd_coef: 0.5,
  });
  await client.studio.auditTreeCredit({
    nodes: [
      { parent_id: -1, reward: 0, is_leaf: false },
      { parent_id: 0, reward: 1.0, is_leaf: true },
      { parent_id: 0, reward: 0.2, is_leaf: true },
    ],
    gamma: 1.0,
  });
  await client.studio.computePassAtK({
    total_samples: [8, 8],
    correct_samples: [4, 2],
    ks: [1, 2, 4],
  });
  await client.studio.selectForkPoints({
    token_uncertainties: [[0.1, 0.2, 1.9, 2.1, 0.2]],
    turn_spans: [[[0, 2], [2, 4], [4, 5]]],
    max_forks_per_episode: 1,
    min_uncertainty: 0.8,
  });
  await client.studio.shapeOverlongRewards({
    base_rewards: [1.0, 1.0, 1.0],
    response_lengths: [80, 90, 120],
    max_length: 100,
    cache_length: 20,
    max_penalty: 1.0,
  });
  await client.studio.assessEntropyHealth({
    token_entropies: [[0.65, 0.72, 0.58, 0.61]],
    logp_cur: [[-1.0, -1.0, -1.0, -1.0]],
    logp_old: [[-1.0, -1.0, -1.0, -1.0]],
    advantages: [[1.0, -1.0, 1.0, -1.0]],
  });
  await client.studio.evaluateConstrainedStep({
    specs: [{ name: "policy_violation", cost_limit: 0.1, init_lambda: 0.5, dual_lr: 0.4 }],
    task_rewards: [0.8, 0.95],
    constraint_costs: [{ policy_violation: 0.0 }, { policy_violation: 0.8 }],
  });
  await client.studio.rankParetoFrontier({
    candidates: [
      { id: "safe", reward: 0.8, safety: 0.95 },
      { id: "dom", reward: 0.7, safety: 0.8 },
    ],
    objective_keys: ["reward", "safety"],
    weights: [0.5, 0.5],
  });
  await client.studio.computeCvarAdvantages({
    rewards: [1.0, 1.0, 1.0, -1.0],
    group_sizes: [4],
    alpha: 0.25,
    risk_weight: 0.5,
  });
  await client.studio.evaluateTestTimeScaling({
    candidate_scores: [[0.1, 0.2, 0.85, 0.95]],
    verifier_labels: [[0.0, 0.0, 1.0, 1.0]],
    ns: [1, 2, 4],
    num_bins: 5,
  });
  await client.studio.computeArenaRatings({
    model_ids: ["champ", "base"],
    matches: [{ model_a: "champ", model_b: "base", winner: "a", weight: 12 }],
  });
  await client.studio.evaluatePromotionGate({
    candidate_scores: [0.8, 0.82, 0.79, 0.81],
    baseline_scores: [0.55, 0.58, 0.52, 0.56],
    num_resamples: 500,
  });
  await client.studio.computePreferenceLosses({
    chosen_logps: [-10.0, -8.5],
    rejected_logps: [-18.0, -16.0],
    chosen_lengths: [20, 20],
    rejected_lengths: [20, 20],
    method: "simpo",
    beta: 2.0,
    gamma: 0.5,
  });
  await client.studio.aggregateVerifierEnsemble({
    judge_scores: [
      [0.95, 0.92, 0.05],
      [0.1, 0.12, 0.92],
    ],
    judge_names: ["rubric", "sandbox", "adversarial"],
    auto_calibrate: true,
  });
  await client.studio.scorePrmBeam({
    step_scores: [
      [0.95, 0.94, 0.92],
      [0.9, 0.15, 0.85],
    ],
    aggregation: "product",
    prune_threshold: 0.25,
    top_k: 2,
  });
  await client.studio.assessRolloutMismatch({
    trainer_logps: [[-1.0, -1.2, -0.9]],
    rollout_logps: [[-1.01, -1.19, -0.91]],
    tis_cap: 2.0,
    warn_p95_gap: 0.08,
  });
  await client.studio.computeAsyncStaleness({
    policy_lags: [0, 1, 2, 6],
    raw_advantages: [1.0, -1.0, 0.8, -0.8],
    half_life: 2.0,
    max_lag: 4.0,
  });
  await client.studio.assessMoERouterHealth({
    router_probs: [
      [0.7, 0.1, 0.1, 0.1],
      [0.1, 0.7, 0.1, 0.1],
    ],
    top_k: 1,
    aux_loss_coef: 0.01,
  });
  await client.studio.evaluateReasoningBudget({
    thinking_tokens: [320, 440, 2100],
    rewards: [1.0, 1.0, 0.0],
    default_budget: 1024,
  });
  await client.studio.assessSpeculativeRollout({
    accepted_tokens: [4, 3, 4],
    proposed_tokens: [4, 4, 4],
    target_cost_ratio: 4.0,
  });
  await client.studio.scheduleKvCacheRollouts({
    prompt_tokens: [8192, 8192, 8192],
    completion_tokens: [1024, 1024, 1024],
    prefix_group_ids: [1, 1, 1],
    kv_budget_gb: 4.0,
  });
  await client.studio.attributeMultiAgentCredit({
    agent_local_rewards: [0.8, 0.85, 0.82],
    team_reward: 1.0,
    team_weight: 0.6,
  });
  await client.studio.planContextCompaction({
    turn_tokens: [600, 1400, 1300, 500, 400, 400],
    turn_reward_signals: [0.2, 0.0, 0.0, 1.0, 0.5, 0.8],
    context_budget_tokens: 2500,
  });
  await client.studio.auditLoraPlasticity({
    singular_values: [
      [1.0, 0.45, 0.1, 0.05],
      [0.95, 0.4, 0.12, 0.04],
    ],
    base_norms: [28.0, 28.0],
    max_forgetting_drift: 0.2,
  });
  await client.studio.auditRewardHacking({
    proxy_rewards: [0.92, 0.85, 0.4, 0.88],
    response_lengths: [120, 140, 220, 110],
    max_length_corr: 0.45,
  });
  await client.studio.routeToolSlaBudget({
    tool_latencies_ms: [
      [120, 140, 130],
      [200, 220, 210],
    ],
    sla_p95_ms: 1500,
  });
  await client.studio.auditTrajectoryDiversity({
    trajectory_embeddings: [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0],
    ],
    trajectory_rewards: [0.9, 0.7, 0.5],
    dup_sim_threshold: 0.92,
  });
  await client.studio.scheduleCurriculumFrontier({
    task_pass_rates: [0.5, 0.95, 0.02],
    task_attempts: [6, 8, 8],
    mastery_threshold: 0.9,
  });

  assert.equal(calls.length, 42);
  assert.equal(
    calls[0].url,
    "http://127.0.0.1:8765/api/weight-studio/rl/telemetry?limit=25&run_name=gspo-1",
  );
  assert.equal(calls[1].url, "http://127.0.0.1:8765/api/weight-studio/rl/telemetry");
  assert.equal(calls[2].url, "http://127.0.0.1:8765/api/weight-studio/rl/control");
  assert.equal(calls[2].body.action, "pause");
  assert.equal(calls[3].url, "http://127.0.0.1:8765/api/weight-studio/rl/plan");
  assert.equal(calls[4].url, "http://127.0.0.1:8765/api/weight-studio/rl/sandbox-pool");
  assert.equal(calls[5].url, "http://127.0.0.1:8765/api/weight-studio/rl/trajectories");
  assert.equal(
    calls[6].url,
    "http://127.0.0.1:8765/api/weight-studio/rl/trajectories?domain=commerce&failed_only=true&limit=10",
  );
  assert.equal(calls[7].url, "http://127.0.0.1:8765/api/weight-studio/rl/compile-sandbox");
  assert.equal(calls[7].body.demo, true);
  assert.equal(calls[8].url, "http://127.0.0.1:8765/api/weight-studio/rl/compiled-sandbox");
  assert.equal(calls[8].method, "GET");
  assert.equal(calls[9].url, "http://127.0.0.1:8765/api/weight-studio/rl/rust-bench?repeats=2");
  assert.equal(calls[9].method, "GET");
  assert.equal(calls[10].url, "http://127.0.0.1:8765/api/weight-studio/rl/rollout-health");
  assert.equal(calls[10].method, "POST");
  assert.equal(calls[10].body.kl_estimator, "k3");
  assert.equal(calls[11].url, "http://127.0.0.1:8765/api/weight-studio/rl/benchmark");
  assert.equal(calls[11].method, "GET");
  assert.equal(calls[12].url, "http://127.0.0.1:8765/api/weight-studio/rl/benchmark");
  assert.equal(calls[12].method, "POST");
  assert.deepEqual(calls[12].body.objectives, ["dr_cispo", "gspo", "dapo", "grpo"]);
  assert.equal(calls[13].url, "http://127.0.0.1:8765/api/weight-studio/rl/turn-credit");
  assert.equal(calls[13].method, "POST");
  assert.equal(calls[13].body.episodes.length, 2);
  assert.equal(calls[14].url, "http://127.0.0.1:8765/api/weight-studio/rl/opd-preview");
  assert.equal(calls[14].method, "POST");
  assert.equal(calls[14].body.opd_coef, 0.5);
  assert.equal(calls[15].url, "http://127.0.0.1:8765/api/weight-studio/rl/tree-credit");
  assert.equal(calls[15].method, "POST");
  assert.equal(calls[15].body.nodes.length, 3);
  assert.equal(calls[16].url, "http://127.0.0.1:8765/api/weight-studio/rl/pass-at-k");
  assert.equal(calls[16].method, "POST");
  assert.deepEqual(calls[16].body.ks, [1, 2, 4]);
  assert.equal(calls[17].url, "http://127.0.0.1:8765/api/weight-studio/rl/fork-points");
  assert.equal(calls[17].method, "POST");
  assert.equal(calls[17].body.max_forks_per_episode, 1);
  assert.equal(calls[18].url, "http://127.0.0.1:8765/api/weight-studio/rl/overlong-shaping");
  assert.equal(calls[18].method, "POST");
  assert.equal(calls[18].body.max_length, 100);
  assert.equal(calls[19].url, "http://127.0.0.1:8765/api/weight-studio/rl/entropy-health");
  assert.equal(calls[19].method, "POST");
  assert.equal(calls[19].body.token_entropies[0].length, 4);
  assert.equal(calls[20].url, "http://127.0.0.1:8765/api/weight-studio/rl/constrained-step");
  assert.equal(calls[20].method, "POST");
  assert.equal(calls[20].body.specs[0].name, "policy_violation");
  assert.equal(calls[21].url, "http://127.0.0.1:8765/api/weight-studio/rl/pareto-frontier");
  assert.equal(calls[21].method, "POST");
  assert.deepEqual(calls[21].body.objective_keys, ["reward", "safety"]);
  assert.equal(calls[22].url, "http://127.0.0.1:8765/api/weight-studio/rl/cvar-advantages");
  assert.equal(calls[22].method, "POST");
  assert.equal(calls[22].body.alpha, 0.25);
  assert.equal(calls[23].url, "http://127.0.0.1:8765/api/weight-studio/rl/test-time-scaling");
  assert.equal(calls[23].method, "POST");
  assert.deepEqual(calls[23].body.ns, [1, 2, 4]);
  assert.equal(calls[24].url, "http://127.0.0.1:8765/api/weight-studio/rl/arena-ratings");
  assert.equal(calls[24].method, "POST");
  assert.deepEqual(calls[24].body.model_ids, ["champ", "base"]);
  assert.equal(calls[25].url, "http://127.0.0.1:8765/api/weight-studio/rl/promotion-gate");
  assert.equal(calls[25].method, "POST");
  assert.equal(calls[25].body.num_resamples, 500);
  assert.equal(calls[26].url, "http://127.0.0.1:8765/api/weight-studio/rl/preference-losses");
  assert.equal(calls[26].method, "POST");
  assert.equal(calls[26].body.method, "simpo");
  assert.equal(calls[27].url, "http://127.0.0.1:8765/api/weight-studio/rl/verifier-ensemble");
  assert.equal(calls[27].method, "POST");
  assert.equal(calls[27].body.auto_calibrate, true);
  assert.equal(calls[28].url, "http://127.0.0.1:8765/api/weight-studio/rl/prm-beam");
  assert.equal(calls[28].method, "POST");
  assert.equal(calls[28].body.aggregation, "product");
  assert.equal(calls[29].url, "http://127.0.0.1:8765/api/weight-studio/rl/rollout-mismatch");
  assert.equal(calls[29].method, "POST");
  assert.equal(calls[29].body.tis_cap, 2.0);
  assert.equal(calls[30].url, "http://127.0.0.1:8765/api/weight-studio/rl/async-staleness");
  assert.equal(calls[30].method, "POST");
  assert.equal(calls[30].body.half_life, 2.0);
  assert.equal(calls[31].url, "http://127.0.0.1:8765/api/weight-studio/rl/moe-router-health");
  assert.equal(calls[31].method, "POST");
  assert.equal(calls[31].body.top_k, 1);
  assert.equal(calls[32].url, "http://127.0.0.1:8765/api/weight-studio/rl/reasoning-budget");
  assert.equal(calls[32].method, "POST");
  assert.equal(calls[32].body.default_budget, 1024);
  assert.equal(calls[33].url, "http://127.0.0.1:8765/api/weight-studio/rl/speculative-gate");
  assert.equal(calls[33].method, "POST");
  assert.equal(calls[33].body.target_cost_ratio, 4.0);
  assert.equal(calls[34].url, "http://127.0.0.1:8765/api/weight-studio/rl/kv-cache-schedule");
  assert.equal(calls[34].method, "POST");
  assert.equal(calls[34].body.kv_budget_gb, 4.0);
  assert.equal(calls[35].url, "http://127.0.0.1:8765/api/weight-studio/rl/multi-agent-credit");
  assert.equal(calls[35].method, "POST");
  assert.equal(calls[35].body.team_weight, 0.6);
  assert.equal(calls[36].url, "http://127.0.0.1:8765/api/weight-studio/rl/context-compaction");
  assert.equal(calls[36].method, "POST");
  assert.equal(calls[36].body.context_budget_tokens, 2500);
  assert.equal(calls[37].url, "http://127.0.0.1:8765/api/weight-studio/rl/lora-plasticity");
  assert.equal(calls[37].method, "POST");
  assert.equal(calls[37].body.max_forgetting_drift, 0.2);
  assert.equal(calls[38].url, "http://127.0.0.1:8765/api/weight-studio/rl/reward-hacking-audit");
  assert.equal(calls[38].method, "POST");
  assert.equal(calls[38].body.max_length_corr, 0.45);
  assert.equal(calls[39].url, "http://127.0.0.1:8765/api/weight-studio/rl/tool-sla-routing");
  assert.equal(calls[39].method, "POST");
  assert.equal(calls[39].body.sla_p95_ms, 1500);
  assert.equal(calls[40].url, "http://127.0.0.1:8765/api/weight-studio/rl/trajectory-diversity");
  assert.equal(calls[40].method, "POST");
  assert.equal(calls[40].body.dup_sim_threshold, 0.92);
  assert.equal(calls[41].url, "http://127.0.0.1:8765/api/weight-studio/rl/curriculum-frontier");
  assert.equal(calls[41].method, "POST");
  assert.equal(calls[41].body.mastery_threshold, 0.9);
});
