# StateSet Agents: Formal Mathematical, Algorithmic & Protocol Specification

**Yellow Paper**  
**Version:** `v1.17.0` · **Date:** December 2026 · **Anchor Commit:** `28853b22`  
**Companion Narrative:** [StateSet Agents Whitepaper v2 (`docs/WHITEPAPER_V2.md`)](WHITEPAPER_V2.md)

---

## 0. Scope & Formal Notation

This Yellow Paper specifies the exact mathematical formulations, tensor shapes, numerical stability invariants, state machines, and verification contracts implemented in StateSet Agents `v1.17.0`. Every equation maps directly to canonical code paths in `stateset_agents/`.

### Global Symbols

| Symbol | Domain / Shape | Definition |
| :--- | :--- | :--- |
| $B, T, H, V$ | $\mathbb{N}^+$ | Batch size, sequence length, hidden dimension, vocabulary size |
| $C$ | $\mathbb{N}^+$ | Token chunk size for chunked LM-head projection (default $256$) |
| $G$ | $\mathbb{N}_{\ge 2}$ | Rollout group size per prompt |
| $x_{b,t} \in \{0,\dots,V-1\}$ | `[B, T]` | Token ID at batch row $b$, position $t$ |
| $m_{b,t} \in \{0, 1\}$ | `[B, T-1]` | Shifted binary response mask (always accumulated in `fp32`) |
| $\mathbf{h}_{b,t} \in \mathbb{R}^H$ | `[B, T-1, H]` | Shifted final transformer hidden state |
| $\mathbf{W} \in \mathbb{R}^{V \times H}, \mathbf{b} \in \mathbb{R}^V$ | `[V, H], [V]` | Output LM-head projection weight and optional bias |
| $\mathbf{z}_{b,t} = \mathbf{W}\mathbf{h}_{b,t} + \mathbf{b}$ | `[V]` | Vocabulary logit vector predicting $y_{b,t} = x_{b,t+1}$ |
| $\pi_\theta, \pi_{\text{old}}, \pi_{\text{ref}}, \pi_{\text{roll}}$ | Distributions | Current policy, behavior policy, reference policy, and FP8/vLLM rollout sampler |
| $\ell_\theta(b,t) = \log \pi_\theta(y_{b,t} \mid x_{b,\le t})$ | `[B, T-1]` | Masked per-token log-probability |
| $H_{b,t} = -\sum_{v=1}^V p_v \log p_v$ | `[B, T-1]` | Exact masked per-token Shannon entropy |
| $A_{b,t} \in \mathbb{R}$ | `[B, T-1]` | Advantage assigned to token $(b,t)$ |
| $v \in \mathbb{N}$ | Scalar | Monotonic policy version counter |

---

## 1. Multi-Turn Agentic MDP & Trajectory Tuple

A multi-turn verifiable episode is a finite-horizon POMDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, R_{\text{turn}}, R_{\text{term}}, \mathcal{V}, T_{\max})$:

1. **Reset:** $s_0 \sim \mathcal{T}_{\text{init}}(\text{scenario})$, yielding initial observation $o_0$.
2. **Turn transition ($k = 0, \dots, K-1$, $K \le T_{\max}$):**
   - Policy emits assistant turn $a_k$ containing free text and optional structured tool calls $\langle\text{tool\_call}\rangle\{\text{name}, \text{arguments}\}\langle/\text{tool\_call}\rangle$.
   - Environment executes tool calls against deterministic state (SQLite, Python sandbox, REST API, DOM, Docker, or `ClientMatterSandbox`), producing $(s_{k+1}, o_{k+1}, r_k^{\text{prm}}, d_k)$.
3. **Terminal Verification:** When $d_k = \text{true}$ or $k = T_{\max}-1$, state verifier $\mathcal{V}(s_K, \text{history}) \to (R_{\text{term}} \in [0, 1], \text{verified} \in \{0, 1\})$.
4. **Token-Span Alignment:** Each assistant turn $k$ maps to a half-open token span $[t_k^{\text{start}}, t_k^{\text{end}}) \subseteq [0, T-1)$ with response mask $m_{b,t} = 1$ iff $t$ belongs to an assistant turn.

---

## 2. Declarative Policy Objective Algebra (`PolicyObjective`)

Canonical implementation: [`stateset_agents/training/objectives.py`](../stateset_agents/training/objectives.py) and [`stateset_agents/training/rl_losses.py`](../stateset_agents/training/rl_losses.py).

A `PolicyObjective` is a 5-tuple $(\mathcal{A}_{\text{adv}}, \mathcal{R}_{\text{ratio}}, \mathcal{C}_{\text{clip}}, \mathcal{G}_{\text{agg}}, \mathcal{K}_{\text{kl}})$.

### 2.1 Numerical Stability Primitives

1. **Centered Log-Softmax (`gather_token_logprobs`):**
   $$\tilde{\mathbf{z}}_{b,t} = \mathbf{z}_{b,t} - \operatorname{stopgrad}\!\left(\max_v z_{b,t,v}\right), \qquad \ell_\theta(b,t) = m_{b,t}\left(\tilde{z}_{b,t,y_{b,t}} - \log \sum_{v=1}^V e^{\tilde{z}_{b,t,v}}\right)$$
   Inactive rows ($m_{b,t}=0$) are zero-filled *before* `logsumexp` so undefined padding logits produce strictly finite forward values and zero backward gradients. Masks remain `fp32` so integer token counts stay exact past $256$.
2. **Safe Exponentiated Ratio (`safe_exp_ratio`):**
   $$\operatorname{safe\_exp}(\Delta; c) = \exp\!\left(\operatorname{clamp}(\Delta, -c, +c)\right), \qquad c = 20.0 \text{ (default)}$$
   Evaluated in `fp32` to prevent `fp16`/`bf16` overflow (`inf` gradients).
3. **Unbiased K3 KL Estimator (`k3_kl`):**
   $$D_{\text{KL}}^{(k_3)}(\pi_\theta \| \pi_{\text{ref}})_{b,t} = \operatorname{safe\_exp}(\ell_{\text{ref}} - \ell_\theta) - (\ell_{\text{ref}} - \ell_\theta) - 1 \ge 0$$

### 2.2 Advantage Estimators ($\mathcal{A}_{\text{adv}}$)

For a prompt group of size $G$ with rewards $\{r_1, \dots, r_G\}$, mean $\mu_g = \frac{1}{G}\sum_{i=1}^G r_i$, and std $\sigma_g = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \mu_g)^2}$:

- **`group_norm`** (GRPO/GSPO/DAPO/GEPO): $\hat{A}_i = \frac{r_i - \mu_g}{\sigma_g + \varepsilon}$
- **`group_mean`** (Dr. GRPO / Dr. CISPO): $\hat{A}_i = r_i - \mu_g$ (no std division, removing difficulty bias)
- **`leave_one_out`** (RLOO): $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \ne i} r_j$
- **`batch_norm`** (REINFORCE++-baseline): global batch mean/std normalization of $(r_i - \mu_g)$
- **`external`** (PPO/VAPO): externally supplied GAE token advantages $A_{b,t}$

### 2.3 Importance Ratios ($\mathcal{R}_{\text{ratio}}$)

Let $\Delta_{b,t} = m_{b,t}(\ell_\theta(b,t) - \ell_{\text{old}}(b,t))$ and $L_b = \max\!\left(1, \sum_t m_{b,t}\right)$:

- **`token`** (GRPO/DAPO/PPO/CISPO): $\rho_{b,t} = \operatorname{safe\_exp}(\Delta_{b,t})$
- **`sequence`** (GSPO): $\rho_{b,t} = \operatorname{safe\_exp}\!\left(\frac{1}{L_b}\sum_{\tau} \Delta_{b,\tau}\right)$ (sequence-level geometric mean)
- **`sequence_token`** (GSPO-token): $\rho_{b,t} = \operatorname{safe\_exp}\!\left(\operatorname{stopgrad}\!\left(\frac{1}{L_b}\sum_\tau \Delta_{b,\tau} - \ell_\theta(b,t)\right) + \ell_\theta(b,t)\right)$
- **`group_expectation`** (GEPO): group-weighted expectation importance ratio

### 2.4 Clipping & Surrogate Objectives ($\mathcal{C}_{\text{clip}}$)

- **`clipped`** (PPO/GRPO/GSPO/DAPO):
  $$J_{b,t} = \min\!\Big(\rho_{b,t} A_{b,t},\; \operatorname{clamp}(\rho_{b,t}, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}) A_{b,t}\Big)$$
  DAPO sets asymmetric clip-higher defaults $\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$.
- **`cispo`** (CISPO / Dr. CISPO):
  $$J_{b,t} = \operatorname{stopgrad}\!\left(\min(\rho_{b,t}, c_{\text{is}})\right) \cdot A_{b,t} \cdot \ell_\theta(b,t)$$
  Detached upper-capped importance weight multiplying $\log \pi_\theta$, preserving gradient flow on all tokens under async off-policy lag.
- **`none`** (classical unclipped REINFORCE / RLOO via `objective_overrides={"clip": "none"}`): $J_{b,t} = \rho_{b,t} A_{b,t}$. Note: the default `rloo` and `reinforce_pp_baseline` presets use `clip="clipped"` to match Hugging Face TRL 1.12's clipped surrogate pin.

### 2.5 Aggregation ($\mathcal{G}_{\text{agg}}$) & Total Loss

- **`seq_mean`**: $\mathcal{L}_{\text{pg}} = -\frac{1}{B}\sum_{b=1}^B \frac{1}{L_b}\sum_t m_{b,t} J_{b,t}$
- **`token_mean`** (DAPO/CISPO): $\mathcal{L}_{\text{pg}} = -\frac{\sum_{b,t} m_{b,t} J_{b,t}}{\max(1, \sum_{b,t} m_{b,t})}$
- **`seq_sum_const`** (Dr. GRPO / Dr. CISPO): $\mathcal{L}_{\text{pg}} = -\frac{1}{B \cdot L_{\max}}\sum_{b,t} m_{b,t} J_{b,t}$ (eliminates response-length bias)

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pg}} + \beta_{\text{kl}} \mathcal{L}_{\text{kl}} - \beta_{\text{ent}} \bar{H} + \mathcal{L}_{\text{moe}}$$

---

## 3. Chunked & Triton Forward/Backward SRAM Kernel

Canonical implementation: [`stateset_agents/training/chunked_rl_loss.py`](../stateset_agents/training/chunked_rl_loss.py).

### 3.1 Peak Logit Memory Reduction

Flattening $(B, T-1)$ into $N = B(T-1)$ rows and projecting slices of size $C$ reduces peak vocabulary-logit memory from $N \cdot V \cdot s$ bytes to $\min(N, C) \cdot V \cdot s$ bytes ($s = 4$ for `fp32`). For $B=4, T=16{,}384, V=152{,}064, C=256$:

$$\text{Full} = 37.123\text{ GiB}, \qquad \text{Chunked} = 0.145\text{ GiB}, \qquad \text{Savings} = 99.61\%$$

### 3.2 Cached Triton Forward Kernel (`_fwd_kernel`)

For each active row $r$ ($m_r = 1$), tiled over vocabulary blocks of size $\text{BLOCK} = \min(4096, 2^{\lceil \log_2 V \rceil})$ in `fp32` SRAM:

- **Pass 1 (Online Log-Sum-Exp):**
  $$m^{(k)} = \max\!\left(m^{(k-1)}, \max_{j \in \mathcal{B}_k} z_{r,j}\right), \qquad d^{(k)} = d^{(k-1)} e^{m^{(k-1)} - m^{(k)}} + \sum_{j \in \mathcal{B}_k} e^{z_{r,j} - m^{(k)}}$$
  $$\operatorname{lse}_r = m^{(K)} + \log d^{(K)}, \qquad \ell_r = z_{r, y_r} - \operatorname{lse}_r$$
- **Pass 2 (Exact Entropy):**
  $$H_r = -\sum_{k=1}^K \sum_{j \in \mathcal{B}_k} e^{z_{r,j} - \operatorname{lse}_r}(z_{r,j} - \operatorname{lse}_r)$$

Only scalars $(\ell_r, H_r, \operatorname{lse}_r)$ are stored—zero `[N, V]` softmax tensors are saved for backward.

### 3.3 Exact Analytical Triton Backward Kernel (`_bwd_kernel`)

Given upstream scalar gradients $g_{\ell,r} = \frac{\partial \mathcal{L}}{\partial \ell_r}$ and $g_{H,r} = \frac{\partial \mathcal{L}}{\partial H_r}$, let $\log p_{r,j} = z_{r,j} - \operatorname{lse}_r$ and $p_{r,j} = e^{\log p_{r,j}}$:

1. $\frac{\partial \ell_r}{\partial z_{r,j}} = \mathbf{1}_{j = y_r} - p_{r,j}$
2. $\frac{\partial H_r}{\partial z_{r,j}} = -\sum_q (\log p_{r,q} + 1)\, p_{r,q}(\mathbf{1}_{q=j} - p_{r,j}) = -p_{r,j}(\log p_{r,j} + H_r)$

Combining both terms yields the exact SRAM backward law:

$$\frac{\partial \mathcal{L}}{\partial z_{r,j}} = m_r \Big[\, g_{\ell,r}(\mathbf{1}_{j=y_r} - p_{r,j}) - g_{H,r}\, p_{r,j}(\log p_{r,j} + H_r) \,\Big]$$

**Invariants:**
- Kernels are compiled and cached once per process via `_get_triton_kernels()`.
- `"kernel_backend": "triton_cuda"` is emitted *iff* `use_triton and hidden_states.is_cuda and triton_chunked_logprobs_available()`.
- Multimodal `model.language_model`, `target.language_model`, and PEFT `lm_head.base_layer` are unwrapped by `extract_lm_head_and_backbone()`.
- Monolithic models falling back to full-logit `gather_token_logprobs` compute exact masked entropy $H_{b,t}$ in `softmax_dtype`.

---

## 4. FP8 Rollout Precision & MoE Load-Balancing Equations

Canonical implementation: [`stateset_agents/training/chunked_rl_loss.py`](../stateset_agents/training/chunked_rl_loss.py).

### 4.1 FP8 Rollout-vs-BF16 Learner Mismatch (TIS / IcePop)

Given behavior log-probs $\ell_{\text{old}}$ (recomputed on the BF16 learner) and sampler log-probs $\ell_{\text{roll}}$ (recorded by the FP8 rollout engine):

$$\delta_{b,t} = m_{b,t}(\ell_{\text{old}}(b,t) - \ell_{\text{roll}}(b,t)), \qquad \rho^{\text{is}}_{b,t} = \operatorname{safe\_exp}(\delta_{b,t})$$

- **IcePop outlier mask** (when `icepop_bounds = (a, b)`): $m^{\text{eff}}_{b,t} = m_{b,t} \cdot \mathbf{1}[a \le \rho^{\text{is}}_{b,t} \le b]$.
- **Truncated IS** (when `tis_clip_max = c`): $\tilde{\rho}^{\text{is}}_{b,t} = \min(\rho^{\text{is}}_{b,t}, c)$, and $A^{\text{eff}}_{b,t} = A_{b,t} \cdot \operatorname{stopgrad}(\tilde{\rho}^{\text{is}}_{b,t})$.

### 4.2 MoE Router Load-Balancing Auxiliary Loss

Given router logits $\mathbf{r} \in \mathbb{R}^{N \times E}$ over $E$ experts and top-$k$ routing (`moe_router_aux_loss`), computed in `fp32`:

$$p_{n,e} = \operatorname{softmax}_e(\mathbf{r}_n), \qquad f_e = \frac{1}{N k}\sum_{n=1}^N \mathbf{1}[e \in \operatorname{TopK}(\mathbf{r}_n, k)], \qquad P_e = \frac{1}{N}\sum_{n=1}^N p_{n,e}$$
$$\mathcal{L}_{\text{moe}} = \alpha_{\text{aux}} \cdot E \cdot \sum_{e=1}^E f_e P_e$$

---

## 5. Hierarchical Rubric Reward & Turn-Level PRM Credit

### 5.1 Hierarchical Binary Rubric Reward (`HierarchicalRubricReward`)

Canonical implementation: [`stateset_agents/rewards/rubric_reward.py`](../stateset_agents/rewards/rubric_reward.py).

For binary verdicts $\{v_i \in \{0,1\}\}_{i=1}^{M}$ partitioned into issue groups $\mathcal{G}_1, \dots, \mathcal{G}_U$:

$$R = w_c \cdot \frac{1}{M}\sum_{i=1}^M v_i + w_g \cdot \frac{1}{U}\sum_{u=1}^U \prod_{i \in \mathcal{G}_u} v_i + w_b \cdot \prod_{i=1}^M v_i$$

Defaults: $w_c = 0.50, w_g = 0.35, w_b = 0.15$. **Hard Invariant:** `forbid_length_penalty=True` enforces `length_penalty == 0.0`.

### 5.2 Turn-Level PRM Credit Assignment (`turn_credit.py`)

For an episode with $K$ assistant turns, process rewards $\{r_0^{\text{prm}}, \dots, r_{K-1}^{\text{prm}}\}$, and terminal reward $R_{\text{term}}$ (all verified finite, else `ValueError`):

$$G_k = w_{\text{prm}} r_k^{\text{prm}} + (1 - w_{\text{prm}}) \gamma^{(K - 1 - k)} R_{\text{term}}, \qquad k \in \{0, \dots, K-1\}$$

Across all turns in the prompt group (mean $\mu$, std $\sigma$):
- `advantage_mode="zscore"`: $A_k = (G_k - \mu)/\sigma$ if $\sigma \ge \varepsilon_{\text{std}}$, else $0$.
- `advantage_mode="group_mean"` (Dr. GRPO / Dr. CISPO): $A_k = G_k - \mu$.

Token expansion maps $A_{b,t} = A_{b,k}$ for $t \in [t_{b,k}^{\text{start}}, t_{b,k}^{\text{end}})$ and $0$ elsewhere.

---

## 6. Disaggregated Async RL & Fail-Safe vLLM Sleep/Wake Protocol

Canonical implementation: [`stateset_agents/training/disaggregated_rl.py`](../stateset_agents/training/disaggregated_rl.py).

1. **DAPO Dynamic Sampling Gate:** A prompt group with rewards $\{r_i\}_{i=1}^G$ is admitted to `AsyncRolloutCoordinator` iff $\operatorname{std}(r) \ge \varepsilon_{\text{std}}$ (default $10^{-4}$); otherwise dropped and counted in `groups_dropped_zero_variance`.
2. **Staleness Bound:** Rollout record $r$ generated at policy version $v_r$ is evicted if $v_{\text{cur}} - v_r > L_{\max}$ (`max_policy_lag`).
3. **Sequence Truncated IS Weight:**
   $$w_{\text{is}} = \min\!\left(w_{\max},\; \exp\!\left(\operatorname{clamp}\!\left(\frac{1}{n}\sum_{i=1}^n (\ell_{\text{learner},i} - \ell_{\text{sampler},i}), -10, 10\right)\right)\right)$$
4. **Fail-Safe vLLM Level-1 Sleep/Wake Automaton (`sync_vllm_sleep_wake`):**
   - `POST {root}/sleep {"level": level}` → if status $\notin [200, 300)$, **ABORT** immediately (`pushed=False, skipped="sleep_failed"`); never broadcast weights into an awake KV cache.
   - If sleep succeeds: execute `weight_push_fn()` inside `try ... finally: POST {root}/wake_up {}`. **Safety Invariant:** the vLLM rollout server is never left permanently asleep on weight-broadcast failure.

---

## 7. Step-0 PyTorch CAA Surgical Warm-Start Operator

Canonical implementation: [`stateset_agents/weight_studio/gpu_surgery.py`](../stateset_agents/weight_studio/gpu_surgery.py).

1. **Masked Residual Activation Pooling:** For positive/negative token batches with optional masks $M^+, M^- \in \{0, 1\}^{B \times T}$, forward hooks capture layer $\ell$ activations $\mathbf{H}_\ell \in \mathbb{R}^{B \times T \times H}$ and compute:
   $$\boldsymbol{\mu}_\ell^{\pm} = \frac{\sum_{b,t} M^{\pm}_{b,t} \mathbf{H}_{\ell,b,t}}{\max\!\left(1, \sum_{b,t} M^{\pm}_{b,t}\right)}$$
2. **Peak-Separation Layer & Unit Direction:**
   $$\boldsymbol{\Delta}_\ell = \boldsymbol{\mu}_\ell^+ - \boldsymbol{\mu}_\ell^-, \qquad \ell^* = \arg\max_\ell \|\boldsymbol{\Delta}_\ell\|_2, \qquad \hat{\mathbf{u}} = \frac{\boldsymbol{\Delta}_{\ell^*}}{\max(\|\boldsymbol{\Delta}_{\ell^*}\|_2, 10^{-8})}$$
3. **In-Place Baking & Exact Rollback:** Locate residual output projection `proj` (unwrapping PEFT `base_layer` when present):
   - If `proj.bias is not None`: $\mathbf{b}' = \mathbf{b} + \alpha \hat{\mathbf{u}}$.
   - Else (RMSNorm/bias-free Llama/Qwen/DeepSeek): let $\hat{\mathbf{v}} = \frac{\bar{\mathbf{w}}_{\text{col}}}{\|\bar{\mathbf{w}}_{\text{col}}\|_2}$ where $\bar{\mathbf{w}}_{\text{col}} = \frac{1}{H}\sum_i \mathbf{W}_{i,:}$, then $\mathbf{W}' = \mathbf{W} + (0.05\,\alpha)\, \hat{\mathbf{u}} \hat{\mathbf{v}}^\top$.
   - Rollback handle restores exact cloned pre-edit tensor: $\|\mathbf{W}_{\text{rollback}} - \mathbf{W}_0\|_\infty = 0$.

---

## 8. Online Reward-Hacking Circuit-Breaker & Rollback Automaton

Canonical implementations: [`stateset_agents/training/rl_flywheel_guard.py`](../stateset_agents/training/rl_flywheel_guard.py) and [`stateset_agents/training/studio_callback.py`](../stateset_agents/training/studio_callback.py).

At training step $s$, given mean response length ratio $\lambda_s = \bar{L}_s / \bar{L}_0$, mean policy entropy $H_s$, calibration verdict $V_{\text{cal}}$, and hacking rate $h_s$:

| Condition | Action | KL Update ($\beta'_{\text{kl}}$) |
| :--- | :--- | :--- |
| $H_s$ is `NaN` or $\pm\infty$ | `HALT_AND_ROLLBACK` | $\min(\beta_{\max}, \gamma_{\text{bump}} \cdot \max(\beta_{\text{kl}}, \beta_{\text{floor}}))$ |
| $V_{\text{cal}} = \text{HACKING\_RISK} \lor h_s \ge h_{\max}$ | `HALT_AND_ROLLBACK` | unchanged |
| $V_{\text{cal}} = \text{DRIFT\_WARN}$ | `REWEIGHT_JUDGE` | unchanged |
| $H_s < H_{\min} \lor \lambda_s > \lambda_{\max}$ | `INCREASE_KL` *(if still `CONTINUE`)* | $\min(\beta_{\max}, \gamma_{\text{bump}} \cdot \max(\beta_{\text{kl}}, \beta_{\text{floor}}))$ |
| Otherwise | `CONTINUE` | $\beta_{\text{kl}}$ |

**Rollback & Loop Safety Invariants:**
1. `StudioTelemetryCallback.snapshot_model` rejects non-finite `reward` unless `force=True`, and never writes `NaN`/`Inf` into `_best_reward`.
2. `StudioTelemetryCallback.enforce_step` restores `_best_snapshot` whenever remote `should_rollback` is true **or** `guard_report["action"] == "HALT_AND_ROLLBACK"`.
3. `DisaggregatedRLRuntime.run_adaptive_sandbox_loop` breaks immediately (`halted_early=True`) on `HALT_AND_ROLLBACK` or Studio rollback.

---

## 9. Fail-Closed A+ Publication Gate & Governance Contracts

Canonical implementations: [`benchmarks/a_plus_gate.py`](../benchmarks/a_plus_gate.py), [`contracts/component_maturity_v1.json`](../contracts/component_maturity_v1.json), [`scripts/check_api_compatibility.py`](../scripts/check_api_compatibility.py), and [`scripts/check_release_governance.py`](../scripts/check_release_governance.py).

A release commit $c \in \{0\text{–}9,\text{a–f}\}^{40}$ clears the A+ publication gate *iff* **all** conditions hold simultaneously on a clean worktree at `HEAD == c`:

1. **Security:** Retained Bandit JSON has `0` errors and `0` `MEDIUM`/`HIGH`/`CRITICAL` findings; retained `pip-audit` JSON has `0` dependency vulnerabilities.
2. **Distribution Integrity:** Wheel and sdist archives pass safe-path traversal checks, contain no symlinks/hardlinks/devices, match exact version metadata, and match retained SHA-256 digests.
3. **Competitive & Flagship Quality:** Matched 3-seed base-vs-trained evaluations on 7–9B flagship and standard agent suites ($\tau^3$-bench, BFCL V4, SWE-bench Verified) with immutable model/suite revisions, identical ordered task IDs, mean improvement $\Delta \ge +0.03$, and paired 95% confidence lower bound $> 0$.
4. **Multi-Node Async & Provider Conformance:** $\ge 2$ distinct nodes, 3 matched seeds, 12-hour fault-injected soak, exact policy-lag bounds, `0` lost/duplicate updates, `0` artifact-digest mismatches, and semantically aligned external backend conformance (`NeMo RL`, `OpenRLHF`, `verl`) plus source-bound provider canaries (`River`, `RunPod`, `Fireworks`, `CoreWeave`, `Nebius`).
5. **Stable v1 Contract:** Public Python symbols (`stateset_agents.Agent`, `MultiTurnAgent`, `ToolAgent`, `Environment`, `RewardFunction`, `CompositeReward`, `GRPOTrainer`, `MultiTurnGRPOTrainer`, `stateset_agents.api.create_app`) and HTTP endpoints (`POST /v1/messages`, `POST /v1/chat/completions`, `GET /v1/models`) pass frozen compatibility verification.
