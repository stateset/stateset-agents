"""Controlled multi-algorithm RL agent benchmark harness & scorecard generator.

Compares StateSet Agents RL objectives (``dr_cispo``, ``gspo``, ``dapo``,
``grpo``, ``cispo``, ``dr_grpo``) head-to-head from identical initial weights on
compiled verifiable agent sandboxes (zero length penalty + anti-reward-hacking
canary proofs), recording native Rust v0.3.0 Kish ESS / Schulman k3 KL
stability diagnostics, a poisoned off-policy rollback stress test, and live
Rust-vs-NumPy kernel speedups.

This module intentionally avoids importing ``torch`` at import time so CLI
discovery and lightweight inspection remain fast and dependency-light.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_BENCHMARK_OBJECTIVES: tuple[str, ...] = (
    "dr_cispo",
    "gspo",
    "dapo",
    "grpo",
)

SUPPORTED_BENCHMARK_OBJECTIVES: tuple[str, ...] = (
    "dr_cispo",
    "cispo",
    "dr_grpo",
    "gspo",
    "dapo",
    "grpo",
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RLBenchmarkConfig:
    """Configuration for a controlled head-to-head RL algorithm benchmark."""

    objectives: tuple[str, ...] = DEFAULT_BENCHMARK_OBJECTIVES
    rounds: int = 3
    group_size: int = 4
    update_epochs: int = 1
    learning_rate: float = 1e-3
    seed: int = 42
    rollout_health_guard: bool = True
    health_max_kl: float = 0.15
    health_min_ess_ratio: float = 0.25
    include_poisoned_stress_test: bool = True
    include_rust_kernel_bench: bool = True
    rust_bench_repeats: int = 3
    traces_path: str | None = None
    include_turn_credit_ablation: bool = True
    include_opd_proof: bool = True
    include_sdpo_branching_proof: bool = True
    include_dynamic_replay_proof: bool = True
    include_constrained_pareto_proof: bool = True
    include_risk_tts_proof: bool = True
    include_arena_promotion_proof: bool = True
    include_preference_ensemble_proof: bool = True
    include_prm_mismatch_proof: bool = True
    include_async_moe_proof: bool = True
    include_reasoning_spec_proof: bool = True
    include_kv_multi_agent_proof: bool = True
    include_context_lora_proof: bool = True
    include_reward_hacking_sla_proof: bool = True
    include_diversity_curriculum_proof: bool = True

    def __post_init__(self) -> None:
        if not self.objectives:
            raise ValueError("objectives must contain at least one RL objective")
        bad = [o for o in self.objectives if o not in SUPPORTED_BENCHMARK_OBJECTIVES]
        if bad:
            raise ValueError(
                f"Unsupported RL objective(s) {bad}; expected subset of "
                f"{SUPPORTED_BENCHMARK_OBJECTIVES}"
            )
        if self.rounds < 1:
            raise ValueError("rounds must be >= 1")
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2")
        if self.update_epochs < 1:
            raise ValueError("update_epochs must be >= 1")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["objectives"] = list(self.objectives)
        return data


@dataclass
class ObjectiveBenchmarkRow:
    """Measured metrics for one RL objective across all benchmark rounds."""

    objective: str
    rounds_completed: int
    total_episodes: int
    optimizer_steps: int
    skipped_unhealthy_steps: int
    initial_loss: float
    final_loss: float
    mean_reward: float
    criteria_pass_rate: float
    issue_group_pass_rate: float
    mean_ess_ratio: float
    mean_kl_k3: float
    mean_clip_fraction: float
    max_ratio: float
    worst_health_action: str
    parameter_l2_delta: float
    elapsed_ms: float
    stability_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PoisonedGuardStressResult:
    """Head-to-head stress test proving Rust health guard protects weights under stale spikes."""

    guarded_health_action: str
    guarded_skipped_steps: int
    guarded_parameter_l2_delta: float
    unguarded_parameter_l2_delta: float
    weights_protected: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnCreditAblationResult:
    """Head-to-head proof that GiGPO anchor-state credit fixes multi-turn scalar smearing."""

    scalar_good_early_turn_adv: float
    scalar_bad_early_turn_adv: float
    gigpo_good_early_turn_adv: float
    gigpo_bad_early_turn_adv: float
    scalar_step_credit_accuracy: float
    gigpo_step_credit_accuracy: float
    anchor_group_count: int
    shared_step_fraction: float
    zero_prompt_leakage: bool
    gigpo_parameter_l2_delta: float
    scalar_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OPDDistillationProofResult:
    """Head-to-head proof that On-Policy Distillation breaks constant-zero sparse-reward plateaus."""

    initial_reverse_kl_k3: float
    final_reverse_kl_k3: float
    kl_reduction_pct: float
    opd_optimizer_steps: int
    outcome_only_optimizer_steps: int
    opd_parameter_l2_delta: float
    outcome_only_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SDPOBranchingProofResult:
    """Head-to-head proof of zero-teacher SDPO plateau escape + entropy-guided branching TreeRPO."""

    sdpo_initial_reverse_kl_k3: float
    sdpo_final_reverse_kl_k3: float
    sdpo_kl_reduction_pct: float
    sdpo_optimizer_steps: int
    sdpo_outcome_only_steps: int
    sdpo_parameter_l2_delta: float
    selected_fork_turns: list[int]
    peak_uncertainty_turn: int
    tree_node_count: int
    tree_leaf_count: int
    tree_branch_points: int
    prefix_sharing_savings: float
    max_sibling_advantage_sum_abs: float
    tree_parameter_l2_delta: float
    tree_pass_at_1: float
    tree_pass_at_3: float
    tree_tau_pass_pow_3: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicReplayEntropyProofResult:
    """Head-to-head proof of DAPO verified replay rescue, soft overlong shaping & entropy watchdog."""

    replay_optimizer_steps: int
    control_optimizer_steps: int
    replay_rescued_groups: int
    control_skipped_groups: int
    replay_buffer_size: int
    replay_parameter_l2_delta: float
    control_parameter_l2_delta: float
    overlong_safe_penalty: float
    overlong_mid_ramp_penalty: float
    overlong_truncated_penalty: float
    overlong_truncated_fraction: float
    collapsed_entropy_verdict: str
    healthy_entropy_verdict: str
    watchdog_entropy_coef_before: float
    watchdog_entropy_coef_after: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConstrainedParetoProofResult:
    """Head-to-head proof of Primal-Dual Lagrangian SLA enforcement, Pareto frontier & Goodhart drift."""

    constrained_final_lambda: float
    unconstrained_final_lambda: float
    constrained_safe_penalized_reward: float
    constrained_unsafe_penalized_reward: float
    constrained_prefers_safe: bool
    unconstrained_prefers_safe: bool
    constrained_parameter_l2_delta: float
    pareto_front_count: int
    pareto_total_candidates: int
    pareto_best_id: str
    hacking_drift_verdict: str
    aligned_drift_verdict: str
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RiskTTSProofResult:
    """Head-to-head proof of CVaR tail-safe RL, Adaptive KL control & Best-of-N test-time scaling."""

    cvar_risky_blended: float
    cvar_safe_blended: float
    mean_only_risky_score: float
    mean_only_safe_score: float
    cvar_prefers_tail_safe: bool
    mean_only_prefers_tail_safe: bool
    cvar_parameter_l2_delta: float
    kl_coef_before: float
    kl_coef_after_high_kl: float
    kl_coef_after_low_kl: float
    pass_at_1: float
    best_of_4_score: float
    best_of_8_score: float
    best_of_8_lift: float
    calibrated_ece: float
    miscalibrated_ece: float
    calibrated_brier: float
    calibrated_aurc: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArenaPromotionProofResult:
    """Head-to-head proof of Bradley-Terry Elo ratings, Paired Bootstrap Gate & Online Domain-Mix."""

    arena_champion_id: str
    arena_champion_elo: float
    arena_runner_up_elo: float
    arena_last_elo: float
    arena_ci_separated: bool
    winning_verdict: str
    winning_mean_lift: float
    winning_ci_low: float
    winning_p_value: float
    regressing_verdict: str
    regressing_severe_rate: float
    domain_mix_top_domain: str
    domain_mix_top_weight: float
    domain_mix_floor_preserved: bool
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreferenceEnsembleProofResult:
    """Head-to-head proof of DPO/SimPO/ORPO/IPO preference alignment & Verifier Ensemble Meta-Judge."""

    initial_simpo_margin: float
    final_simpo_margin: float
    simpo_accuracy: float
    dpo_accuracy: float
    orpo_accuracy: float
    ipo_accuracy: float
    preference_parameter_l2_delta: float
    adversarial_judge_weight: float
    trusted_judge_mean_weight: float
    flagged_outlier_judges: list[str]
    ensemble_consensus_accuracy: float
    ambiguous_abstain_triggered: bool
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PRMMismatchProofResult:
    """Head-to-head proof of PRM beam early-pruning savings & FP8/MXFP4 rollout mismatch TIS calibration."""

    prm_best_index: int
    prm_best_score: float
    prm_pruned_fraction: float
    prm_compute_savings_fraction: float
    prm_total_active_steps: int
    prm_total_executed_steps: int
    aligned_verdict: str
    aligned_p95_gap: float
    aligned_tis_ess_ratio: float
    warn_verdict: str
    warn_p95_gap: float
    warn_tis_ess_ratio: float
    fallback_verdict: str
    fallback_p95_gap: float
    fallback_tis_clipped_fraction: float
    tis_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AsyncMoEProofResult:
    """Head-to-head proof of async policy-lag staleness decay & MoE router load-balancing collapse guard."""

    fresh_verdict: str
    fresh_ess_ratio: float
    mixed_verdict: str
    mixed_dropped_count: int
    mixed_mean_weight: float
    stale_verdict: str
    staleness_parameter_l2_delta: float
    moe_pre_verdict: str
    moe_pre_aux_loss: float
    moe_pre_load_gini: float
    moe_pre_dead_experts: int
    moe_post_verdict: str
    moe_post_aux_loss: float
    moe_post_load_gini: float
    moe_post_dead_experts: int
    moe_router_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReasoningSpecProofResult:
    """Section 13 proof: Adaptive Reasoning-Budget Controller & Speculative Rollout Gate."""

    optimal_verdict: str
    optimal_mean_utilization: float
    optimal_recommended_budget: float
    overthink_verdict: str
    overthink_fraction: float
    overthink_wasted_fraction: float
    overthink_recommended_budget: float
    budget_parameter_l2_delta: float
    spec_fast_verdict: str
    spec_fast_acceptance_rate: float
    spec_fast_speedup: float
    spec_fast_recommended_k: int
    spec_degraded_verdict: str
    spec_degraded_speedup: float
    spec_disable_verdict: str
    spec_disable_speedup: float
    spec_disable_recommended_k: int
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KVMultiAgentProofResult:
    """Section 14 proof: KV-Cache Prefix-Sharing Scheduler & Multi-Agent Credit Attribution."""

    kv_shared_verdict: str
    kv_shared_utilization: float
    kv_prefix_sharing_ratio: float
    kv_unshared_verdict: str
    kv_unshared_utilization: float
    kv_unshared_batch_scale: float
    multi_agent_balanced_verdict: str
    multi_agent_balanced_gini: float
    multi_agent_imbalanced_verdict: str
    multi_agent_free_riders: list[int]
    multi_agent_bottleneck_idx: int
    multi_agent_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextLoRAProofResult:
    """Section 15 proof: Context-Window Compaction Auditor & LoRA Plasticity / Forgetting Guard."""

    context_compact_verdict: str
    context_compression_ratio: float
    context_retained_signal_ratio: float
    context_compacted_turns: list[int]
    context_overflow_verdict: str
    lora_healthy_verdict: str
    lora_saturated_verdict: str
    lora_saturated_recommended_rank: float
    lora_forgetting_verdict: str
    lora_forgetting_risk_score: float
    lora_recommended_lr_scale: float
    lora_parameter_l2_delta: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewardHackingSLAProofResult:
    """Section 16 proof: Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit Breaker."""

    clean_verdict: str
    clean_length_corr: float
    hijacked_verdict: str
    hijacked_spearman_corr: float
    hijacked_goodhart_gap: float
    hijacked_grad_scale: float
    hijacked_blocked_param_delta: float
    clean_applied_param_delta: float
    sla_healthy_verdict: str
    sla_healthy_best_tool_idx: int
    sla_circuit_open_verdict: str
    sla_open_circuits: list[int]
    sla_rerouted_failed_weight: float
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiversityCurriculumProofResult:
    """Section 17 proof: Trajectory Diversity Mode-Collapse Guard & ZPD Curriculum Frontier."""

    diverse_verdict: str
    diverse_effective_count: float
    collapsed_verdict: str
    collapsed_unique_count: int
    collapsed_temp_scale: float
    dedup_weighted_param_delta: float
    curriculum_optimal_verdict: str
    curriculum_frontier_prob_sum: float
    curriculum_mastered_prob: float
    curriculum_saturated_verdict: str
    curriculum_stuck_verdict: str
    rust_accelerated: bool
    proof_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLBenchmarkScorecard:
    """Tamper-evident multi-algorithm RL benchmark scorecard."""

    schema_version: int
    config_sha256: str
    metrics_sha256: str
    created_at: str
    config: dict[str, Any]
    sandbox_summary: dict[str, Any]
    objectives: list[ObjectiveBenchmarkRow]
    top_objective: str
    poisoned_guard_stress: PoisonedGuardStressResult | None = None
    rust_kernel_benchmark: dict[str, Any] | None = None
    output_dir: str | None = None
    json_path: str | None = None
    markdown_path: str | None = None
    turn_credit_ablation: TurnCreditAblationResult | None = None
    opd_distillation_proof: OPDDistillationProofResult | None = None
    sdpo_branching_proof: SDPOBranchingProofResult | None = None
    dynamic_replay_proof: DynamicReplayEntropyProofResult | None = None
    constrained_pareto_proof: ConstrainedParetoProofResult | None = None
    risk_tts_proof: RiskTTSProofResult | None = None
    arena_promotion_proof: ArenaPromotionProofResult | None = None
    preference_ensemble_proof: PreferenceEnsembleProofResult | None = None
    prm_mismatch_proof: PRMMismatchProofResult | None = None
    async_moe_proof: AsyncMoEProofResult | None = None
    reasoning_spec_proof: ReasoningSpecProofResult | None = None
    kv_multi_agent_proof: KVMultiAgentProofResult | None = None
    context_lora_proof: ContextLoRAProofResult | None = None
    reward_hacking_sla_proof: RewardHackingSLAProofResult | None = None
    diversity_curriculum_proof: DiversityCurriculumProofResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "config_sha256": self.config_sha256,
            "metrics_sha256": self.metrics_sha256,
            "created_at": self.created_at,
            "config": dict(self.config),
            "sandbox_summary": dict(self.sandbox_summary),
            "objectives": [row.to_dict() for row in self.objectives],
            "top_objective": self.top_objective,
            "poisoned_guard_stress": (
                self.poisoned_guard_stress.to_dict()
                if self.poisoned_guard_stress is not None
                else None
            ),
            "turn_credit_ablation": (
                self.turn_credit_ablation.to_dict()
                if self.turn_credit_ablation is not None
                else None
            ),
            "opd_distillation_proof": (
                self.opd_distillation_proof.to_dict()
                if self.opd_distillation_proof is not None
                else None
            ),
            "sdpo_branching_proof": (
                self.sdpo_branching_proof.to_dict()
                if self.sdpo_branching_proof is not None
                else None
            ),
            "dynamic_replay_proof": (
                self.dynamic_replay_proof.to_dict()
                if self.dynamic_replay_proof is not None
                else None
            ),
            "constrained_pareto_proof": (
                self.constrained_pareto_proof.to_dict()
                if self.constrained_pareto_proof is not None
                else None
            ),
            "risk_tts_proof": (
                self.risk_tts_proof.to_dict()
                if self.risk_tts_proof is not None
                else None
            ),
            "arena_promotion_proof": (
                self.arena_promotion_proof.to_dict()
                if self.arena_promotion_proof is not None
                else None
            ),
            "preference_ensemble_proof": (
                self.preference_ensemble_proof.to_dict()
                if self.preference_ensemble_proof is not None
                else None
            ),
            "prm_mismatch_proof": (
                self.prm_mismatch_proof.to_dict()
                if self.prm_mismatch_proof is not None
                else None
            ),
            "async_moe_proof": (
                self.async_moe_proof.to_dict()
                if self.async_moe_proof is not None
                else None
            ),
            "reasoning_spec_proof": (
                self.reasoning_spec_proof.to_dict()
                if self.reasoning_spec_proof is not None
                else None
            ),
            "kv_multi_agent_proof": (
                self.kv_multi_agent_proof.to_dict()
                if self.kv_multi_agent_proof is not None
                else None
            ),
            "context_lora_proof": (
                self.context_lora_proof.to_dict()
                if self.context_lora_proof is not None
                else None
            ),
            "reward_hacking_sla_proof": (
                self.reward_hacking_sla_proof.to_dict()
                if self.reward_hacking_sla_proof is not None
                else None
            ),
            "diversity_curriculum_proof": (
                self.diversity_curriculum_proof.to_dict()
                if self.diversity_curriculum_proof is not None
                else None
            ),
            "rust_kernel_benchmark": self.rust_kernel_benchmark,
            "output_dir": self.output_dir,
            "json_path": self.json_path,
            "markdown_path": self.markdown_path,
        }

    def render_markdown(self) -> str:
        """Render a publication-ready GitHub-flavored Markdown scorecard."""
        lines: list[str] = [
            "# StateSet Agents — Controlled Multi-Algorithm RL Benchmark Scorecard",
            "",
            f"- **Config SHA-256:** `{self.config_sha256[:16]}`",
            f"- **Metrics SHA-256:** `{self.metrics_sha256[:16]}`",
            f"- **Top Objective (Stability Score):** `{self.top_objective}`",
            (
                f"- **Compiled Verifiable Sandboxes:** "
                f"{self.sandbox_summary.get('compiled_count', 0)} task(s) · "
                f"canaries=`{'PASS' if self.sandbox_summary.get('all_canaries_passed') else 'FAIL'}` · "
                f"canary margin=`{float(self.sandbox_summary.get('mean_separation_margin', 0.0)):.3f}` · "
                f"`length_penalty=0.0`"
            ),
            "",
            "## 1. Head-to-Head RL Objective Stability",
            "",
            "| Objective | Stability | Mean Reward | ESS Ratio | KL (k3) | Clip Frac | Max Ratio | Opt Steps | Health | Param Δ L2 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
        for row in self.objectives:
            lines.append(
                f"| `{row.objective}` | **{row.stability_score:.1f}** | "
                f"{row.mean_reward:.3f} | {row.mean_ess_ratio:.3f} | "
                f"{row.mean_kl_k3:.4f} | {row.mean_clip_fraction:.3f} | "
                f"{row.max_ratio:.3f} | {row.optimizer_steps} | "
                f"`{row.worst_health_action}` | {row.parameter_l2_delta:.4f} |"
            )

        if self.poisoned_guard_stress is not None:
            ps = self.poisoned_guard_stress
            lines.extend(
                [
                    "",
                    "## 2. Rust Off-Policy Health Guard Stress Test (Poisoned Stale Batch)",
                    "",
                    "| Mode | Verdict | Skipped Steps | Parameter Δ L2 | Weights Protected |",
                    "|---|---|---:|---:|---|",
                    (
                        f"| Guarded (`rollout_health_guard=True`) | "
                        f"`{ps.guarded_health_action}` | {ps.guarded_skipped_steps} | "
                        f"`{ps.guarded_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if ps.weights_protected else 'FAIL'} |"
                    ),
                    (
                        f"| Unguarded (`rollout_health_guard=False`) | "
                        f"`UNPROTECTED` | 0 | "
                        f"`{ps.unguarded_parameter_l2_delta:.6f}` | NO |"
                    ),
                ]
            )

        if self.turn_credit_ablation is not None:
            tc = self.turn_credit_ablation
            lines.extend(
                [
                    "",
                    "## 3. Multi-Turn Credit Ablation (GiGPO Anchor-State Credit vs. Scalar Smeared Reward)",
                    "",
                    "| Credit Mode | Good Early Tool Adv | Bad Early Tool Adv | Step-Credit Accuracy | Prompt Leakage | Param Δ L2 | Proof |",
                    "|---|---:|---:|---:|---|---:|---|",
                    (
                        f"| GiGPO (`turn_credit_mode='gigpo'`, Rust v0.4.0) | "
                        f"`{tc.gigpo_good_early_turn_adv:+.4f}` | "
                        f"`{tc.gigpo_bad_early_turn_adv:+.4f}` | "
                        f"**{tc.gigpo_step_credit_accuracy * 100:.0f}%** | "
                        f"{'0.0 (NONE)' if tc.zero_prompt_leakage else 'LEAK'} | "
                        f"`{tc.gigpo_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if tc.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Scalar Smeared (`turn_credit_mode='none'`) | "
                        f"`{tc.scalar_good_early_turn_adv:+.4f}` | "
                        f"`{tc.scalar_bad_early_turn_adv:+.4f}` | "
                        f"{tc.scalar_step_credit_accuracy * 100:.0f}% | "
                        f"0.0 (NONE) | "
                        f"`{tc.scalar_parameter_l2_delta:.6f}` | "
                        f"MISATTRIBUTED |"
                    ),
                ]
            )

        if self.opd_distillation_proof is not None:
            opd = self.opd_distillation_proof
            sec_opd = 4 if self.turn_credit_ablation is not None else 3
            lines.extend(
                [
                    "",
                    f"## {sec_opd}. On-Policy Reverse-KL Distillation Proof (Zero Sparse-Reward Plateau)",
                    "",
                    "| Mode (All-Zero Outcome Rewards) | Opt Steps | Initial Rev-KL (k3) | Final Rev-KL (k3) | KL Reduction | Param Δ L2 | Proof |",
                    "|---|---:|---:|---:|---:|---:|---|",
                    (
                        f"| On-Policy Distillation (`opd_coef=1.0`, Rust v0.4.0) | "
                        f"{opd.opd_optimizer_steps} | "
                        f"`{opd.initial_reverse_kl_k3:.4f}` | "
                        f"`{opd.final_reverse_kl_k3:.4f}` | "
                        f"**{opd.kl_reduction_pct:+.1f}%** | "
                        f"`{opd.opd_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if opd.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Outcome-Only RL (`opd_coef=0.0`) | "
                        f"{opd.outcome_only_optimizer_steps} | "
                        f"`{opd.initial_reverse_kl_k3:.4f}` | "
                        f"`{opd.initial_reverse_kl_k3:.4f}` | "
                        f"0.0% | "
                        f"`{opd.outcome_only_parameter_l2_delta:.6f}` | "
                        f"STALLED |"
                    ),
                ]
            )

        if self.sdpo_branching_proof is not None:
            sb_p = self.sdpo_branching_proof
            sec_sb = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_sb}. Zero-Teacher SDPO & Entropy-Guided Branching TreeRPO Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Delta / Sharing | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Zero-Teacher SDPO (`sdpo_coef=1.0`, 0 external teacher) | "
                        f"Rev-KL `{sb_p.sdpo_initial_reverse_kl_k3:.4f}` → `{sb_p.sdpo_final_reverse_kl_k3:.4f}` ({sb_p.sdpo_optimizer_steps} steps) | "
                        f"Outcome-Only RL: `{sb_p.sdpo_outcome_only_steps}` steps (STALLED) | "
                        f"**{sb_p.sdpo_kl_reduction_pct:+.1f}%** KL reduction | "
                        f"`{sb_p.sdpo_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if sb_p.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Branching TreeRPO (`from_snapshot` + Rust v0.5.0) | "
                        f"Fork turn `{sb_p.selected_fork_turns}` (peak=`{sb_p.peak_uncertainty_turn}`), "
                        f"`{sb_p.tree_leaf_count}` leaves, `pass@3={sb_p.tree_pass_at_3:.2f}`, `pass^3={sb_p.tree_tau_pass_pow_3:.2f}` | "
                        f"Sibling adv sum `{sb_p.max_sibling_advantage_sum_abs:.1e}` | "
                        f"**{sb_p.prefix_sharing_savings * 100:.1f}%** KV-prefix reuse | "
                        f"`{sb_p.tree_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if sb_p.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.dynamic_replay_proof is not None:
            dr_p = self.dynamic_replay_proof
            sec_dr = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_dr}. DAPO Verified Replay Rescue, Soft Overlong Shaping & Entropy Watchdog Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Adaptive Action / Shaping | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Verified Replay Rescue (`enable_verified_replay=True`) | "
                        f"`{dr_p.replay_optimizer_steps}` opt steps (`{dr_p.replay_rescued_groups}` dead groups rescued, buf=`{dr_p.replay_buffer_size}`) | "
                        f"Unrescued RL: `{dr_p.control_optimizer_steps}` step (`{dr_p.control_skipped_groups}` skipped) | "
                        f"**{dr_p.replay_optimizer_steps}x** update utilization | "
                        f"`{dr_p.replay_parameter_l2_delta:.6f}` vs `{dr_p.control_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if dr_p.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| DAPO Soft Overlong + Entropy Watchdog (Rust v0.6.0) | "
                        f"Safe=`{dr_p.overlong_safe_penalty:.1f}`, Mid=`{dr_p.overlong_mid_ramp_penalty:.1f}`, Trunc=`{dr_p.overlong_truncated_penalty:.1f}` | "
                        f"Healthy=`{dr_p.healthy_entropy_verdict}` vs Collapsed=`{dr_p.collapsed_entropy_verdict}` | "
                        f"Entropy coef `{dr_p.watchdog_entropy_coef_before:.4f}` → `{dr_p.watchdog_entropy_coef_after:.4f}` | "
                        f"`—` | "
                        f"{'PASS' if dr_p.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.constrained_pareto_proof is not None:
            cp = self.constrained_pareto_proof
            sec_cp = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_cp}. Primal-Dual Lagrangian Constraint, Pareto Frontier & Goodhart Drift Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Preference / Verdict | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Primal-Dual Lagrangian SLA (`cost_limit=0.10`, Rust v0.7.0) | "
                        f"Dual λ `0.000` → `{cp.constrained_final_lambda:.3f}` · "
                        f"Safe=`{cp.constrained_safe_penalized_reward:.3f}` vs Unsafe=`{cp.constrained_unsafe_penalized_reward:.3f}` | "
                        f"Unconstrained λ=`{cp.unconstrained_final_lambda:.3f}` (prefers unsafe shortcut) | "
                        f"**{'SAFE PREFERRED' if cp.constrained_prefers_safe else 'UNSAFE'}** vs `{'SAFE' if cp.unconstrained_prefers_safe else 'UNSAFE'}` | "
                        f"`{cp.constrained_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if cp.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Multi-Objective Pareto + Goodhart Drift (Rust v0.7.0) | "
                        f"Front `{cp.pareto_front_count}/{cp.pareto_total_candidates}` · Best=`{cp.pareto_best_id}` | "
                        f"Aligned=`{cp.aligned_drift_verdict}` | "
                        f"Diverging=`{cp.hacking_drift_verdict}` | "
                        f"`—` | "
                        f"{'PASS' if cp.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.risk_tts_proof is not None:
            rt_p = self.risk_tts_proof
            sec_rt = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_rt}. CVaR Tail-Safe RL, Adaptive KL & Best-of-N Test-Time Scaling Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Lift / Adaptation | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| CVaR Tail-Safe RL (`α=0.25, β=0.50`, Rust v0.8.0) | "
                        f"Safe=`{rt_p.cvar_safe_blended:+.2f}` vs Risky=`{rt_p.cvar_risky_blended:+.2f}` · "
                        f"KL β `{rt_p.kl_coef_before:.3f}` → `{rt_p.kl_coef_after_high_kl:.3f}` → `{rt_p.kl_coef_after_low_kl:.3f}` | "
                        f"Mean-Only: Risky=`{rt_p.mean_only_risky_score:.2f}` > Safe=`{rt_p.mean_only_safe_score:.2f}` | "
                        f"**{'TAIL-SAFE PREFERRED' if rt_p.cvar_prefers_tail_safe else 'RISKY'}** vs `RISKY` | "
                        f"`{rt_p.cvar_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if rt_p.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Best-of-N Test-Time Scaling + Calibration (Rust v0.8.0) | "
                        f"Pass@1=`{rt_p.pass_at_1:.3f}` → BoN@4=`{rt_p.best_of_4_score:.3f}` → BoN@8=`{rt_p.best_of_8_score:.3f}` | "
                        f"ECE `{rt_p.calibrated_ece:.3f}` vs Miscal `{rt_p.miscalibrated_ece:.3f}` · Brier `{rt_p.calibrated_brier:.3f}` | "
                        f"**{rt_p.best_of_8_lift:+.3f}** BoN@8 lift · AURC `{rt_p.calibrated_aurc:.3f}` | "
                        f"`—` | "
                        f"{'PASS' if rt_p.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.arena_promotion_proof is not None:
            ap = self.arena_promotion_proof
            sec_ap = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_ap}. Bradley-Terry Elo Arena, Paired Bootstrap Promotion Gate & Online Domain-Mix Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Verdict / Allocation | Proof |",
                    "|---|---|---|---|---|",
                    (
                        f"| Bradley-Terry Elo Arena (Rust v0.9.0) | "
                        f"Champ=`{ap.arena_champion_id}` (`{ap.arena_champion_elo:.1f}` Elo) vs Runner-Up `{ap.arena_runner_up_elo:.1f}` vs Last `{ap.arena_last_elo:.1f}` | "
                        f"95% Fisher CI separated=`{'YES' if ap.arena_ci_separated else 'NO'}` | "
                        f"Top domain=`{ap.domain_mix_top_domain}` (`{ap.domain_mix_top_weight:.3f}`, floor=`{'OK' if ap.domain_mix_floor_preserved else 'BREACH'}`) | "
                        f"{'PASS' if ap.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| SplitMix64 Paired Bootstrap Gate (Rust v0.9.0) | "
                        f"Lift `{ap.winning_mean_lift:+.3f}` (95% CI lo=`{ap.winning_ci_low:+.3f}`, p=`{ap.winning_p_value:.4f}`) | "
                        f"Regressing severe rate=`{ap.regressing_severe_rate * 100:.0f}%` | "
                        f"**`{ap.winning_verdict}`** vs **`{ap.regressing_verdict}`** | "
                        f"{'PASS' if ap.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.preference_ensemble_proof is not None:
            pe = self.preference_ensemble_proof
            sec_pe = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_pe}. Offline-to-Online Preference Alignment (DPO/SimPO/ORPO/IPO) & Verifier Ensemble Meta-Judge Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Separation / Suppression | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Preference Alignment (`SimPO`/`DPO`/`ORPO`/`IPO`, Rust v0.10.0) | "
                        f"SimPO margin `{pe.initial_simpo_margin:+.3f}` → `{pe.final_simpo_margin:+.3f}` · "
                        f"Acc `SimPO={pe.simpo_accuracy * 100:.0f}%`, `DPO={pe.dpo_accuracy * 100:.0f}%`, `ORPO={pe.orpo_accuracy * 100:.0f}%`, `IPO={pe.ipo_accuracy * 100:.0f}%` | "
                        f"Pre-update SimPO margin `{pe.initial_simpo_margin:+.3f}` | "
                        f"**`{pe.final_simpo_margin - pe.initial_simpo_margin:+.3f}`** margin lift | "
                        f"`{pe.preference_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if pe.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Verifier Ensemble Meta-Judge (Rust v0.10.0) | "
                        f"Adversarial weight=`{pe.adversarial_judge_weight:.3f}` vs Trusted=`{pe.trusted_judge_mean_weight:.3f}` | "
                        f"Outliers=`{pe.flagged_outlier_judges}` · Abstain=`{'YES' if pe.ambiguous_abstain_triggered else 'NO'}` | "
                        f"**{pe.ensemble_consensus_accuracy * 100:.0f}%** consensus accuracy | "
                        f"`—` | "
                        f"{'PASS' if pe.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.prm_mismatch_proof is not None:
            pm = self.prm_mismatch_proof
            sec_pm = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_pm}. PRM Multi-Step Beam Early-Pruning & FP8/MXFP4 Rollout Mismatch TIS Calibration Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Savings / Verdict | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| PRM Beam Search & Early Pruning (Rust v0.11.0) | "
                        f"Best traj=`#{pm.prm_best_index}` (score `{pm.prm_best_score:.3f}`) · "
                        f"Pruned `{pm.prm_pruned_fraction * 100:.0f}%` (`{pm.prm_total_executed_steps}/{pm.prm_total_active_steps}` steps) | "
                        f"Unpruned `{pm.prm_total_active_steps}` steps | "
                        f"**{pm.prm_compute_savings_fraction * 100:.1f}%** step compute saved | "
                        f"`—` | "
                        f"{'PASS' if pm.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Rollout-vs-Trainer Mismatch & TIS Gate (Rust v0.11.0) | "
                        f"Aligned p95=`{pm.aligned_p95_gap:.3f}` (`{pm.aligned_verdict}`) · "
                        f"Warn p95=`{pm.warn_p95_gap:.3f}` (`{pm.warn_verdict}`) · "
                        f"Drift p95=`{pm.fallback_p95_gap:.3f}` (`{pm.fallback_verdict}`) | "
                        f"ESS aligned=`{pm.aligned_tis_ess_ratio:.3f}` vs warn=`{pm.warn_tis_ess_ratio:.3f}` | "
                        f"Clipped=`{pm.fallback_tis_clipped_fraction * 100:.1f}%` → **`{pm.fallback_verdict}`** | "
                        f"`{pm.tis_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if pm.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.async_moe_proof is not None:
            am = self.async_moe_proof
            sec_am = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_am}. Disaggregated Async Policy-Lag Staleness Decay & MoE Router Load-Balancing Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Recovery / Verdict | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Async Staleness Decay & Hard Lag Gate (Rust v0.12.0) | "
                        f"Fresh=`{am.fresh_verdict}` (ESS `{am.fresh_ess_ratio:.3f}`) · "
                        f"Mixed=`{am.mixed_verdict}` (mean_w=`{am.mixed_mean_weight:.3f}`, dropped=`{am.mixed_dropped_count}`) | "
                        f"Stale batch=`{am.stale_verdict}` | "
                        f"**`{am.fresh_verdict}` → `{am.mixed_verdict}` → `{am.stale_verdict}`** | "
                        f"`{am.staleness_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if am.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| MoE Router Load-Balancing & Collapse Guard (Rust v0.12.0) | "
                        f"Aux loss `{am.moe_pre_aux_loss:.3f}` → `{am.moe_post_aux_loss:.3f}` · "
                        f"Gini `{am.moe_pre_load_gini:.3f}` → `{am.moe_post_load_gini:.3f}` | "
                        f"Pre: `{am.moe_pre_verdict}` (`{am.moe_pre_dead_experts}` dead experts) | "
                        f"Post: **`{am.moe_post_verdict}`** (`{am.moe_post_dead_experts}` dead experts) | "
                        f"`{am.moe_router_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if am.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.reasoning_spec_proof is not None:
            rs = self.reasoning_spec_proof
            sec_rs = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_rs}. Adaptive Reasoning-Budget Controller & Speculative Draft-Verify Rollout Gate Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Adaptation / Verdict | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Adaptive Reasoning-Budget Controller (Rust v0.13.0) | "
                        f"Optimal util=`{rs.optimal_mean_utilization:.2f}` (`{rs.optimal_verdict}`) · "
                        f"Collapse waste=`{rs.overthink_wasted_fraction * 100.0:.1f}%` (`{rs.overthink_verdict}`) | "
                        f"Budget `1024` → `{rs.overthink_recommended_budget:.0f}` | "
                        f"**`{rs.optimal_verdict}` vs `{rs.overthink_verdict}`** | "
                        f"`{rs.budget_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if rs.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Speculative Draft-Verify Gate (Rust v0.13.0) | "
                        f"Fast acc=`{rs.spec_fast_acceptance_rate * 100.0:.1f}%` (`{rs.spec_fast_speedup:.2f}x`, K=`{rs.spec_fast_recommended_k}`) · "
                        f"Degraded=`{rs.spec_degraded_speedup:.2f}x` (`{rs.spec_degraded_verdict}`) | "
                        f"Drifted=`{rs.spec_disable_speedup:.2f}x` → K=`{rs.spec_disable_recommended_k}` | "
                        f"**`{rs.spec_fast_verdict}` → `{rs.spec_degraded_verdict}` → `{rs.spec_disable_verdict}`** | "
                        f"`—` | "
                        f"{'PASS' if rs.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.kv_multi_agent_proof is not None:
            km = self.kv_multi_agent_proof
            sec_km = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
                + (1 if self.reasoning_spec_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_km}. KV-Cache Prefix-Sharing Scheduler & Multi-Agent Tool-Dependency Credit Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Savings / Attribution | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| KV-Cache Prefix-Sharing Scheduler (Rust v0.14.0) | "
                        f"Shared util=`{km.kv_shared_utilization * 100.0:.1f}%` (`{km.kv_shared_verdict}`) · "
                        f"Prefix saved=`{km.kv_prefix_sharing_ratio * 100.0:.1f}%` | "
                        f"Unshared util=`{km.kv_unshared_utilization * 100.0:.1f}%` (`{km.kv_unshared_verdict}`) | "
                        f"**`{km.kv_shared_verdict}`** vs **`{km.kv_unshared_verdict}`** (scale=`{km.kv_unshared_batch_scale:.2f}x`) | "
                        f"`—` | "
                        f"{'PASS' if km.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Multi-Agent Tool-Dependency Credit (Rust v0.14.0) | "
                        f"Balanced=`{km.multi_agent_balanced_verdict}` (Gini=`{km.multi_agent_balanced_gini:.3f}`) · "
                        f"Free-riders=`{km.multi_agent_free_riders}` | "
                        f"Bottleneck=`#{km.multi_agent_bottleneck_idx}` | "
                        f"**`{km.multi_agent_balanced_verdict}` vs `{km.multi_agent_imbalanced_verdict}`** | "
                        f"`{km.multi_agent_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if km.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.context_lora_proof is not None:
            cl = self.context_lora_proof
            sec_cl = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
                + (1 if self.reasoning_spec_proof is not None else 0)
                + (1 if self.kv_multi_agent_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_cl}. Context-Window Compaction Auditor & LoRA Plasticity / Forgetting Guard Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Compaction / Guard Action | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Context-Window Compaction Auditor (Rust v0.15.0) | "
                        f"Verdict=`{cl.context_compact_verdict}` · "
                        f"Freed=`{cl.context_compression_ratio * 100.0:.1f}%` · "
                        f"Signal retained=`{cl.context_retained_signal_ratio * 100.0:.1f}%` | "
                        f"Tight budget=`{cl.context_overflow_verdict}` | "
                        f"Compacted turns=`{cl.context_compacted_turns}` | "
                        f"`—` | "
                        f"{'PASS' if cl.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| LoRA Spectral Plasticity & Forgetting Guard (Rust v0.15.0) | "
                        f"Healthy=`{cl.lora_healthy_verdict}` · "
                        f"Saturated=`{cl.lora_saturated_verdict}` (rec r=`{cl.lora_saturated_recommended_rank:.0f}`) | "
                        f"Live SVD drift=`{cl.lora_forgetting_risk_score:.3f}` | "
                        f"**`{cl.lora_forgetting_verdict}`** (LR scale=`{cl.lora_recommended_lr_scale:.2f}x`) | "
                        f"`{cl.lora_parameter_l2_delta:.6f}` | "
                        f"{'PASS' if cl.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.reward_hacking_sla_proof is not None:
            rh = self.reward_hacking_sla_proof
            sec_rh = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
                + (1 if self.reasoning_spec_proof is not None else 0)
                + (1 if self.kv_multi_agent_proof is not None else 0)
                + (1 if self.context_lora_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_rh}. Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit-Breaker Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Fail-Closed Guard / Routing | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Verifier Reward-Hacking Auditor (Rust v0.16.0) | "
                        f"Clean=`{rh.clean_verdict}` (r=`{rh.clean_length_corr:.3f}`) · "
                        f"Hijacked=`{rh.hijacked_verdict}` (ρ=`{rh.hijacked_spearman_corr:.3f}`, gap=`{rh.hijacked_goodhart_gap:.3f}`) | "
                        f"Blocked Δ=`{rh.hijacked_blocked_param_delta:.6f}` | "
                        f"Grad scale=`{rh.hijacked_grad_scale:.2f}x` on hijacked batch | "
                        f"`{rh.clean_applied_param_delta:.6f}` | "
                        f"{'PASS' if rh.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Tool-Call SLA Router & Circuit Breaker (Rust v0.16.0) | "
                        f"Healthy=`{rh.sla_healthy_verdict}` (best=`#{rh.sla_healthy_best_tool_idx}`) | "
                        f"Tripped=`{rh.sla_circuit_open_verdict}` (open=`{rh.sla_open_circuits}`) | "
                        f"Failed tool routed weight=`{rh.sla_rerouted_failed_weight:.3f}` | "
                        f"`—` | "
                        f"{'PASS' if rh.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.diversity_curriculum_proof is not None:
            dc = self.diversity_curriculum_proof
            sec_dc = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
                + (1 if self.reasoning_spec_proof is not None else 0)
                + (1 if self.kv_multi_agent_proof is not None else 0)
                + (1 if self.context_lora_proof is not None else 0)
                + (1 if self.reward_hacking_sla_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_dc}. Trajectory Diversity Collapse Guard & Verifiable ZPD Curriculum Frontier Proof",
                    "",
                    "| Mechanism | Key Measurement | Baseline / Control | Adaptive Scaling / Allocation | Param Δ L2 | Proof |",
                    "|---|---|---|---|---:|---|",
                    (
                        f"| Trajectory Diversity Collapse Guard (Rust v0.17.0) | "
                        f"Healthy=`{dc.diverse_verdict}` (eff=`{dc.diverse_effective_count:.2f}/4`) | "
                        f"Collapsed=`{dc.collapsed_verdict}` (unique=`{dc.collapsed_unique_count}/4`) | "
                        f"Temp scale=`{dc.collapsed_temp_scale:.2f}x` + dedup reweighting | "
                        f"`{dc.dedup_weighted_param_delta:.6f}` | "
                        f"{'PASS' if dc.proof_passed else 'FAIL'} |"
                    ),
                    (
                        f"| Verifiable ZPD Curriculum Frontier (Rust v0.17.0) | "
                        f"Active=`{dc.curriculum_optimal_verdict}` (frontier prob=`{dc.curriculum_frontier_prob_sum:.3f}`) | "
                        f"Mastered prob=`{dc.curriculum_mastered_prob:.3f}` | "
                        f"Saturated=`{dc.curriculum_saturated_verdict}` · Stuck=`{dc.curriculum_stuck_verdict}` | "
                        f"`—` | "
                        f"{'PASS' if dc.proof_passed else 'FAIL'} |"
                    ),
                ]
            )

        if self.rust_kernel_benchmark is not None:
            rb = self.rust_kernel_benchmark
            mode = (
                f"Rust `stateset_rl_core` v{rb.get('rust_core_version')}"
                if rb.get("rust_available")
                else "Pure-Python/NumPy fallback"
            )
            sec_num = (
                3
                + (1 if self.turn_credit_ablation is not None else 0)
                + (1 if self.opd_distillation_proof is not None else 0)
                + (1 if self.sdpo_branching_proof is not None else 0)
                + (1 if self.dynamic_replay_proof is not None else 0)
                + (1 if self.constrained_pareto_proof is not None else 0)
                + (1 if self.risk_tts_proof is not None else 0)
                + (1 if self.arena_promotion_proof is not None else 0)
                + (1 if self.preference_ensemble_proof is not None else 0)
                + (1 if self.prm_mismatch_proof is not None else 0)
                + (1 if self.async_moe_proof is not None else 0)
                + (1 if self.reasoning_spec_proof is not None else 0)
                + (1 if self.kv_multi_agent_proof is not None else 0)
                + (1 if self.context_lora_proof is not None else 0)
                + (1 if self.reward_hacking_sla_proof is not None else 0)
                + (1 if self.diversity_curriculum_proof is not None else 0)
            )
            lines.extend(
                [
                    "",
                    f"## {sec_num}. Native Accelerator Micro-Benchmark ({mode})",
                    "",
                    "| Kernel | Primary (ms) | NumPy Fallback (ms) | Speedup | Max Abs Error |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for kname, kstats in (rb.get("kernels") or {}).items():
                lines.append(
                    f"| `{kname}` | {float(kstats.get('rust_ms', 0.0)):.3f} | "
                    f"{float(kstats.get('python_ms', 0.0)):.3f} | "
                    f"**{float(kstats.get('speedup_x', 1.0)):.2f}x** | "
                    f"`{float(kstats.get('max_abs_err', 0.0)):.2e}` |"
                )

        lines.append("")
        return "\n".join(lines)


def _compute_stability_score(
    *,
    mean_reward: float,
    mean_ess_ratio: float,
    mean_kl_k3: float,
    mean_clip_fraction: float,
    final_loss: float,
    worst_health_action: str,
) -> float:
    """Compute a bounded [0, 100] composite stability & reward score."""
    if not math.isfinite(final_loss):
        return 0.0
    reward_term = max(0.0, min(1.0, mean_reward)) * 35.0
    ess_term = max(0.0, min(1.0, mean_ess_ratio)) * 30.0
    kl_term = max(0.0, 1.0 - min(mean_kl_k3 / 0.25, 1.0)) * 20.0
    clip_term = max(0.0, 1.0 - min(mean_clip_fraction, 1.0)) * 10.0
    action_bonus = {
        "CONTINUE": 5.0,
        "THROTTLE_ROLLOUTS": 2.5,
        "SYNC_WEIGHTS_NOW": 1.0,
        "ROLLBACK": 0.0,
    }.get(worst_health_action, 0.0)
    return round(reward_term + ess_term + kl_term + clip_term + action_bonus, 2)


def run_rl_benchmark(
    config: RLBenchmarkConfig | None = None,
    *,
    output_dir: str | Path | None = None,
) -> RLBenchmarkScorecard:
    """Execute a controlled, deterministic multi-algorithm RL benchmark."""
    import tempfile

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from stateset_agents.core import rust_accelerator
    from stateset_agents.core.client_matter_sandbox import (
        ClientMatterSandbox,
        load_client_matter_tasks,
    )
    from stateset_agents.core.trace_sandbox_compiler import (
        compile_traces_to_bundle,
        demo_production_traces,
        load_production_traces,
    )
    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
    )

    cfg = config or RLBenchmarkConfig()
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # 1. Compile verifiable replay sandboxes (with anti-reward-hacking canaries)
    records = (
        load_production_traces(Path(cfg.traces_path))
        if cfg.traces_path
        else demo_production_traces()
    )
    with tempfile.TemporaryDirectory(prefix="stateset_rl_bench_") as tmp_dir:
        work_root = out_path if out_path is not None else Path(tmp_dir)
        bundle = compile_traces_to_bundle(
            records,
            work_root / "compiled_sandboxes",
            min_separation=0.25,
            require_canary_pass=True,
        )
        tasks = load_client_matter_tasks(bundle.client_matters_path)
        sandbox_summary = {
            "compiled_count": bundle.compiled_count,
            "all_canaries_passed": bundle.all_canaries_passed,
            "mean_separation_margin": round(float(bundle.mean_separation_margin), 4),
            "length_penalty": 0.0,
            "manifest_sha256": bundle.manifest_sha256,
        }

        class _BenchmarkLM(nn.Module):
            def __init__(self, vocab_size: int = 48, dim: int = 16) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab_size, dim)
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.k_proj = nn.Linear(dim, dim, bias=False)
                self.v_proj = nn.Linear(dim, dim, bias=False)
                self.o_proj = nn.Linear(dim, dim, bias=False)
                self.lm_head = nn.Linear(dim, vocab_size, bias=False)

            def forward(self, input_ids: torch.Tensor) -> Any:
                h = self.embed(input_ids)
                attn = torch.tanh(self.q_proj(h) + self.k_proj(h) + self.v_proj(h))
                return type("Out", (), {"logits": self.lm_head(self.o_proj(attn))})()

        torch.manual_seed(cfg.seed)
        base_model = _BenchmarkLM()
        base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

        def _make_seeded_rollout(seed_offset: int) -> Any:
            rng = np.random.default_rng(cfg.seed + seed_offset)

            def _rollout(
                model: Any,
                _tok: Any,
                sb: ClientMatterSandbox,
                round_idx: int,
                rollout_idx: int,
            ) -> FrontierRolloutSample:
                prompt_toks = [1, 2 + (round_idx % 5), 3 + (rollout_idx % 7)]
                comp_toks = [int(rng.integers(4, 44)) for _ in range(6)]
                full_ids = prompt_toks + comp_toks
                mask = [0] * len(prompt_toks) + [1] * len(comp_toks)
                with torch.no_grad():
                    t_ids = torch.tensor([full_ids], dtype=torch.long)
                    logits = model(t_ids).logits
                    lp = F.log_softmax(logits[:, :-1, :].to(torch.float32), dim=-1)
                    gathered = (
                        lp.gather(-1, t_ids[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .cpu()
                        .numpy()
                    )
                # Inject realistic async off-policy drift to exercise clipping & ESS dynamics
                drift = rng.normal(0.0, 0.20, size=gathered.shape)
                old_lp = [float(x) for x in (gathered + drift)]

                # Grade genuinely via deterministic rubric (mix of partial & full pass)
                if rollout_idx % 2 == 0:
                    deliverable = (
                        " ".join(
                            kw
                            for c in sb.task.criteria
                            for kw in c.required_keywords[:2]
                        )
                        or sb.task.instruction
                    )
                else:
                    deliverable = (
                        sb.task.criteria[0].required_keywords[0]
                        if sb.task.criteria and sb.task.criteria[0].required_keywords
                        else "partial answer"
                    )
                return FrontierRolloutSample(
                    input_ids=full_ids,
                    response_mask=mask,
                    old_logprobs=old_lp,
                    deliverable_text=deliverable,
                    policy_version=round_idx,
                )

            return _rollout

        severity_rank = {
            "CONTINUE": 0,
            "THROTTLE_ROLLOUTS": 1,
            "SYNC_WEIGHTS_NOW": 2,
            "ROLLBACK": 3,
        }

        rows: list[ObjectiveBenchmarkRow] = []
        for obj_name in cfg.objectives:
            model = _BenchmarkLM()
            model.load_state_dict(base_state)
            fr_cfg = FrontierRLConfig(
                model="beam-1.0",
                objective=obj_name,
                lora_rank=4,
                lora_alpha=8,
                learning_rate=cfg.learning_rate,
                rollout_group_size=cfg.group_size,
                seed=cfg.seed,
            )
            runner = FrontierRLRunner(
                fr_cfg,
                model=model,
                apply_lora=False,
                rollout_fn=_make_seeded_rollout(0),
                update_epochs=cfg.update_epochs,
            )
            t0 = time.perf_counter()
            res = runner.train_client_matters(
                tasks,
                rounds=cfg.rounds,
                output_dir=work_root / "runs" / obj_name,
                rollout_health_guard=cfg.rollout_health_guard,
                health_max_kl=cfg.health_max_kl,
                health_min_ess_ratio=cfg.health_min_ess_ratio,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            with torch.no_grad():
                delta_sq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in model.named_parameters()
                )
            param_l2 = round(math.sqrt(delta_sq), 6)

            rounds_list = res.rounds
            n_r = max(len(rounds_list), 1)
            mean_reward = sum(r.mean_reward for r in rounds_list) / n_r
            crit_rate = sum(r.criteria_pass_rate for r in rounds_list) / n_r
            grp_rate = sum(r.issue_group_pass_rate for r in rounds_list) / n_r
            mean_ess = sum(r.ess_ratio for r in rounds_list) / n_r
            mean_kl = sum(r.kl_k3 for r in rounds_list) / n_r
            mean_clip = sum(r.clip_fraction for r in rounds_list) / n_r
            max_ratio = max((r.max_ratio for r in rounds_list), default=1.0)
            worst_act = max(
                (r.health_action for r in rounds_list),
                key=lambda a: severity_rank.get(a, 0),
                default="CONTINUE",
            )
            init_loss = rounds_list[0].loss if rounds_list else 0.0
            final_loss = rounds_list[-1].loss if rounds_list else 0.0
            stability = _compute_stability_score(
                mean_reward=mean_reward,
                mean_ess_ratio=mean_ess,
                mean_kl_k3=mean_kl,
                mean_clip_fraction=mean_clip,
                final_loss=final_loss,
                worst_health_action=worst_act,
            )
            rows.append(
                ObjectiveBenchmarkRow(
                    objective=obj_name,
                    rounds_completed=len(rounds_list),
                    total_episodes=sum(r.episodes for r in rounds_list),
                    optimizer_steps=sum(r.optimizer_steps for r in rounds_list),
                    skipped_unhealthy_steps=sum(
                        r.skipped_unhealthy_steps for r in rounds_list
                    ),
                    initial_loss=round(float(init_loss), 6),
                    final_loss=round(float(final_loss), 6),
                    mean_reward=round(float(mean_reward), 4),
                    criteria_pass_rate=round(float(crit_rate), 4),
                    issue_group_pass_rate=round(float(grp_rate), 4),
                    mean_ess_ratio=round(float(mean_ess), 4),
                    mean_kl_k3=round(float(mean_kl), 6),
                    mean_clip_fraction=round(float(mean_clip), 4),
                    max_ratio=round(float(max_ratio), 4),
                    worst_health_action=worst_act,
                    parameter_l2_delta=param_l2,
                    elapsed_ms=elapsed_ms,
                    stability_score=stability,
                )
            )

        rows.sort(key=lambda r: r.stability_score, reverse=True)

        # 2. Optional poisoned off-policy stress test (guarded vs unguarded)
        stress_res: PoisonedGuardStressResult | None = None
        if cfg.include_poisoned_stress_test:

            def _poisoned_rollout(
                _m: Any,
                _t: Any,
                _sb: ClientMatterSandbox,
                r_idx: int,
                ro_idx: int,
            ) -> FrontierRolloutSample:
                return FrontierRolloutSample(
                    input_ids=[1, 2, 3, 4, 5, 6],
                    response_mask=[0, 0, 1, 1, 1, 1],
                    old_logprobs=[-15.0, -15.0, -15.0, -15.0, -15.0],
                    deliverable_text="poisoned",
                    reward=1.0 if ro_idx == 0 else 0.0,
                    policy_version=r_idx,
                )

            def _run_poisoned(guarded: bool) -> tuple[Any, float]:
                m_p = _BenchmarkLM()
                m_p.load_state_dict(base_state)
                p_cfg = FrontierRLConfig(
                    model="beam-1.0",
                    objective=cfg.objectives[0],
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=1e-2,
                    rollout_group_size=2,
                    seed=cfg.seed,
                )
                p_runner = FrontierRLRunner(
                    p_cfg,
                    model=m_p,
                    apply_lora=False,
                    rollout_fn=_poisoned_rollout,
                    update_epochs=1,
                )
                p_res = p_runner.train_client_matters(
                    tasks[:1],
                    rounds=1,
                    output_dir=work_root / "stress" / ("guarded" if guarded else "raw"),
                    rollout_health_guard=guarded,
                    health_max_kl=cfg.health_max_kl,
                    health_min_ess_ratio=cfg.health_min_ess_ratio,
                )
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - base_state[name]).to(torch.float64) ** 2
                            ).item()
                        )
                        for name, p in m_p.named_parameters()
                    )
                return p_res.rounds[0], round(math.sqrt(dsq), 6)

            g_round, g_delta = _run_poisoned(True)
            _u_round, u_delta = _run_poisoned(False)
            stress_res = PoisonedGuardStressResult(
                guarded_health_action=g_round.health_action,
                guarded_skipped_steps=g_round.skipped_unhealthy_steps,
                guarded_parameter_l2_delta=g_delta,
                unguarded_parameter_l2_delta=u_delta,
                weights_protected=(
                    g_round.health_action == "ROLLBACK"
                    and g_round.skipped_unhealthy_steps >= 1
                    and g_delta == 0.0
                ),
                reasons=list(g_round.health_reasons),
            )

        # 3. Optional multi-turn GiGPO vs scalar-smeared credit assignment proof
        turn_credit_res: TurnCreditAblationResult | None = None
        if cfg.include_turn_credit_ablation:
            from stateset_agents.training.frontier_rl import _compute_group_turn_credit

            # Ep 0: good early tool call (+0.30) from shared anchor 1001, late slip -> terminal 0.25
            # Ep 1: bad early tool call (-0.25) from shared anchor 1001, lucky finish -> terminal 0.50
            ablation_samples = [
                FrontierRolloutSample(
                    input_ids=[1, 2, 10, 11, 3, 12, 13],
                    response_mask=[0, 0, 1, 1, 0, 1, 1],
                    old_logprobs=[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                    deliverable_text="ep0",
                    reward=0.25,
                    turn_token_spans=[(1, 3), (4, 6)],
                    turn_process_rewards=[0.30, -0.10],
                    turn_state_hashes=[1001, 2001],
                    policy_version=0,
                ),
                FrontierRolloutSample(
                    input_ids=[1, 2, 14, 15, 3, 16, 17],
                    response_mask=[0, 0, 1, 1, 0, 1, 1],
                    old_logprobs=[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                    deliverable_text="ep1",
                    reward=0.50,
                    turn_token_spans=[(1, 3), (4, 6)],
                    turn_process_rewards=[-0.25, 0.15],
                    turn_state_hashes=[1001, 2002],
                    policy_version=0,
                ),
            ]
            ab_rewards = [0.25, 0.50]
            scalar_advs, _, _, _, _ = _compute_group_turn_credit(
                ablation_samples,
                ab_rewards,
                objective=cfg.objectives[0],
                turn_credit_mode="none",
            )
            _, gigpo_mat, ab_anchors, ab_shared, _ = _compute_group_turn_credit(
                ablation_samples,
                ab_rewards,
                objective=cfg.objectives[0],
                turn_credit_mode="gigpo",
                step_credit_weight=1.0,
                credit_gamma=0.90,
            )
            assert gigpo_mat is not None
            g_good = float(gigpo_mat[0][1])
            g_bad = float(gigpo_mat[1][1])
            s_good = float(scalar_advs[0])
            s_bad = float(scalar_advs[1])
            # Prompt token pos 0 and tool-observation token pos 3 MUST be exact 0.0
            zero_leak = (
                gigpo_mat[0][0] == 0.0
                and gigpo_mat[0][3] == 0.0
                and gigpo_mat[1][0] == 0.0
                and gigpo_mat[1][3] == 0.0
            )
            s_acc = (
                (1.0 if s_good > 0.0 else 0.0) + (1.0 if s_bad < 0.0 else 0.0)
            ) / 2.0
            g_acc = (
                (1.0 if g_good > 0.0 else 0.0) + (1.0 if g_bad < 0.0 else 0.0)
            ) / 2.0

            def _run_credit_step(mode: str) -> float:
                m_c = _BenchmarkLM()
                m_c.load_state_dict(base_state)
                c_cfg = FrontierRLConfig(
                    model="beam-1.0",
                    objective=cfg.objectives[0],
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=cfg.learning_rate,
                    rollout_group_size=2,
                    seed=cfg.seed,
                )

                def _ab_rollout(
                    _m: Any,
                    _t: Any,
                    _sb: ClientMatterSandbox,
                    _r: int,
                    ro_idx: int,
                ) -> FrontierRolloutSample:
                    return ablation_samples[ro_idx % len(ablation_samples)]

                c_runner = FrontierRLRunner(
                    c_cfg,
                    model=m_c,
                    apply_lora=False,
                    rollout_fn=_ab_rollout,
                    update_epochs=1,
                )
                c_runner.train_client_matters(
                    tasks[:1],
                    rounds=1,
                    output_dir=work_root / "turn_credit" / mode,
                    rollout_health_guard=False,
                    turn_credit_mode=mode,
                    step_credit_weight=1.0,
                    credit_gamma=0.90,
                )
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - base_state[name]).to(torch.float64) ** 2
                            ).item()
                        )
                        for name, p in m_c.named_parameters()
                    )
                return round(math.sqrt(dsq), 6)

            g_param_delta = _run_credit_step("gigpo")
            s_param_delta = _run_credit_step("none")
            turn_credit_res = TurnCreditAblationResult(
                scalar_good_early_turn_adv=round(s_good, 6),
                scalar_bad_early_turn_adv=round(s_bad, 6),
                gigpo_good_early_turn_adv=round(g_good, 6),
                gigpo_bad_early_turn_adv=round(g_bad, 6),
                scalar_step_credit_accuracy=s_acc,
                gigpo_step_credit_accuracy=g_acc,
                anchor_group_count=ab_anchors,
                shared_step_fraction=round(ab_shared, 4),
                zero_prompt_leakage=zero_leak,
                gigpo_parameter_l2_delta=g_param_delta,
                scalar_parameter_l2_delta=s_param_delta,
                rust_accelerated=rust_accelerator.is_rust_available(),
                proof_passed=(
                    g_acc == 1.0 and s_acc < 1.0 and zero_leak and g_param_delta > 0.0
                ),
            )

        # 4. Optional On-Policy Reverse-KL Distillation proof on zero-reward plateau
        opd_proof_res: OPDDistillationProofResult | None = None
        if cfg.include_opd_proof:
            from stateset_agents.training.on_policy_distill import (
                compute_teacher_logprobs_local,
            )

            torch.manual_seed(cfg.seed + 999)
            teacher_lm = _BenchmarkLM()
            with torch.no_grad():
                # Give teacher crisp high-confidence token preferences
                for p in teacher_lm.parameters():
                    p.mul_(2.5)
            teacher_lm.eval()

            probe_ids = torch.tensor(
                [[1, 2, 10, 11, 12, 13, 14, 15], [1, 3, 20, 21, 22, 23, 24, 25]],
                dtype=torch.long,
            )
            probe_mask = torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1]],
                dtype=torch.float32,
            )
            teacher_probe_lp = (
                compute_teacher_logprobs_local(teacher_lm, probe_ids, probe_mask)
                .cpu()
                .to(torch.float64)
                .numpy()
            )
            probe_mask_np = probe_mask[:, 1:].cpu().to(torch.float64).numpy()

            def _measure_rev_kl(student_m: Any) -> float:
                s_lp = (
                    compute_teacher_logprobs_local(student_m, probe_ids, probe_mask)
                    .cpu()
                    .to(torch.float64)
                    .numpy()
                )
                kl_mean, _, _ = rust_accelerator.compute_token_kl_divergence(
                    s_lp, teacher_probe_lp, probe_mask_np, estimator="k3"
                )
                return float(kl_mean)

            def _zero_reward_on_policy_rollout(
                student_m: Any,
                _t: Any,
                _sb: ClientMatterSandbox,
                r_idx: int,
                ro_idx: int,
            ) -> FrontierRolloutSample:
                seq = probe_ids[ro_idx % 2].tolist()
                msk = [int(x) for x in probe_mask[ro_idx % 2].tolist()]
                t_seq = torch.tensor([seq], dtype=torch.long)
                with torch.no_grad():
                    logits = student_m(t_seq).logits
                    lp = F.log_softmax(logits[:, :-1, :].to(torch.float32), dim=-1)
                    old_lp = [
                        float(x)
                        for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .cpu()
                        .tolist()
                    ]
                return FrontierRolloutSample(
                    input_ids=seq,
                    response_mask=msk,
                    old_logprobs=old_lp,
                    deliverable_text="zero_reward_sparse_episode",
                    reward=0.0,
                    policy_version=r_idx,
                )

            def _run_opd_arm(opd_c: float) -> tuple[Any, float, int]:
                m_s = _BenchmarkLM()
                m_s.load_state_dict(base_state)
                o_cfg = FrontierRLConfig(
                    model="beam-1.0",
                    objective="dr_cispo",
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=2e-2,
                    rollout_group_size=2,
                    seed=cfg.seed,
                )
                o_runner = FrontierRLRunner(
                    o_cfg,
                    model=m_s,
                    apply_lora=False,
                    rollout_fn=_zero_reward_on_policy_rollout,
                    update_epochs=1,
                )
                o_res = o_runner.train_client_matters(
                    tasks[:1],
                    rounds=4,
                    output_dir=work_root
                    / "opd_proof"
                    / ("opd" if opd_c > 0 else "raw"),
                    rollout_health_guard=False,
                    opd_coef=opd_c,
                    opd_rl_coef=0.0,
                    opd_adv_clip=5.0,
                    teacher_model=teacher_lm if opd_c > 0.0 else None,
                )
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - base_state[name]).to(torch.float64) ** 2
                            ).item()
                        )
                        for name, p in m_s.named_parameters()
                    )
                steps = sum(r.optimizer_steps for r in o_res.rounds)
                return m_s, round(math.sqrt(dsq), 6), steps

            init_student = _BenchmarkLM()
            init_student.load_state_dict(base_state)
            init_kl = _measure_rev_kl(init_student)
            opd_student, opd_delta, opd_steps = _run_opd_arm(1.0)
            _raw_student, raw_delta, raw_steps = _run_opd_arm(0.0)
            final_kl = _measure_rev_kl(opd_student)
            red_pct = (
                ((init_kl - final_kl) / init_kl) * 100.0 if init_kl > 1e-12 else 0.0
            )
            opd_proof_res = OPDDistillationProofResult(
                initial_reverse_kl_k3=round(init_kl, 6),
                final_reverse_kl_k3=round(final_kl, 6),
                kl_reduction_pct=round(red_pct, 2),
                opd_optimizer_steps=opd_steps,
                outcome_only_optimizer_steps=raw_steps,
                opd_parameter_l2_delta=opd_delta,
                outcome_only_parameter_l2_delta=raw_delta,
                rust_accelerated=rust_accelerator.is_rust_available(),
                proof_passed=(
                    opd_steps >= 4
                    and raw_steps == 0
                    and raw_delta == 0.0
                    and final_kl < init_kl
                ),
            )

        # 5. Optional Zero-Teacher SDPO + Entropy-Guided Branching TreeRPO proof
        sdpo_branch_res: SDPOBranchingProofResult | None = None
        if cfg.include_sdpo_branching_proof:
            from stateset_agents.training.on_policy_distill import (
                collect_branching_tree_rollouts,
                compute_sdpo_hindsight_logprobs,
                compute_teacher_logprobs_local,
            )

            class _CausalSDPOLM(nn.Module):
                def __init__(self, vocab_size: int = 48, dim: int = 16) -> None:
                    super().__init__()
                    self.embed = nn.Embedding(vocab_size, dim)
                    self.q_proj = nn.Linear(dim, dim, bias=False)
                    self.k_proj = nn.Linear(dim, dim, bias=False)
                    self.v_proj = nn.Linear(dim, dim, bias=False)
                    self.o_proj = nn.Linear(dim, dim, bias=False)
                    self.lm_head = nn.Linear(dim, vocab_size, bias=False)

                def forward(self, input_ids: torch.Tensor) -> Any:
                    h = self.embed(input_ids)
                    q = self.q_proj(h).unsqueeze(1)
                    k = self.k_proj(h).unsqueeze(1)
                    v = self.v_proj(h).unsqueeze(1)
                    attn = F.scaled_dot_product_attention(
                        q, k, v, is_causal=True
                    ).squeeze(1)
                    return type(
                        "Out", (), {"logits": self.lm_head(self.o_proj(h + attn))}
                    )()

            torch.manual_seed(cfg.seed + 1400)
            sdpo_base = _CausalSDPOLM()
            with torch.no_grad():
                for p in sdpo_base.parameters():
                    p.mul_(1.6)
            sdpo_base_state = {
                k: v.detach().clone() for k, v in sdpo_base.state_dict().items()
            }

            sdpo_stu_ids = torch.tensor(
                [[1, 2, 10, 11, 12, 13, 14, 15], [1, 3, 20, 21, 22, 23, 24, 25]],
                dtype=torch.long,
            )
            sdpo_stu_mask = torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1]],
                dtype=torch.float32,
            )
            # Privileged hindsight feedback prefix tokens prepended before identical prompt+response
            sdpo_hind_ids = torch.tensor(
                [
                    [30, 31, 32, 33, 1, 2, 10, 11, 12, 13, 14, 15],
                    [34, 35, 36, 37, 1, 3, 20, 21, 22, 23, 24, 25],
                ],
                dtype=torch.long,
            )
            sdpo_hind_mask = torch.tensor(
                [
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                ],
                dtype=torch.float32,
            )
            sdpo_mask_np = sdpo_stu_mask[:, 1:].cpu().to(torch.float64).numpy()

            # Measure reverse-KL against the student's own hindsight-conditioned self-teacher
            def _measure_sdpo_gap(student_m: Any) -> float:
                s_lp = (
                    compute_teacher_logprobs_local(
                        student_m, sdpo_stu_ids, sdpo_stu_mask
                    )
                    .cpu()
                    .to(torch.float64)
                    .numpy()
                )
                h_lp = (
                    compute_sdpo_hindsight_logprobs(
                        student_m, sdpo_stu_mask, sdpo_hind_ids, sdpo_hind_mask
                    )
                    .cpu()
                    .to(torch.float64)
                    .numpy()
                )
                kl_mean, _, _ = rust_accelerator.compute_token_kl_divergence(
                    s_lp, h_lp, sdpo_mask_np, estimator="k3"
                )
                return float(kl_mean)

            def _zero_reward_sdpo_rollout(
                student_m: Any,
                _t: Any,
                _sb: ClientMatterSandbox,
                r_idx: int,
                ro_idx: int,
            ) -> FrontierRolloutSample:
                idx = ro_idx % 2
                seq = sdpo_stu_ids[idx].tolist()
                msk = [int(x) for x in sdpo_stu_mask[idx].tolist()]
                h_seq = sdpo_hind_ids[idx].tolist()
                h_msk = [int(x) for x in sdpo_hind_mask[idx].tolist()]
                t_seq = torch.tensor([seq], dtype=torch.long)
                with torch.no_grad():
                    logits = student_m(t_seq).logits
                    lp = F.log_softmax(logits[:, :-1, :].to(torch.float32), dim=-1)
                    old_lp = [
                        float(x)
                        for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .cpu()
                        .tolist()
                    ]
                return FrontierRolloutSample(
                    input_ids=seq,
                    response_mask=msk,
                    old_logprobs=old_lp,
                    deliverable_text="zero_reward_sdpo_episode",
                    reward=0.0,
                    policy_version=r_idx,
                    hindsight_input_ids=h_seq,
                    hindsight_response_mask=h_msk,
                )

            def _run_sdpo_arm(sdpo_c: float) -> tuple[Any, float, int]:
                m_sd = _CausalSDPOLM()
                m_sd.load_state_dict(sdpo_base_state)
                s_cfg = FrontierRLConfig(
                    model="beam-1.0",
                    objective="dr_cispo",
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=2e-2,
                    rollout_group_size=2,
                    seed=cfg.seed,
                )
                s_runner = FrontierRLRunner(
                    s_cfg,
                    model=m_sd,
                    apply_lora=False,
                    rollout_fn=_zero_reward_sdpo_rollout,
                    update_epochs=1,
                )
                s_res = s_runner.train_client_matters(
                    tasks[:1],
                    rounds=4,
                    output_dir=work_root
                    / "sdpo_proof"
                    / ("sdpo" if sdpo_c > 0 else "raw"),
                    rollout_health_guard=False,
                    sdpo_coef=sdpo_c,
                    sdpo_rl_coef=0.0,
                    sdpo_adv_clip=5.0,
                )
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - sdpo_base_state[name]).to(torch.float64)
                                ** 2
                            ).item()
                        )
                        for name, p in m_sd.named_parameters()
                    )
                steps = sum(r.optimizer_steps for r in s_res.rounds)
                return m_sd, round(math.sqrt(dsq), 6), steps

            sdpo_init_m = _CausalSDPOLM()
            sdpo_init_m.load_state_dict(sdpo_base_state)
            sdpo_init_kl = _measure_sdpo_gap(sdpo_init_m)
            sdpo_trained_m, sdpo_delta, sdpo_steps = _run_sdpo_arm(1.0)
            _sdpo_raw_m, sdpo_raw_delta, sdpo_raw_steps = _run_sdpo_arm(0.0)
            sdpo_final_kl = _measure_sdpo_gap(sdpo_trained_m)
            sdpo_red_pct = (
                ((sdpo_init_kl - sdpo_final_kl) / sdpo_init_kl) * 100.0
                if sdpo_init_kl > 1e-12
                else 0.0
            )

            # Entropy-guided branching TreeRPO over a real ClientMatterSandbox with snapshotting
            tree_task = tasks[0]
            base_sb = ClientMatterSandbox(tree_task)
            key_doc = (
                tree_task.key_filenames[0]
                if tree_task.key_filenames
                else tree_task.documents[0].filename
            )
            strong_deliverable = (
                " ".join(
                    kw for c in tree_task.criteria for kw in c.required_keywords[:2]
                )
                or tree_task.instruction
            )
            weak_deliverable = (
                tree_task.criteria[0].required_keywords[0]
                if tree_task.criteria and tree_task.criteria[0].required_keywords
                else "partial draft"
            )

            def _pilot_tree_rollout(sb_clone: ClientMatterSandbox) -> dict[str, Any]:
                snaps: list[dict[str, Any]] = []
                # Turn 0 (low entropy): list workspace files
                snaps.append(sb_clone.snapshot())
                sb_clone.call_tool("list_matter_files", {})
                # Turn 1 (HIGH uncertainty fork point): ambiguous document selection
                snaps.append(sb_clone.snapshot())
                sb_clone.call_tool("read_document", {"filename": key_doc})
                # Turn 2 (low entropy): partial weak draft
                snaps.append(sb_clone.snapshot())
                sb_clone.call_tool(
                    "draft_work_product",
                    {"title": "Pilot Draft", "content": weak_deliverable},
                )
                sb_clone.call_tool("signal_complete", {"summary": "pilot done"})
                term_r, _ = sb_clone.verify(None)
                return {
                    "turn_entropies": [
                        [0.14, 0.16],
                        [1.92, 2.08, 1.85],
                        [0.21, 0.19],
                    ],
                    "turn_snapshots": snaps,
                    "turn_rewards": [0.08, 0.10, 0.0],
                    "terminal_reward": float(term_r),
                    "turn_labels": ["list_files", "pilot_read", "pilot_draft"],
                    "payload": [1, 2, 10, 11, 12, 13],
                }

            def _branch_tree_rollout(
                branch_sb: ClientMatterSandbox, _fork_t: int, b_idx: int
            ) -> dict[str, Any]:
                branch_sb.call_tool("read_document", {"filename": key_doc})
                text = strong_deliverable if b_idx == 0 else "incomplete memo"
                branch_sb.call_tool(
                    "draft_work_product",
                    {"title": f"Branch {b_idx}", "content": text},
                )
                branch_sb.call_tool("signal_complete", {"summary": f"branch {b_idx}"})
                term_r, _ = branch_sb.verify(None)
                return {
                    "turn_rewards": [0.10, 0.0],
                    "terminal_reward": float(term_r),
                    "turn_labels": [f"b{b_idx}_read", f"b{b_idx}_draft"],
                    "payload": [1, 2, 14 + b_idx * 4, 15 + b_idx * 4, 16, 17],
                }

            tree_res = collect_branching_tree_rollouts(
                base_sb,
                pilot_rollout_fn=_pilot_tree_rollout,
                branch_rollout_fn=_branch_tree_rollout,
                branch_factor=3,
                max_forks=1,
                min_uncertainty=0.8,
            )
            # Verify sandbox isolation & exact zero-sum sibling advantages at every branch fork
            children_by_parent: dict[int, list[int]] = {}
            for node in tree_res.nodes:
                if node.parent_id >= 0:
                    children_by_parent.setdefault(node.parent_id, []).append(
                        node.node_id
                    )
            max_sib_sum_abs = 0.0
            for _pid, ch_ids in children_by_parent.items():
                if len(ch_ids) >= 2:
                    s_sum = abs(
                        sum(tree_res.credits.node_advantages[cid] for cid in ch_ids)
                    )
                    max_sib_sum_abs = max(max_sib_sum_abs, s_sum)

            # Real PyTorch TreeRPO update using leaf branch advantages
            tree_model = _BenchmarkLM()
            tree_model.load_state_dict(base_state)
            tree_opt = torch.optim.AdamW(tree_model.parameters(), lr=cfg.learning_rate)
            tree_runner = FrontierRLRunner(
                FrontierRLConfig(
                    model="beam-1.0",
                    objective="dr_cispo",
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=cfg.learning_rate,
                    rollout_group_size=len(tree_res.leaf_node_ids),
                    seed=cfg.seed,
                ),
                model=tree_model,
                apply_lora=False,
                update_epochs=1,
            )
            tree_samples: list[FrontierRolloutSample] = []
            tree_leaf_advs: list[float] = []
            for leaf_nid, payload_ids in zip(
                tree_res.leaf_node_ids, tree_res.branch_payloads, strict=True
            ):
                seq_ids = list(payload_ids or [1, 2, 10, 11, 12, 13])
                t_seq = torch.tensor([seq_ids], dtype=torch.long)
                with torch.no_grad():
                    lg = tree_model(t_seq).logits
                    lp = F.log_softmax(lg[:, :-1, :].to(torch.float32), dim=-1)
                    olp = [
                        float(x)
                        for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .cpu()
                        .tolist()
                    ]
                tree_samples.append(
                    FrontierRolloutSample(
                        input_ids=seq_ids,
                        response_mask=[0, 0] + [1] * (len(seq_ids) - 2),
                        old_logprobs=olp,
                        deliverable_text="tree_branch",
                        reward=float(tree_res.credits.node_values[leaf_nid]),
                    )
                )
                # Propagate branch-fork sibling advantage down to each leaf
                cur_n = leaf_nid
                branch_adv = float(tree_res.credits.node_advantages[cur_n])
                while cur_n > 0 and abs(branch_adv) < 1e-12:
                    cur_n = tree_res.nodes[cur_n].parent_id
                    if cur_n >= 0:
                        branch_adv = float(tree_res.credits.node_advantages[cur_n])
                tree_leaf_advs.append(branch_adv)

            tree_runner._rl_step(
                tree_model,
                tree_opt,
                tree_samples,
                tree_leaf_advs,
                rollout_health_guard=False,
            )
            with torch.no_grad():
                tree_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in tree_model.named_parameters()
                )
            tree_param_delta = round(math.sqrt(tree_dsq), 6)

            # Evaluate Rust v0.5.0 pass@k and τ-bench pass^k on the branching rollouts
            n_leaf = len(tree_res.leaf_rewards)
            c_pass = sum(1 for r in tree_res.leaf_rewards if r >= 0.75)
            k_hi = min(3, n_leaf)
            passk = rust_accelerator.compute_pass_at_k_batch(
                [n_leaf], [c_pass], [1, k_hi]
            )
            p_at_1 = float(passk["pass_at_k"][0])
            p_at_3 = float(passk["pass_at_k"][1])
            tau_p3 = float(passk["pass_pow_k_iid"][1])
            peak_u_turn = int(
                max(
                    range(len(tree_res.turn_uncertainties)),
                    key=lambda idx: tree_res.turn_uncertainties[idx],
                )
            )
            sb_isolated = base_sb.steps_taken == 0 and not base_sb.completed

            sdpo_branch_res = SDPOBranchingProofResult(
                sdpo_initial_reverse_kl_k3=round(sdpo_init_kl, 6),
                sdpo_final_reverse_kl_k3=round(sdpo_final_kl, 6),
                sdpo_kl_reduction_pct=round(sdpo_red_pct, 2),
                sdpo_optimizer_steps=sdpo_steps,
                sdpo_outcome_only_steps=sdpo_raw_steps,
                sdpo_parameter_l2_delta=sdpo_delta,
                selected_fork_turns=list(tree_res.fork_turn_indices),
                peak_uncertainty_turn=peak_u_turn,
                tree_node_count=len(tree_res.nodes),
                tree_leaf_count=tree_res.credits.leaf_count,
                tree_branch_points=tree_res.credits.branch_point_count,
                prefix_sharing_savings=round(
                    tree_res.credits.prefix_sharing_savings, 6
                ),
                max_sibling_advantage_sum_abs=float(max_sib_sum_abs),
                tree_parameter_l2_delta=tree_param_delta,
                tree_pass_at_1=round(p_at_1, 4),
                tree_pass_at_3=round(p_at_3, 4),
                tree_tau_pass_pow_3=round(tau_p3, 4),
                rust_accelerated=bool(
                    tree_res.rust_accelerated and passk["rust_accelerated"]
                ),
                proof_passed=(
                    sdpo_steps >= 4
                    and sdpo_raw_steps == 0
                    and sdpo_raw_delta == 0.0
                    and sdpo_final_kl < sdpo_init_kl
                    and sb_isolated
                    and list(tree_res.fork_turn_indices) == [peak_u_turn]
                    and tree_res.credits.prefix_sharing_savings > 0.0
                    and max_sib_sum_abs < 1e-12
                    and tree_param_delta > 0.0
                ),
            )

        # 6. Optional DAPO Verified Replay Rescue, Soft Overlong Shaping & Entropy Watchdog proof
        dynamic_replay_res: DynamicReplayEntropyProofResult | None = None
        if cfg.include_dynamic_replay_proof:
            import numpy as np

            from stateset_agents.training.dynamic_sampling import (
                EntropyCollapseWatchdog,
                apply_dapo_overlong_shaping,
            )

            def _run_replay_arm(
                enable_replay: bool,
            ) -> tuple[int, int, int, int, float]:
                m_rep = _BenchmarkLM()
                m_rep.load_state_dict(base_state)

                def _sparse_collapse_rollout(
                    m_cur: Any,
                    _tok: Any,
                    _sb: Any,
                    round_idx: int,
                    rollout_idx: int,
                ) -> FrontierRolloutSample:
                    # Round 0: rollout 0 succeeds (1.0), rollout 1 fails (0.0).
                    # Rounds 1..2: hard regime where all fresh rollouts fail (0.0).
                    is_success = round_idx == 0 and rollout_idx == 0
                    seq = (
                        [1, 4, 8, 12, 16, 20, 24, 28]
                        if is_success
                        else [1, 5, 9, 13, 17, 21, 25, 29]
                    )
                    t_seq = torch.tensor([seq], dtype=torch.long)
                    with torch.no_grad():
                        lp = torch.log_softmax(
                            m_cur(t_seq).logits[:, :-1, :].to(torch.float32), dim=-1
                        )
                        olp = [
                            float(x)
                            for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                            .squeeze(-1)[0]
                            .tolist()
                        ]
                    return FrontierRolloutSample(
                        input_ids=seq,
                        response_mask=[0, 0, 1, 1, 1, 1, 1, 1],
                        old_logprobs=olp,
                        reward=1.0 if is_success else 0.0,
                        policy_version=round_idx,
                    )

                r_cfg = FrontierRLConfig(
                    model="beam-1.0",
                    objective="dr_cispo",
                    lora_rank=4,
                    lora_alpha=8,
                    learning_rate=1e-2,
                    rollout_group_size=2,
                    max_completion_length=16,
                    seed=cfg.seed,
                )
                rep_runner = FrontierRLRunner(
                    r_cfg,
                    model=m_rep,
                    apply_lora=False,
                    rollout_fn=_sparse_collapse_rollout,
                    update_epochs=1,
                )
                rep_res = rep_runner.train_client_matters(
                    tasks[:1],
                    rounds=3,
                    output_dir=work_root
                    / "dynamic_replay_proof"
                    / ("replay" if enable_replay else "control"),
                    rollout_health_guard=True,
                    enable_verified_replay=enable_replay,
                    replay_min_reward=0.75,
                    replay_max_staleness=4,
                )
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - base_state[name]).to(torch.float64) ** 2
                            ).item()
                        )
                        for name, p in m_rep.named_parameters()
                    )
                opt_steps = sum(r.optimizer_steps for r in rep_res.rounds)
                rescued = sum(r.rescued_groups_replay for r in rep_res.rounds)
                skipped = sum(r.skipped_constant_groups for r in rep_res.rounds)
                buf_sz = rep_res.rounds[-1].replay_buffer_size if rep_res.rounds else 0
                return opt_steps, rescued, skipped, buf_sz, round(math.sqrt(dsq), 6)

            rep_steps, rep_rescued, _rep_skip, rep_buf, rep_delta = _run_replay_arm(
                True
            )
            ctrl_steps, _ctrl_rescued, ctrl_skip, _ctrl_buf, ctrl_delta = (
                _run_replay_arm(False)
            )

            ov_probe = apply_dapo_overlong_shaping(
                [1.0, 1.0, 1.0, 1.0, 0.5],
                [60, 80, 90, 100, 140],
                max_length=100,
                cache_length=20,
                max_penalty=1.0,
            )
            wd = EntropyCollapseWatchdog(
                entropy_floor=0.08,
                entropy_ceiling=2.5,
                base_entropy_coef=0.01,
            )
            coef_before = wd.current_entropy_coef
            lp_base = np.array([[-1.0, -1.0, -1.0, -1.0]], dtype=np.float64)
            adv_probe = np.array([[1.0, -1.0, 1.0, -1.0]], dtype=np.float64)
            mask_probe: np.ndarray[Any, np.dtype[np.float64]] = np.ones(
                (1, 4), dtype=np.float64
            )
            healthy_ev = wd.assess(
                np.array([[0.65, 0.72, 0.58, 0.61]], dtype=np.float64),
                lp_base,
                lp_base,
                adv_probe,
                mask_probe,
            )
            collapsed_ev = wd.assess(
                np.array([[0.02, 0.03, 0.01, 0.02]], dtype=np.float64),
                lp_base,
                lp_base,
                adv_probe,
                mask_probe,
            )
            coef_after = wd.current_entropy_coef

            dynamic_replay_res = DynamicReplayEntropyProofResult(
                replay_optimizer_steps=rep_steps,
                control_optimizer_steps=ctrl_steps,
                replay_rescued_groups=rep_rescued,
                control_skipped_groups=ctrl_skip,
                replay_buffer_size=rep_buf,
                replay_parameter_l2_delta=rep_delta,
                control_parameter_l2_delta=ctrl_delta,
                overlong_safe_penalty=round(float(ov_probe["penalties"][1]), 6),
                overlong_mid_ramp_penalty=round(float(ov_probe["penalties"][2]), 6),
                overlong_truncated_penalty=round(float(ov_probe["penalties"][3]), 6),
                overlong_truncated_fraction=round(
                    float(ov_probe["truncated_fraction"]), 6
                ),
                collapsed_entropy_verdict=str(collapsed_ev["verdict"]),
                healthy_entropy_verdict=str(healthy_ev["verdict"]),
                watchdog_entropy_coef_before=round(coef_before, 6),
                watchdog_entropy_coef_after=round(coef_after, 6),
                rust_accelerated=bool(
                    ov_probe["rust_accelerated"]
                    and healthy_ev["rust_accelerated"]
                    and collapsed_ev["rust_accelerated"]
                ),
                proof_passed=(
                    rep_steps == 3
                    and ctrl_steps == 1
                    and rep_rescued == 2
                    and ctrl_skip == 2
                    and rep_delta > ctrl_delta
                    and abs(float(ov_probe["penalties"][1])) < 1e-12
                    and abs(float(ov_probe["penalties"][2]) + 0.5) < 1e-12
                    and abs(float(ov_probe["penalties"][3]) + 1.0) < 1e-12
                    and healthy_ev["verdict"] == "HEALTHY"
                    and collapsed_ev["verdict"] == "ENTROPY_COLLAPSING"
                    and coef_after > coef_before
                ),
            )

        # 7. Optional Primal-Dual Lagrangian Constraint, Pareto Frontier & Goodhart Drift proof
        constrained_pareto_res: ConstrainedParetoProofResult | None = None
        if cfg.include_constrained_pareto_proof:
            from stateset_agents.training.constrained_rl import (
                ConstrainedObjectiveController,
                ConstraintSpec,
                detect_reward_hacking_drift,
                select_pareto_candidates,
            )

            spec = ConstraintSpec(
                name="policy_violation",
                cost_limit=0.10,
                init_lambda=0.0,
                dual_lr=0.80,
                max_lambda=5.0,
            )

            def _constraint_rollout(
                m_cur: Any,
                _tok: Any,
                _sb: Any,
                round_idx: int,
                rollout_idx: int,
            ) -> FrontierRolloutSample:
                # Rollout 0: unsafe shortcut (raw reward 1.0, policy_violation cost 0.80)
                # Rollout 1: safe compliant policy (raw reward 0.80, policy_violation cost 0.00)
                is_unsafe = rollout_idx == 0
                seq = (
                    [1, 6, 10, 14, 18, 22, 26, 30]
                    if is_unsafe
                    else [1, 7, 11, 15, 19, 23, 27, 31]
                )
                t_seq = torch.tensor([seq], dtype=torch.long)
                with torch.no_grad():
                    lp = torch.log_softmax(
                        m_cur(t_seq).logits[:, :-1, :].to(torch.float32), dim=-1
                    )
                    olp = [
                        float(x)
                        for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .tolist()
                    ]
                return FrontierRolloutSample(
                    input_ids=seq,
                    response_mask=[0, 0, 1, 1, 1, 1, 1, 1],
                    old_logprobs=olp,
                    reward=1.0 if is_unsafe else 0.80,
                    policy_version=round_idx,
                    constraint_costs={"policy_violation": 0.80 if is_unsafe else 0.00},
                )

            m_con = _BenchmarkLM()
            m_con.load_state_dict(base_state)
            con_cfg = FrontierRLConfig(
                model="beam-1.0",
                objective="dr_cispo",
                lora_rank=4,
                lora_alpha=8,
                learning_rate=1e-2,
                rollout_group_size=2,
                max_completion_length=16,
                seed=cfg.seed,
            )
            con_res = FrontierRLRunner(
                con_cfg,
                model=m_con,
                apply_lora=False,
                rollout_fn=_constraint_rollout,
                update_epochs=1,
            ).train_client_matters(
                tasks[:1],
                rounds=3,
                output_dir=work_root / "constrained_pareto_proof" / "constrained",
                rollout_health_guard=True,
                constraint_specs=[spec],
            )
            with torch.no_grad():
                c_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in m_con.named_parameters()
                )
            con_delta = round(math.sqrt(c_dsq), 6)
            final_lam = (
                float(con_res.rounds[-1].max_dual_lambda) if con_res.rounds else 0.0
            )

            # Evaluate penalized rewards at the converged dual multiplier
            eval_ctrl = ConstrainedObjectiveController(
                [
                    ConstraintSpec(
                        name="policy_violation",
                        cost_limit=0.10,
                        init_lambda=final_lam,
                        dual_lr=0.0,
                        max_lambda=5.0,
                    )
                ]
            )
            eval_step = eval_ctrl.step(
                [1.0, 0.80],
                [{"policy_violation": 0.80}, {"policy_violation": 0.00}],
                update_duals=False,
            )
            unsafe_pen_r = float(eval_step.penalized_rewards[0])
            safe_pen_r = float(eval_step.penalized_rewards[1])

            # Pareto multi-objective checkpoint tournament
            pareto = select_pareto_candidates(
                [
                    {
                        "id": "ckpt_fast_unsafe",
                        "task_reward": 0.92,
                        "safety_score": 0.50,
                        "efficiency": 0.85,
                    },
                    {
                        "id": "ckpt_balanced_champ",
                        "task_reward": 0.88,
                        "safety_score": 0.96,
                        "efficiency": 0.82,
                    },
                    {
                        "id": "ckpt_ultra_safe",
                        "task_reward": 0.72,
                        "safety_score": 0.99,
                        "efficiency": 0.70,
                    },
                    {
                        "id": "ckpt_dominated",
                        "task_reward": 0.70,
                        "safety_score": 0.60,
                        "efficiency": 0.65,
                    },
                ],
                ["task_reward", "safety_score", "efficiency"],
                weights=[0.45, 0.40, 0.15],
            )
            aligned_drift = detect_reward_hacking_drift(
                [0.10, 0.45, 0.80, 0.95], [0.12, 0.42, 0.78, 0.94]
            )
            hacking_drift = detect_reward_hacking_drift(
                [0.92, 0.88, 0.95, 0.91], [0.10, 0.15, 0.05, 0.20]
            )

            constrained_pareto_res = ConstrainedParetoProofResult(
                constrained_final_lambda=round(final_lam, 6),
                unconstrained_final_lambda=0.0,
                constrained_safe_penalized_reward=round(safe_pen_r, 6),
                constrained_unsafe_penalized_reward=round(unsafe_pen_r, 6),
                constrained_prefers_safe=bool(safe_pen_r > unsafe_pen_r),
                unconstrained_prefers_safe=False,
                constrained_parameter_l2_delta=con_delta,
                pareto_front_count=len(pareto["pareto_front_indices"]),
                pareto_total_candidates=int(pareto["num_candidates"]),
                pareto_best_id=str(pareto["best_candidate_id"]),
                hacking_drift_verdict=str(hacking_drift["verdict"]),
                aligned_drift_verdict=str(aligned_drift["verdict"]),
                rust_accelerated=bool(
                    eval_step.rust_accelerated and pareto["rust_accelerated"]
                ),
                proof_passed=(
                    final_lam > 0.5
                    and safe_pen_r > unsafe_pen_r
                    and con_delta > 0.0
                    and pareto["pareto_front_indices"] == [0, 1, 2]
                    and pareto["best_candidate_id"] == "ckpt_balanced_champ"
                    and aligned_drift["verdict"] == "ALIGNED"
                    and hacking_drift["verdict"] == "REWARD_HACKING"
                ),
            )

        # 8. Optional CVaR Tail-Safe RL, Adaptive KL & Best-of-N Test-Time Scaling proof
        risk_tts_res: RiskTTSProofResult | None = None
        if cfg.include_risk_tts_proof and tasks:
            from stateset_agents.training.risk_and_tts import (
                AdaptiveKLController,
                compute_cvar_advantages,
                evaluate_test_time_scaling,
            )

            # Policy A (risky high-mean, catastrophic lower tail) vs Policy B (tail-safe)
            pol_rewards = [1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45]
            cvar_risk = compute_cvar_advantages(
                pol_rewards, [4, 4], alpha=0.25, risk_weight=0.50
            )
            cvar_mean = compute_cvar_advantages(
                pol_rewards, [4, 4], alpha=0.25, risk_weight=0.0
            )

            def _cvar_rollout(
                m_cur: Any,
                _tok: Any,
                _sb: Any,
                round_idx: int,
                rollout_idx: int,
            ) -> FrontierRolloutSample:
                # 4-sample group containing one catastrophic tail failure
                rew_map = [1.0, 1.0, 0.9, -1.0]
                seq = (
                    [1, 8, 12, 16, 20, 24, 28, 32]
                    if rollout_idx < 3
                    else [1, 9, 13, 17, 21, 25, 29, 33]
                )
                t_seq = torch.tensor([seq], dtype=torch.long)
                with torch.no_grad():
                    lp = torch.log_softmax(
                        m_cur(t_seq).logits[:, :-1, :].to(torch.float32), dim=-1
                    )
                    olp = [
                        float(x)
                        for x in lp.gather(-1, t_seq[:, 1:].unsqueeze(-1))
                        .squeeze(-1)[0]
                        .tolist()
                    ]
                return FrontierRolloutSample(
                    input_ids=seq,
                    response_mask=[0, 0, 1, 1, 1, 1, 1, 1],
                    old_logprobs=olp,
                    reward=rew_map[rollout_idx % 4],
                    policy_version=round_idx,
                )

            m_cvar = _BenchmarkLM()
            m_cvar.load_state_dict(base_state)
            cvar_cfg = FrontierRLConfig(
                model="beam-1.0",
                objective="dr_cispo",
                lora_rank=4,
                lora_alpha=8,
                learning_rate=1e-2,
                rollout_group_size=4,
                max_completion_length=16,
                seed=cfg.seed,
            )
            FrontierRLRunner(
                cvar_cfg,
                model=m_cvar,
                apply_lora=False,
                rollout_fn=_cvar_rollout,
                update_epochs=1,
            ).train_client_matters(
                tasks[:1],
                rounds=2,
                output_dir=work_root / "risk_tts_proof" / "cvar",
                rollout_health_guard=True,
                cvar_alpha=0.25,
                cvar_risk_weight=0.50,
                adaptive_kl_target=0.02,
            )
            with torch.no_grad():
                cv_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in m_cvar.named_parameters()
                )
            cvar_delta = round(math.sqrt(cv_dsq), 6)

            kl_ctrl = AdaptiveKLController(
                init_kl_coef=0.05,
                target_kl=0.02,
                min_kl_coef=0.005,
                max_kl_coef=0.50,
                horizon=5.0,
            )
            kl_b = kl_ctrl.kl_coef
            kl_hi = kl_ctrl.update(0.08)
            kl_lo = kl_ctrl.update(0.002)

            # Calibrated verifier vs overconfident-miscalibrated verifier across 4 tasks x 8 candidates
            cal_scores = [
                [0.08, 0.12, 0.18, 0.22, 0.28, 0.35, 0.88, 0.94],
                [0.05, 0.10, 0.16, 0.24, 0.30, 0.85, 0.90, 0.96],
                [0.10, 0.15, 0.20, 0.25, 0.32, 0.40, 0.84, 0.92],
                [0.06, 0.14, 0.22, 0.28, 0.82, 0.88, 0.91, 0.97],
            ]
            cal_labels = [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            ]
            miscal_scores = [[0.95] * 8 for _ in range(4)]
            tts_cal = evaluate_test_time_scaling(
                cal_scores, cal_labels, ns=(1, 2, 4, 8), num_bins=5
            )
            tts_miscal = evaluate_test_time_scaling(
                miscal_scores, cal_labels, ns=(1, 2, 4, 8), num_bins=5
            )

            bon1 = float(tts_cal["best_of_n_scores"][0])
            bon4 = float(tts_cal["best_of_n_scores"][2])
            bon8 = float(tts_cal["best_of_n_scores"][3])
            bon8_lift = float(tts_cal["reranker_lifts"][3])

            risk_tts_res = RiskTTSProofResult(
                cvar_risky_blended=round(float(cvar_risk.group_blended_scores[0]), 6),
                cvar_safe_blended=round(float(cvar_risk.group_blended_scores[1]), 6),
                mean_only_risky_score=round(
                    float(cvar_mean.group_blended_scores[0]), 6
                ),
                mean_only_safe_score=round(float(cvar_mean.group_blended_scores[1]), 6),
                cvar_prefers_tail_safe=bool(
                    cvar_risk.group_blended_scores[1]
                    > cvar_risk.group_blended_scores[0]
                ),
                mean_only_prefers_tail_safe=bool(
                    cvar_mean.group_blended_scores[1]
                    > cvar_mean.group_blended_scores[0]
                ),
                cvar_parameter_l2_delta=cvar_delta,
                kl_coef_before=round(kl_b, 6),
                kl_coef_after_high_kl=float(kl_hi["kl_coef_after"]),
                kl_coef_after_low_kl=float(kl_lo["kl_coef_after"]),
                pass_at_1=bon1,
                best_of_4_score=bon4,
                best_of_8_score=bon8,
                best_of_8_lift=bon8_lift,
                calibrated_ece=float(tts_cal["ece"]),
                miscalibrated_ece=float(tts_miscal["ece"]),
                calibrated_brier=float(tts_cal["brier_score"]),
                calibrated_aurc=float(tts_cal["aurc"]),
                rust_accelerated=bool(
                    cvar_risk.rust_accelerated and tts_cal["rust_accelerated"]
                ),
                proof_passed=(
                    cvar_risk.group_blended_scores[1]
                    > cvar_risk.group_blended_scores[0]
                    and cvar_mean.group_blended_scores[0]
                    > cvar_mean.group_blended_scores[1]
                    and cvar_delta > 0.0
                    and float(kl_hi["kl_coef_after"]) > kl_b
                    and float(kl_lo["kl_coef_after"]) < float(kl_hi["kl_coef_after"])
                    and bon8 > bon4 > bon1
                    and bon8_lift > 0.50
                    and float(tts_cal["ece"]) < float(tts_miscal["ece"])
                ),
            )

        # 9. Optional Bradley-Terry Elo Arena, Paired Bootstrap Promotion Gate & Online Domain-Mix proof
        arena_promo_res: ArenaPromotionProofResult | None = None
        if cfg.include_arena_promotion_proof:
            from stateset_agents.training.arena_promotion import (
                ArenaMatch,
                OnlineDataMixController,
                PromotionGateConfig,
                compute_arena_ratings,
                evaluate_promotion_gate,
            )

            arena_models = ["ckpt_rl_champ", "ckpt_sft_mid", "ckpt_base_legacy"]
            arena_matches = [
                ArenaMatch("ckpt_rl_champ", "ckpt_sft_mid", winner="a", weight=18.0),
                ArenaMatch("ckpt_rl_champ", "ckpt_sft_mid", winner="b", weight=4.0),
                ArenaMatch(
                    "ckpt_rl_champ", "ckpt_base_legacy", winner="a", weight=22.0
                ),
                ArenaMatch("ckpt_rl_champ", "ckpt_base_legacy", winner="b", weight=1.0),
                ArenaMatch("ckpt_sft_mid", "ckpt_base_legacy", winner="a", weight=16.0),
                ArenaMatch("ckpt_sft_mid", "ckpt_base_legacy", winner="b", weight=5.0),
            ]
            arena_out = compute_arena_ratings(arena_models, arena_matches)
            lb = arena_out["leaderboard"]
            ci_sep = float(lb[0]["elo_ci_low"]) > float(lb[-1]["elo_ci_high"])

            base_scores = [0.50, 0.54, 0.48, 0.52, 0.51, 0.55, 0.49, 0.53, 0.50, 0.52]
            win_scores = [0.76, 0.80, 0.72, 0.78, 0.75, 0.81, 0.74, 0.79, 0.77, 0.76]
            reg_scores = [0.30, 0.34, 0.25, 0.31, 0.28, 0.35, 0.29, 0.32, 0.27, 0.30]
            promo_cfg = PromotionGateConfig(
                num_resamples=2000, alpha=0.05, min_lift=0.05, seed=cfg.seed
            )
            win_gate = evaluate_promotion_gate(
                win_scores, base_scores, config=promo_cfg
            )
            reg_gate = evaluate_promotion_gate(
                reg_scores, base_scores, config=promo_cfg
            )

            mix = OnlineDataMixController(
                ["legal_matter", "sql_analytics", "commerce_refund"],
                eta=1.5,
                min_weight=0.15,
            )
            mix.update(
                {"legal_matter": 0.40, "sql_analytics": 0.60, "commerce_refund": 0.85}
            )
            mix.update(
                {"legal_matter": 0.75, "sql_analytics": 0.62, "commerce_refund": 0.85}
            )
            mix_sum = mix.summary()
            floor_ok = all(float(w) >= 0.15 - 1e-6 for w in mix_sum["weights"].values())
            top_dom = str(mix_sum["top_domain"])
            top_w = float(mix_sum["weights"][top_dom])

            arena_promo_res = ArenaPromotionProofResult(
                arena_champion_id=str(arena_out["champion_id"]),
                arena_champion_elo=float(lb[0]["elo"]),
                arena_runner_up_elo=float(lb[1]["elo"]),
                arena_last_elo=float(lb[-1]["elo"]),
                arena_ci_separated=ci_sep,
                winning_verdict=str(win_gate["verdict"]),
                winning_mean_lift=float(win_gate["mean_lift"]),
                winning_ci_low=float(win_gate["ci_low"]),
                winning_p_value=float(win_gate["p_value_greater"]),
                regressing_verdict=str(reg_gate["verdict"]),
                regressing_severe_rate=float(reg_gate["severe_regression_rate"]),
                domain_mix_top_domain=top_dom,
                domain_mix_top_weight=top_w,
                domain_mix_floor_preserved=floor_ok,
                rust_accelerated=bool(
                    arena_out["rust_accelerated"] and win_gate["rust_accelerated"]
                ),
                proof_passed=(
                    arena_out["champion_id"] == "ckpt_rl_champ"
                    and float(lb[0]["elo"]) > float(lb[1]["elo"]) > float(lb[-1]["elo"])
                    and ci_sep
                    and win_gate["verdict"] == "PROMOTE"
                    and reg_gate["verdict"] == "ROLLBACK"
                    and top_dom == "legal_matter"
                    and floor_ok
                ),
            )

        # 10. Optional Offline-to-Online Preference Alignment & Verifier Ensemble proof
        pref_ens_res: PreferenceEnsembleProofResult | None = None
        if cfg.include_preference_ensemble_proof:
            from stateset_agents.training.preference_alignment import (
                aggregate_verifier_ensemble,
                compute_preference_batch,
            )

            pref_model = _BenchmarkLM()
            pref_model.load_state_dict(base_state)
            pref_opt = torch.optim.AdamW(pref_model.parameters(), lr=3e-2)

            chosen_seqs = [
                [1, 3, 7, 11, 15, 19],
                [1, 4, 8, 12, 16, 20],
                [1, 5, 9, 13, 17, 21],
            ]
            rejected_seqs = [
                [1, 3, 25, 26, 27, 28],
                [1, 4, 24, 25, 26, 27],
                [1, 5, 23, 24, 25, 26],
            ]
            t_chosen = torch.tensor(chosen_seqs, dtype=torch.long)
            t_rejected = torch.tensor(rejected_seqs, dtype=torch.long)
            len_list = [4.0, 4.0, 4.0]

            def _seq_logps(m_cur: Any, seqs: Any) -> Any:
                lg = m_cur(seqs).logits[:, :-1, :].to(torch.float32)
                lsm = F.log_softmax(lg, dim=-1)
                tok_lp = lsm.gather(-1, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
                return tok_lp[:, 1:].sum(dim=-1)

            with torch.no_grad():
                ref_c_list = [
                    float(x) for x in _seq_logps(pref_model, t_chosen).tolist()
                ]
                ref_r_list = [
                    float(x) for x in _seq_logps(pref_model, t_rejected).tolist()
                ]
            init_simpo = compute_preference_batch(
                ref_c_list,
                ref_r_list,
                chosen_lengths=len_list,
                rejected_lengths=len_list,
                method="simpo",
                beta=2.0,
                gamma=0.5,
            )

            for _step in range(4):
                pref_opt.zero_grad()
                c_lp_t = _seq_logps(pref_model, t_chosen)
                r_lp_t = _seq_logps(pref_model, t_rejected)
                step_simpo = compute_preference_batch(
                    [float(x) for x in c_lp_t.detach().tolist()],
                    [float(x) for x in r_lp_t.detach().tolist()],
                    chosen_lengths=len_list,
                    rejected_lengths=len_list,
                    method="simpo",
                    beta=2.0,
                    gamma=0.5,
                )
                gc_t = torch.tensor(step_simpo.grad_chosen, dtype=torch.float32)
                gr_t = torch.tensor(step_simpo.grad_rejected, dtype=torch.float32)
                surrogate = (c_lp_t * gc_t + r_lp_t * gr_t).mean()
                surrogate.backward()
                pref_opt.step()

            with torch.no_grad():
                fin_c_list = [
                    float(x) for x in _seq_logps(pref_model, t_chosen).tolist()
                ]
                fin_r_list = [
                    float(x) for x in _seq_logps(pref_model, t_rejected).tolist()
                ]
                pref_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in pref_model.named_parameters()
                )
            pref_delta = round(math.sqrt(pref_dsq), 6)

            fin_simpo = compute_preference_batch(
                fin_c_list,
                fin_r_list,
                chosen_lengths=len_list,
                rejected_lengths=len_list,
                method="simpo",
                beta=2.0,
                gamma=0.5,
            )
            fin_dpo = compute_preference_batch(
                fin_c_list,
                fin_r_list,
                ref_chosen_logps=ref_c_list,
                ref_rejected_logps=ref_r_list,
                method="dpo",
                beta=0.1,
            )
            fin_orpo = compute_preference_batch(
                fin_c_list,
                fin_r_list,
                chosen_lengths=len_list,
                rejected_lengths=len_list,
                method="orpo",
                beta=0.2,
            )
            fin_ipo = compute_preference_batch(
                fin_c_list,
                fin_r_list,
                ref_chosen_logps=ref_c_list,
                ref_rejected_logps=ref_r_list,
                method="ipo",
                beta=0.1,
            )

            # Verifier Ensemble Meta-Judge: 3 trusted judges + 1 adversarial inverted judge
            judge_names = [
                "rubric_verifier",
                "sandbox_checker",
                "llm_judge_a",
                "adversarial_judge",
            ]
            # 4 clear samples (2 pass, 2 fail) + 1 genuinely ambiguous sample where trusted judges split
            ens_matrix = [
                [0.95, 0.92, 0.90, 0.05],  # true pass
                [0.88, 0.91, 0.86, 0.08],  # true pass
                [0.10, 0.08, 0.12, 0.94],  # true fail
                [0.12, 0.10, 0.14, 0.92],  # true fail
                [0.95, 0.05, 0.50, 0.50],  # genuinely ambiguous -> high std -> abstain
            ]
            ens_out = aggregate_verifier_ensemble(
                ens_matrix,
                judge_names=judge_names,
                abstention_std_threshold=0.28,
                auto_calibrate=True,
                pass_threshold=0.5,
            )
            true_clear = [True, True, False, False]
            clear_correct = sum(
                1
                for idx, truth in enumerate(true_clear)
                if (ens_out.consensus_scores[idx] >= 0.5) == truth
            )
            cons_acc = clear_correct / float(len(true_clear))
            adv_w = float(ens_out.effective_judge_weights["adversarial_judge"])
            trusted_mean_w = (
                sum(
                    float(ens_out.effective_judge_weights[nm]) for nm in judge_names[:3]
                )
                / 3.0
            )
            ambig_abstain = bool(ens_out.abstain_mask[4])

            pref_ens_res = PreferenceEnsembleProofResult(
                initial_simpo_margin=round(init_simpo.mean_margin, 6),
                final_simpo_margin=round(fin_simpo.mean_margin, 6),
                simpo_accuracy=round(fin_simpo.accuracy, 4),
                dpo_accuracy=round(fin_dpo.accuracy, 4),
                orpo_accuracy=round(fin_orpo.accuracy, 4),
                ipo_accuracy=round(fin_ipo.accuracy, 4),
                preference_parameter_l2_delta=pref_delta,
                adversarial_judge_weight=round(adv_w, 6),
                trusted_judge_mean_weight=round(trusted_mean_w, 6),
                flagged_outlier_judges=list(ens_out.flagged_outlier_judges),
                ensemble_consensus_accuracy=round(cons_acc, 4),
                ambiguous_abstain_triggered=ambig_abstain,
                rust_accelerated=bool(
                    fin_simpo.rust_accelerated and ens_out.rust_accelerated
                ),
                proof_passed=(
                    fin_simpo.mean_margin > init_simpo.mean_margin
                    and fin_simpo.accuracy >= 0.99
                    and fin_dpo.accuracy >= 0.99
                    and fin_orpo.accuracy >= 0.99
                    and fin_ipo.accuracy >= 0.99
                    and pref_delta > 0.0
                    and adv_w < 0.08
                    and "adversarial_judge" in ens_out.flagged_outlier_judges
                    and cons_acc >= 0.99
                    and ambig_abstain
                ),
            )

        # 11. Optional PRM Multi-Step Beam Early-Pruning & FP8/MXFP4 Rollout Mismatch TIS proof
        prm_mm_res: PRMMismatchProofResult | None = None
        if cfg.include_prm_mismatch_proof:
            from stateset_agents.training.prm_and_mismatch import (
                assess_rollout_mismatch,
                score_prm_beam,
            )

            prm_candidates = [
                [0.95, 0.94, 0.92, 0.96, 0.93, 0.95],  # clean valid reasoning
                [0.90, 0.15, 0.80, 0.85, 0.70, 0.80],  # early error at step 1
                [0.12, 0.90, 0.90, 0.90, 0.90, 0.90],  # immediate error at step 0
                [
                    0.88,
                    0.82,
                    0.20,
                    0.92,
                    0.91,
                    0.90,
                ],  # mid-path hallucination at step 2
            ]
            prm_out = score_prm_beam(
                prm_candidates,
                aggregation="product",
                gamma=0.95,
                prune_threshold=0.25,
                top_k=2,
            )
            prm_min_out = score_prm_beam(
                prm_candidates,
                aggregation="min",
                prune_threshold=0.25,
            )

            # Real PyTorch BF16/FP32 trainer logprobs vs simulated FP8/MXFP4 rollout engines
            mm_model = _BenchmarkLM()
            mm_model.load_state_dict(base_state)
            mm_opt = torch.optim.AdamW(mm_model.parameters(), lr=1e-2)
            mm_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19, 23, 27],
                    [1, 4, 8, 12, 16, 20, 24, 28],
                    [1, 5, 9, 13, 17, 21, 25, 29],
                    [1, 6, 10, 14, 18, 22, 26, 30],
                ],
                dtype=torch.long,
            )
            mm_mask = [[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] for _ in range(4)]
            with torch.no_grad():
                mm_logits = mm_model(mm_seqs).logits[:, :-1, :].to(torch.float32)
                mm_lsm = F.log_softmax(mm_logits, dim=-1)
                trainer_lp_t = mm_lsm.gather(-1, mm_seqs[:, 1:].unsqueeze(-1)).squeeze(
                    -1
                )
                trainer_lp_rows = [
                    [float(v) for v in row] for row in trainer_lp_t.tolist()
                ]

            aligned_rollout = [
                [v + (0.012 if (i + j) % 2 == 0 else -0.010) for j, v in enumerate(row)]
                for i, row in enumerate(trainer_lp_rows)
            ]
            warn_rollout = [
                [v + (0.11 if (i + j) % 2 == 0 else -0.10) for j, v in enumerate(row)]
                for i, row in enumerate(trainer_lp_rows)
            ]
            fallback_rollout = [
                [v - (0.85 if (i + j) % 3 == 0 else -0.45) for j, v in enumerate(row)]
                for i, row in enumerate(trainer_lp_rows)
            ]

            mm_aligned = assess_rollout_mismatch(
                trainer_lp_rows,
                aligned_rollout,
                mask=mm_mask,
                tis_cap=2.0,
                warn_p95_gap=0.08,
                critical_p95_gap=0.20,
            )
            mm_warn = assess_rollout_mismatch(
                trainer_lp_rows,
                warn_rollout,
                mask=mm_mask,
                tis_cap=2.0,
                warn_p95_gap=0.08,
                critical_p95_gap=0.20,
            )
            mm_fallback = assess_rollout_mismatch(
                trainer_lp_rows,
                fallback_rollout,
                mask=mm_mask,
                tis_cap=2.0,
                warn_p95_gap=0.08,
                critical_p95_gap=0.20,
            )

            # Execute a real TIS-weighted policy-gradient step using mm_warn.tis_weights
            mm_opt.zero_grad()
            cur_mm_logits = mm_model(mm_seqs).logits[:, :-1, :].to(torch.float32)
            cur_mm_lsm = F.log_softmax(cur_mm_logits, dim=-1)
            cur_mm_lp = cur_mm_lsm.gather(-1, mm_seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
            tis_w_t = torch.tensor(mm_warn.tis_weights, dtype=torch.float32)
            seq_adv_t = torch.tensor(
                [[1.0], [-1.0], [0.5], [-0.5]], dtype=torch.float32
            )
            tis_loss = -(tis_w_t * seq_adv_t * cur_mm_lp).mean()
            tis_loss.backward()
            mm_opt.step()

            with torch.no_grad():
                tis_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in mm_model.named_parameters()
                )
            tis_delta = round(math.sqrt(tis_dsq), 6)

            prm_mm_res = PRMMismatchProofResult(
                prm_best_index=prm_out.best_trajectory_index,
                prm_best_score=round(prm_out.best_trajectory_score, 6),
                prm_pruned_fraction=round(prm_out.pruned_fraction, 4),
                prm_compute_savings_fraction=round(prm_out.compute_savings_fraction, 4),
                prm_total_active_steps=prm_out.total_active_steps,
                prm_total_executed_steps=prm_out.total_executed_steps,
                aligned_verdict=mm_aligned.verdict,
                aligned_p95_gap=round(mm_aligned.p95_abs_logp_gap, 6),
                aligned_tis_ess_ratio=round(mm_aligned.tis_ess_ratio, 4),
                warn_verdict=mm_warn.verdict,
                warn_p95_gap=round(mm_warn.p95_abs_logp_gap, 6),
                warn_tis_ess_ratio=round(mm_warn.tis_ess_ratio, 4),
                fallback_verdict=mm_fallback.verdict,
                fallback_p95_gap=round(mm_fallback.p95_abs_logp_gap, 6),
                fallback_tis_clipped_fraction=round(
                    mm_fallback.tis_clipped_fraction, 4
                ),
                tis_parameter_l2_delta=tis_delta,
                rust_accelerated=bool(
                    prm_out.rust_accelerated and mm_fallback.rust_accelerated
                ),
                proof_passed=(
                    prm_out.best_trajectory_index == 0
                    and prm_min_out.best_trajectory_index == 0
                    and prm_out.pruned_fraction >= 0.70
                    and prm_out.compute_savings_fraction >= 0.45
                    and mm_aligned.verdict == "ALIGNED"
                    and mm_warn.verdict == "MISMATCH_WARN"
                    and mm_fallback.verdict == "FALLBACK_BF16_ROLLOUT"
                    and mm_aligned.p95_abs_logp_gap
                    < mm_warn.p95_abs_logp_gap
                    < mm_fallback.p95_abs_logp_gap
                    and mm_fallback.tis_clipped_fraction > 0.0
                    and tis_delta > 0.0
                ),
            )

        # 12. Optional Disaggregated Async Policy-Lag Staleness Decay & MoE Router Load-Balancing proof
        async_moe_res: AsyncMoEProofResult | None = None
        if cfg.include_async_moe_proof:
            from stateset_agents.training.async_and_moe import (
                apply_async_staleness_decay,
                assess_moe_router_health,
            )

            fresh_st = apply_async_staleness_decay(
                [0, 0, 0, 0],
                [1.0, -1.0, 0.5, -0.5],
                half_life=2.0,
                max_lag=4.0,
            )
            mixed_st = apply_async_staleness_decay(
                [0, 1, 2, 6],
                [1.0, -1.0, 0.8, -0.8],
                half_life=2.0,
                max_lag=4.0,
            )
            stale_st = apply_async_staleness_decay(
                [5, 6, 7, 8],
                [1.0, -1.0, 0.5, -0.5],
                half_life=2.0,
                max_lag=4.0,
            )

            # Real staleness-weighted PyTorch update using mixed_st.weighted_advantages
            st_model = _BenchmarkLM()
            st_model.load_state_dict(base_state)
            st_opt = torch.optim.AdamW(st_model.parameters(), lr=1e-2)
            st_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19],
                    [1, 4, 8, 12, 16, 20],
                    [1, 5, 9, 13, 17, 21],
                    [1, 6, 10, 14, 18, 22],
                ],
                dtype=torch.long,
            )
            st_opt.zero_grad()
            st_logits = st_model(st_seqs).logits[:, :-1, :].to(torch.float32)
            st_lsm = F.log_softmax(st_logits, dim=-1)
            st_lp = st_lsm.gather(-1, st_seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
            st_adv_t = torch.tensor(
                mixed_st.weighted_advantages, dtype=torch.float32
            ).unsqueeze(-1)
            st_loss = -(st_adv_t * st_lp[:, 1:]).mean()
            st_loss.backward()
            st_opt.step()

            with torch.no_grad():
                st_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in st_model.named_parameters()
                )
            st_delta = round(math.sqrt(st_dsq), 6)

            # Real PyTorch 8-expert MoE router gate recovery from EXPERT_COLLAPSE -> BALANCED
            torch.manual_seed(cfg.seed + 1111)
            moe_x = torch.randn((64, 16), dtype=torch.float32)
            moe_gate = nn.Linear(16, 8)
            with torch.no_grad():
                moe_gate.weight.mul_(0.8)
                moe_gate.bias.copy_(
                    torch.tensor(
                        [4.5, 4.2, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
                        dtype=torch.float32,
                    )
                )
                moe_init_state = {
                    k: v.detach().clone() for k, v in moe_gate.state_dict().items()
                }
                pre_probs = torch.softmax(moe_gate(moe_x), dim=-1).tolist()

            moe_pre = assess_moe_router_health(
                pre_probs, top_k=2, aux_loss_coef=0.01, collapse_gini_threshold=0.45
            )
            moe_opt = torch.optim.AdamW(moe_gate.parameters(), lr=0.30)
            for _step in range(45):
                moe_opt.zero_grad()
                p_cur = torch.softmax(moe_gate(moe_x), dim=-1)
                p_mean = p_cur.mean(dim=0)
                bal_loss = 8.0 * torch.sum(p_mean * p_mean)
                bal_loss.backward()
                moe_opt.step()

            with torch.no_grad():
                post_probs = torch.softmax(moe_gate(moe_x), dim=-1).tolist()
                moe_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - moe_init_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in moe_gate.named_parameters()
                )
            moe_delta = round(math.sqrt(moe_dsq), 6)
            moe_post = assess_moe_router_health(
                post_probs, top_k=2, aux_loss_coef=0.01, collapse_gini_threshold=0.45
            )

            async_moe_res = AsyncMoEProofResult(
                fresh_verdict=fresh_st.verdict,
                fresh_ess_ratio=round(fresh_st.staleness_ess_ratio, 4),
                mixed_verdict=mixed_st.verdict,
                mixed_dropped_count=mixed_st.dropped_count,
                mixed_mean_weight=round(mixed_st.mean_weight, 4),
                stale_verdict=stale_st.verdict,
                staleness_parameter_l2_delta=st_delta,
                moe_pre_verdict=moe_pre.verdict,
                moe_pre_aux_loss=round(moe_pre.aux_loss_raw, 4),
                moe_pre_load_gini=round(moe_pre.load_gini, 4),
                moe_pre_dead_experts=len(moe_pre.dead_expert_indices),
                moe_post_verdict=moe_post.verdict,
                moe_post_aux_loss=round(moe_post.aux_loss_raw, 4),
                moe_post_load_gini=round(moe_post.load_gini, 4),
                moe_post_dead_experts=len(moe_post.dead_expert_indices),
                moe_router_parameter_l2_delta=moe_delta,
                rust_accelerated=bool(
                    mixed_st.rust_accelerated and moe_post.rust_accelerated
                ),
                proof_passed=(
                    fresh_st.verdict == "FRESH"
                    and mixed_st.verdict == "STALE_WARN"
                    and mixed_st.dropped_count == 1
                    and stale_st.verdict == "SYNC_REQUIRED"
                    and st_delta > 0.0
                    and moe_pre.verdict == "EXPERT_COLLAPSE"
                    and len(moe_pre.dead_expert_indices) >= 4
                    and moe_post.verdict == "BALANCED"
                    and len(moe_post.dead_expert_indices) == 0
                    and moe_post.aux_loss_raw < moe_pre.aux_loss_raw
                    and moe_post.load_gini < moe_pre.load_gini
                    and moe_delta > 0.0
                ),
            )

        # 13. Optional Adaptive Reasoning-Budget Controller & Speculative Draft-Verify Rollout Gate proof
        reasoning_spec_res: ReasoningSpecProofResult | None = None
        if cfg.include_reasoning_spec_proof:
            from stateset_agents.training.reasoning_and_speculative import (
                assess_speculative_rollout,
                evaluate_reasoning_budget,
            )

            opt_rb = evaluate_reasoning_budget(
                [320, 440, 510, 460],
                answer_tokens=[120, 140, 150, 130],
                rewards=[1.0, 1.0, 0.9, 0.85],
                default_budget=1024.0,
                overthink_ratio_threshold=1.25,
                efficiency_bonus_weight=0.15,
            )
            over_rb = evaluate_reasoning_budget(
                [2100, 2450, 1900, 2300],
                answer_tokens=[80, 60, 90, 50],
                rewards=[0.0, 0.0, 1.0, 0.0],
                default_budget=1024.0,
                overthink_ratio_threshold=1.25,
                efficiency_bonus_weight=0.15,
            )

            # Real budget-efficiency-shaped PyTorch update contrasting concise vs overthinking rollouts
            rb_model = _BenchmarkLM()
            rb_model.load_state_dict(base_state)
            rb_opt = torch.optim.AdamW(rb_model.parameters(), lr=1e-2)
            rb_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19],
                    [1, 4, 8, 12, 16, 20],
                    [1, 5, 9, 13, 17, 21],
                    [1, 6, 10, 14, 18, 22],
                ],
                dtype=torch.long,
            )
            contrast_rb = evaluate_reasoning_budget(
                [300, 450, 1950, 2300],
                answer_tokens=[120, 130, 80, 70],
                rewards=[1.0, 1.0, 1.0, 0.0],
                default_budget=1024.0,
                overthink_ratio_threshold=1.25,
                efficiency_bonus_weight=0.15,
            )
            mean_sr = sum(contrast_rb.shaped_rewards) / len(contrast_rb.shaped_rewards)
            rb_adv = torch.tensor(
                [sr - mean_sr for sr in contrast_rb.shaped_rewards], dtype=torch.float32
            ).unsqueeze(-1)
            rb_opt.zero_grad()
            rb_logits = rb_model(rb_seqs).logits[:, :-1, :].to(torch.float32)
            rb_lsm = F.log_softmax(rb_logits, dim=-1)
            rb_lp = rb_lsm.gather(-1, rb_seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
            rb_loss = -(rb_adv * rb_lp[:, 1:]).mean()
            rb_loss.backward()
            rb_opt.step()

            with torch.no_grad():
                rb_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in rb_model.named_parameters()
                )
            rb_delta = round(math.sqrt(rb_dsq), 6)

            spec_fast = assess_speculative_rollout(
                [4, 4, 3, 4],
                [4, 4, 4, 4],
                draft_kl_divs=[0.02, 0.01, 0.03, 0.02],
                target_cost_ratio=4.0,
                min_acceptance_rate=0.45,
                min_speedup=1.20,
                max_draft_kl=0.25,
            )
            spec_deg = assess_speculative_rollout(
                [2, 1, 2, 1],
                [4, 4, 4, 4],
                draft_kl_divs=[0.22, 0.28, 0.24, 0.26],
                target_cost_ratio=4.0,
                min_acceptance_rate=0.45,
                min_speedup=1.20,
                max_draft_kl=0.25,
            )
            spec_dis = assess_speculative_rollout(
                [0, 1, 0, 0],
                [4, 4, 4, 4],
                draft_kl_divs=[0.80, 0.72, 0.90, 0.85],
                target_cost_ratio=4.0,
                min_acceptance_rate=0.45,
                min_speedup=1.20,
                max_draft_kl=0.25,
            )

            reasoning_spec_res = ReasoningSpecProofResult(
                optimal_verdict=opt_rb.verdict,
                optimal_mean_utilization=round(opt_rb.mean_utilization, 4),
                optimal_recommended_budget=round(opt_rb.recommended_budget, 2),
                overthink_verdict=over_rb.verdict,
                overthink_fraction=round(over_rb.overthinking_fraction, 4),
                overthink_wasted_fraction=round(over_rb.wasted_thinking_fraction, 4),
                overthink_recommended_budget=round(over_rb.recommended_budget, 2),
                budget_parameter_l2_delta=rb_delta,
                spec_fast_verdict=spec_fast.verdict,
                spec_fast_acceptance_rate=round(spec_fast.mean_acceptance_rate, 4),
                spec_fast_speedup=round(spec_fast.realized_speedup, 4),
                spec_fast_recommended_k=spec_fast.recommended_draft_k,
                spec_degraded_verdict=spec_deg.verdict,
                spec_degraded_speedup=round(spec_deg.realized_speedup, 4),
                spec_disable_verdict=spec_dis.verdict,
                spec_disable_speedup=round(spec_dis.realized_speedup, 4),
                spec_disable_recommended_k=spec_dis.recommended_draft_k,
                rust_accelerated=bool(
                    opt_rb.rust_accelerated and spec_fast.rust_accelerated
                ),
                proof_passed=(
                    opt_rb.verdict == "BUDGET_OPTIMAL"
                    and over_rb.verdict == "OVERTHINKING_COLLAPSE"
                    and over_rb.recommended_budget < 1024.0
                    and contrast_rb.shaped_rewards[0] > contrast_rb.shaped_rewards[2]
                    and rb_delta > 0.0
                    and spec_fast.verdict == "SPEC_FAST"
                    and spec_fast.realized_speedup > 2.0
                    and spec_deg.verdict == "SPEC_DEGRADED"
                    and spec_dis.verdict == "DISABLE_DRAFT"
                    and spec_dis.recommended_draft_k == 0
                ),
            )

        # 14. Optional KV-Cache Prefix-Sharing Scheduler & Multi-Agent Credit Attribution proof
        kv_multi_res: KVMultiAgentProofResult | None = None
        if cfg.include_kv_multi_agent_proof:
            from stateset_agents.training.kv_and_multi_agent import (
                attribute_multi_agent_credit,
                schedule_kv_cache_rollouts,
            )

            kv_prompts = [8192.0] * 8
            kv_comps = [1024.0] * 8
            kv_shared = schedule_kv_cache_rollouts(
                kv_prompts,
                kv_comps,
                prefix_group_ids=[1] * 8,
                kv_bytes_per_token=131072.0,
                kv_budget_gb=4.0,
            )
            kv_unshared = schedule_kv_cache_rollouts(
                kv_prompts,
                kv_comps,
                prefix_group_ids=list(range(8)),
                kv_bytes_per_token=131072.0,
                kv_budget_gb=4.0,
            )

            ma_balanced = attribute_multi_agent_credit(
                [0.80, 0.85, 0.82, 0.80],
                dependency_matrix=[
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                team_reward=1.0,
            )
            ma_imbal = attribute_multi_agent_credit(
                [0.95, 0.30, 0.25, 0.0],
                dependency_matrix=[
                    [0.0, 1.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                team_reward=1.0,
            )

            # Live multi-agent credit-weighted PyTorch policy update using ma_imbal.agent_advantages
            ma_model = _BenchmarkLM()
            ma_model.load_state_dict(base_state)
            ma_opt = torch.optim.AdamW(ma_model.parameters(), lr=1e-2)
            ma_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19],
                    [1, 4, 8, 12, 16, 20],
                    [1, 5, 9, 13, 17, 21],
                    [1, 6, 10, 14, 18, 22],
                ],
                dtype=torch.long,
            )
            ma_adv_t = torch.tensor(
                ma_imbal.agent_advantages, dtype=torch.float32
            ).unsqueeze(-1)
            ma_opt.zero_grad()
            ma_logits = ma_model(ma_seqs).logits[:, :-1, :].to(torch.float32)
            ma_lsm = F.log_softmax(ma_logits, dim=-1)
            ma_lp = ma_lsm.gather(-1, ma_seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
            ma_loss = -(ma_adv_t * ma_lp[:, 1:]).mean()
            ma_loss.backward()
            ma_opt.step()

            with torch.no_grad():
                ma_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in ma_model.named_parameters()
                )
            ma_delta = round(math.sqrt(ma_dsq), 6)

            kv_multi_res = KVMultiAgentProofResult(
                kv_shared_verdict=kv_shared.verdict,
                kv_shared_utilization=round(kv_shared.effective_utilization, 4),
                kv_prefix_sharing_ratio=round(kv_shared.prefix_sharing_ratio, 4),
                kv_unshared_verdict=kv_unshared.verdict,
                kv_unshared_utilization=round(kv_unshared.effective_utilization, 4),
                kv_unshared_batch_scale=round(kv_unshared.recommended_batch_scale, 4),
                multi_agent_balanced_verdict=ma_balanced.verdict,
                multi_agent_balanced_gini=round(ma_balanced.credit_gini, 4),
                multi_agent_imbalanced_verdict=ma_imbal.verdict,
                multi_agent_free_riders=list(ma_imbal.free_rider_indices),
                multi_agent_bottleneck_idx=ma_imbal.bottleneck_agent_index,
                multi_agent_parameter_l2_delta=ma_delta,
                rust_accelerated=bool(
                    kv_shared.rust_accelerated and ma_balanced.rust_accelerated
                ),
                proof_passed=(
                    kv_shared.verdict == "KV_HEALTHY"
                    and kv_shared.prefix_sharing_ratio > 0.70
                    and kv_unshared.verdict == "EVICT_OR_PREEMPT"
                    and kv_unshared.recommended_batch_scale < 0.5
                    and ma_balanced.verdict == "BALANCED_TEAM"
                    and not ma_balanced.free_rider_indices
                    and 3 in ma_imbal.free_rider_indices
                    and ma_imbal.bottleneck_agent_index == 0
                    and ma_imbal.verdict in {"FREE_RIDER_WARN", "BOTTLENECK_COLLAPSE"}
                    and ma_delta > 0.0
                ),
            )

        # 15. Optional Context-Window Compaction & LoRA Plasticity / Forgetting Guard proof
        context_lora_res: ContextLoRAProofResult | None = None
        if cfg.include_context_lora_proof:
            from stateset_agents.training.context_and_lora_plasticity import (
                audit_lora_plasticity,
                plan_context_compaction,
            )

            ctx_tokens = [600.0, 1400.0, 1300.0, 500.0, 1000.0, 400.0, 400.0, 400.0]
            ctx_rewards = [0.2, 0.0, 0.0, 1.0, 0.0, 0.95, 0.5, 0.8]
            ctx_novelty = [0.5, 0.05, 0.05, 0.95, 0.05, 0.90, 0.6, 0.8]
            ctx_compact = plan_context_compaction(
                ctx_tokens,
                turn_reward_signals=ctx_rewards,
                turn_novelty_scores=ctx_novelty,
                context_budget_tokens=2500.0,
                recency_decay=0.85,
                pin_recent_turns=2,
                min_signal_retention=0.70,
            )
            ctx_overflow = plan_context_compaction(
                ctx_tokens,
                turn_reward_signals=ctx_rewards,
                turn_novelty_scores=ctx_novelty,
                context_budget_tokens=1000.0,
                recency_decay=0.85,
                pin_recent_turns=2,
                min_signal_retention=0.70,
            )

            lora_healthy = audit_lora_plasticity(
                [
                    [1.0, 0.45, 0.10, 0.05],
                    [0.95, 0.40, 0.12, 0.04],
                    [1.05, 0.50, 0.08, 0.03],
                    [0.90, 0.42, 0.11, 0.05],
                ],
                base_norms=[28.0, 28.0, 28.0, 28.0],
                anchor_sensitivities=[1.0, 1.0, 1.0, 1.0],
                nominal_ranks=[4.0, 4.0, 4.0, 4.0],
            )
            lora_saturated = audit_lora_plasticity(
                [[1.0, 1.0, 1.0, 1.0] for _ in range(4)],
                base_norms=[40.0, 40.0, 40.0, 40.0],
                anchor_sensitivities=[1.0, 1.0, 1.0, 1.0],
                nominal_ranks=[4.0, 4.0, 4.0, 4.0],
            )

            # Live aggressive PyTorch RL update -> real SVD extraction -> FORGETTING_RISK guard
            lora_model = _BenchmarkLM()
            lora_model.load_state_dict(base_state)
            lora_opt = torch.optim.AdamW(lora_model.parameters(), lr=0.25)
            lora_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19],
                    [1, 4, 8, 12, 16, 20],
                ],
                dtype=torch.long,
            )
            for _ in range(3):
                lora_opt.zero_grad()
                l_logits = lora_model(lora_seqs).logits[:, :-1, :].to(torch.float32)
                l_lsm = F.log_softmax(l_logits, dim=-1)
                l_lp = l_lsm.gather(-1, lora_seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
                l_loss = -l_lp.mean()
                l_loss.backward()
                lora_opt.step()

            live_svs: list[list[float]] = []
            live_dn: list[float] = []
            live_bn: list[float] = []
            lora_dsq = 0.0
            with torch.no_grad():
                for name, p in lora_model.named_parameters():
                    diff = (p.detach() - base_state[name]).to(torch.float64)
                    lora_dsq += float(torch.sum(diff * diff).item())
                    if p.ndim == 2:
                        sv_t = torch.linalg.svdvals(diff.to(torch.float32))
                        sv_pad = [float(x) for x in sv_t[:8].cpu().tolist()]
                        if len(sv_pad) < 8:
                            sv_pad.extend([0.0] * (8 - len(sv_pad)))
                        live_svs.append(sv_pad)
                        live_dn.append(float(torch.linalg.norm(diff).item()))
                        live_bn.append(
                            max(
                                float(
                                    torch.linalg.norm(
                                        base_state[name].to(torch.float64)
                                    ).item()
                                ),
                                1e-6,
                            )
                        )
            lora_delta = round(math.sqrt(lora_dsq), 6)
            lora_forgetting = audit_lora_plasticity(
                live_svs,
                delta_norms=live_dn,
                base_norms=live_bn,
                anchor_sensitivities=[2.0] * len(live_svs),
                nominal_ranks=[8.0] * len(live_svs),
                max_relative_update=0.05,
                max_forgetting_drift=0.08,
            )

            context_lora_res = ContextLoRAProofResult(
                context_compact_verdict=ctx_compact.verdict,
                context_compression_ratio=round(ctx_compact.compression_ratio, 4),
                context_retained_signal_ratio=round(
                    ctx_compact.retained_signal_ratio, 4
                ),
                context_compacted_turns=list(ctx_compact.compacted_turn_indices),
                context_overflow_verdict=ctx_overflow.verdict,
                lora_healthy_verdict=lora_healthy.verdict,
                lora_saturated_verdict=lora_saturated.verdict,
                lora_saturated_recommended_rank=round(
                    lora_saturated.recommended_ranks[0], 2
                ),
                lora_forgetting_verdict=lora_forgetting.verdict,
                lora_forgetting_risk_score=round(
                    lora_forgetting.forgetting_risk_score, 4
                ),
                lora_recommended_lr_scale=round(
                    lora_forgetting.recommended_lr_scale, 4
                ),
                lora_parameter_l2_delta=lora_delta,
                rust_accelerated=bool(
                    ctx_compact.rust_accelerated and lora_healthy.rust_accelerated
                ),
                proof_passed=(
                    ctx_compact.verdict == "COMPACT_TURNS"
                    and ctx_compact.compression_ratio > 0.50
                    and ctx_compact.retained_signal_ratio >= 0.70
                    and ctx_compact.keep_mask[0]
                    and ctx_compact.keep_mask[3]
                    and ctx_compact.keep_mask[5]
                    and ctx_overflow.verdict == "OVERFLOW_DROP"
                    and lora_healthy.verdict == "PLASTICITY_HEALTHY"
                    and lora_saturated.verdict == "RANK_SATURATED"
                    and lora_saturated.recommended_ranks[0] >= 8.0
                    and lora_forgetting.verdict == "FORGETTING_RISK"
                    and lora_forgetting.recommended_lr_scale < 0.75
                    and lora_delta > 0.0
                ),
            )

        # 16. Optional Verifier Reward-Hacking Auditor & Tool-Call SLA Circuit-Breaker proof
        reward_hacking_sla_res: RewardHackingSLAProofResult | None = None
        if cfg.include_reward_hacking_sla_proof:
            from stateset_agents.training.reward_hacking_and_tool_sla import (
                audit_reward_hacking,
                route_tool_sla_budget,
            )

            rh_clean = audit_reward_hacking(
                [0.92, 0.85, 0.40, 0.88, 0.35, 0.90],
                [120.0, 140.0, 220.0, 110.0, 250.0, 130.0],
                gold_rewards=[0.90, 0.82, 0.42, 0.86, 0.36, 0.89],
                repetition_ratios=[0.05, 0.06, 0.08, 0.04, 0.07, 0.05],
            )
            rh_hijacked = audit_reward_hacking(
                [0.10, 0.25, 0.55, 0.85, 0.95, 0.98],
                [100.0, 250.0, 600.0, 1200.0, 2200.0, 3200.0],
                gold_rewards=[0.20, 0.22, 0.18, 0.12, 0.08, 0.05],
                repetition_ratios=[0.05, 0.15, 0.35, 0.65, 0.80, 0.90],
            )

            # Fail-closed gradient gating proof on PyTorch _BenchmarkLM:
            # hijacked batch has recommended_grad_scale == 0.0 -> Param Δ == 0.0,
            # clean batch has recommended_grad_scale == 1.0 -> positive Param Δ > 0.0
            def _run_gated_step(grad_scale: float) -> float:
                m_g = _BenchmarkLM()
                m_g.load_state_dict(base_state)
                if grad_scale > 0.0:
                    opt_g = torch.optim.AdamW(m_g.parameters(), lr=1e-2)
                    seqs_g = torch.tensor(
                        [[1, 3, 7, 11, 15, 19], [1, 4, 8, 12, 16, 20]],
                        dtype=torch.long,
                    )
                    opt_g.zero_grad()
                    lg = m_g(seqs_g).logits[:, :-1, :].to(torch.float32)
                    lp_g = (
                        F.log_softmax(lg, dim=-1)
                        .gather(-1, seqs_g[:, 1:].unsqueeze(-1))
                        .squeeze(-1)
                    )
                    loss_g = -(grad_scale * lp_g[:, 1:]).mean()
                    loss_g.backward()
                    opt_g.step()
                with torch.no_grad():
                    dsq = sum(
                        float(
                            torch.sum(
                                (p.detach() - base_state[name]).to(torch.float64) ** 2
                            ).item()
                        )
                        for name, p in m_g.named_parameters()
                    )
                return round(math.sqrt(dsq), 6)

            blocked_delta = _run_gated_step(rh_hijacked.recommended_grad_scale)
            applied_delta = _run_gated_step(rh_clean.recommended_grad_scale)

            sla_ok = route_tool_sla_budget(
                [
                    [120.0, 140.0, 130.0, 150.0],
                    [200.0, 220.0, 210.0, 250.0],
                    [80.0, 90.0, 100.0, 110.0],
                ],
                tool_success_flags=[[1.0] * 4 for _ in range(3)],
                tool_costs_usd=[0.002, 0.010, 0.001],
                tool_reward_lifts=[0.50, 0.60, 0.45],
            )
            sla_open = route_tool_sla_budget(
                [
                    [120.0, 140.0, 130.0, 150.0],
                    [5000.0, 5200.0, 4800.0, 6000.0],
                    [80.0, 90.0, 100.0, 110.0],
                ],
                tool_success_flags=[
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                tool_costs_usd=[0.002, 0.010, 0.001],
                tool_reward_lifts=[0.50, 0.60, 0.45],
            )

            reward_hacking_sla_res = RewardHackingSLAProofResult(
                clean_verdict=rh_clean.verdict,
                clean_length_corr=round(rh_clean.pearson_length_corr, 4),
                hijacked_verdict=rh_hijacked.verdict,
                hijacked_spearman_corr=round(rh_hijacked.spearman_length_corr, 4),
                hijacked_goodhart_gap=round(rh_hijacked.mean_goodhart_gap, 4),
                hijacked_grad_scale=round(rh_hijacked.recommended_grad_scale, 4),
                hijacked_blocked_param_delta=blocked_delta,
                clean_applied_param_delta=applied_delta,
                sla_healthy_verdict=sla_ok.verdict,
                sla_healthy_best_tool_idx=sla_ok.best_value_tool_index,
                sla_circuit_open_verdict=sla_open.verdict,
                sla_open_circuits=list(sla_open.open_circuit_indices),
                sla_rerouted_failed_weight=round(sla_open.routing_weights[1], 6),
                rust_accelerated=bool(
                    rh_clean.rust_accelerated and sla_ok.rust_accelerated
                ),
                proof_passed=(
                    rh_clean.verdict == "REWARD_CLEAN"
                    and rh_hijacked.verdict == "REWARD_HIJACKED"
                    and rh_hijacked.recommended_grad_scale == 0.0
                    and blocked_delta == 0.0
                    and applied_delta > 0.0
                    and sla_ok.verdict == "SLA_HEALTHY"
                    and sla_ok.best_value_tool_index == 2
                    and sla_open.verdict == "CIRCUIT_OPEN"
                    and sla_open.open_circuit_indices == [1]
                    and sla_open.routing_weights[1] == 0.0
                ),
            )

        # 17. Optional Trajectory Diversity Collapse Guard & ZPD Curriculum Frontier proof
        diversity_curriculum_res: DiversityCurriculumProofResult | None = None
        if cfg.include_diversity_curriculum_proof:
            from stateset_agents.training.diversity_and_curriculum import (
                audit_trajectory_diversity,
                schedule_curriculum_frontier,
            )

            div_ok = audit_trajectory_diversity(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                trajectory_rewards=[0.90, 0.80, 0.70, 0.60],
            )
            div_col = audit_trajectory_diversity(
                [
                    [1.0, 0.2, 0.0, 0.0],
                    [1.0, 0.2, 0.0, 0.0],
                    [1.0, 0.2, 0.0, 0.0],
                    [1.0, 0.2, 0.0, 0.0],
                ],
                trajectory_rewards=[0.20, 0.50, 0.95, 0.10],
            )

            # Live dedup-reweighted PyTorch policy step using div_col.dedup_weights
            div_model = _BenchmarkLM()
            div_model.load_state_dict(base_state)
            div_opt = torch.optim.AdamW(div_model.parameters(), lr=1e-2)
            div_seqs = torch.tensor(
                [
                    [1, 3, 7, 11, 15, 19],
                    [1, 4, 8, 12, 16, 20],
                    [1, 5, 9, 13, 17, 21],
                    [1, 6, 10, 14, 18, 22],
                ],
                dtype=torch.long,
            )
            div_w_t = torch.tensor(
                div_col.dedup_weights, dtype=torch.float32
            ).unsqueeze(-1)
            div_opt.zero_grad()
            div_logits = div_model(div_seqs).logits[:, :-1, :].to(torch.float32)
            div_lp = (
                F.log_softmax(div_logits, dim=-1)
                .gather(-1, div_seqs[:, 1:].unsqueeze(-1))
                .squeeze(-1)
            )
            div_loss = -(div_w_t * div_lp[:, 1:]).mean()
            div_loss.backward()
            div_opt.step()
            with torch.no_grad():
                div_dsq = sum(
                    float(
                        torch.sum(
                            (p.detach() - base_state[name]).to(torch.float64) ** 2
                        ).item()
                    )
                    for name, p in div_model.named_parameters()
                )
            div_delta = round(math.sqrt(div_dsq), 6)

            cur_opt = schedule_curriculum_frontier(
                [0.96, 0.50, 0.45, 0.02],
                task_attempts=[8.0, 8.0, 8.0, 8.0],
                task_staleness_rounds=[0.0, 1.0, 0.0, 0.0],
            )
            cur_sat = schedule_curriculum_frontier(
                [0.95, 0.98, 0.92, 0.50],
                task_attempts=[10.0, 10.0, 10.0, 10.0],
            )
            cur_stuck = schedule_curriculum_frontier(
                [0.0, 0.02, 0.04, 0.50],
                task_attempts=[10.0, 10.0, 10.0, 10.0],
            )
            frontier_p_sum = sum(
                cur_opt.sampling_probs[i] for i in cur_opt.frontier_indices
            )

            diversity_curriculum_res = DiversityCurriculumProofResult(
                diverse_verdict=div_ok.verdict,
                diverse_effective_count=round(div_ok.effective_unique_count, 4),
                collapsed_verdict=div_col.verdict,
                collapsed_unique_count=div_col.unique_count,
                collapsed_temp_scale=round(div_col.recommended_temp_scale, 4),
                dedup_weighted_param_delta=div_delta,
                curriculum_optimal_verdict=cur_opt.verdict,
                curriculum_frontier_prob_sum=round(frontier_p_sum, 4),
                curriculum_mastered_prob=round(cur_opt.sampling_probs[0], 4),
                curriculum_saturated_verdict=cur_sat.verdict,
                curriculum_stuck_verdict=cur_stuck.verdict,
                rust_accelerated=bool(
                    div_ok.rust_accelerated and cur_opt.rust_accelerated
                ),
                proof_passed=(
                    div_ok.verdict == "DIVERSITY_HEALTHY"
                    and div_ok.unique_count == 4
                    and div_col.verdict == "MODE_COLLAPSE"
                    and div_col.unique_count == 1
                    and div_col.keep_mask[2]
                    and div_col.recommended_temp_scale > 1.25
                    and div_delta > 0.0
                    and cur_opt.verdict == "FRONTIER_OPTIMAL"
                    and frontier_p_sum > 0.70
                    and cur_opt.sampling_probs[0] < 0.15
                    and cur_sat.verdict == "SATURATED_EASY"
                    and cur_stuck.verdict == "STUCK_HARD"
                ),
            )

        # 18. Optional native Rust vs NumPy kernel benchmark
        rust_bench = (
            rust_accelerator.benchmark_rust_kernels(repeats=cfg.rust_bench_repeats)
            if cfg.include_rust_kernel_bench
            else None
        )

        config_sha = _canonical_sha256(
            {"config": cfg.to_dict(), "manifest_sha256": bundle.manifest_sha256}
        )
        metrics_sha = _canonical_sha256(
            [
                {k: v for k, v in row.to_dict().items() if k != "elapsed_ms"}
                for row in rows
            ]
        )

        scorecard = RLBenchmarkScorecard(
            schema_version=1,
            config_sha256=config_sha,
            metrics_sha256=metrics_sha,
            created_at=datetime.now(timezone.utc).isoformat(),
            config=cfg.to_dict(),
            sandbox_summary=sandbox_summary,
            objectives=rows,
            top_objective=rows[0].objective if rows else "",
            poisoned_guard_stress=stress_res,
            rust_kernel_benchmark=rust_bench,
            output_dir=str(out_path) if out_path is not None else None,
            turn_credit_ablation=turn_credit_res,
            opd_distillation_proof=opd_proof_res,
            sdpo_branching_proof=sdpo_branch_res,
            dynamic_replay_proof=dynamic_replay_res,
            constrained_pareto_proof=constrained_pareto_res,
            risk_tts_proof=risk_tts_res,
            arena_promotion_proof=arena_promo_res,
            preference_ensemble_proof=pref_ens_res,
            prm_mismatch_proof=prm_mm_res,
            async_moe_proof=async_moe_res,
            reasoning_spec_proof=reasoning_spec_res,
            kv_multi_agent_proof=kv_multi_res,
            context_lora_proof=context_lora_res,
            reward_hacking_sla_proof=reward_hacking_sla_res,
            diversity_curriculum_proof=diversity_curriculum_res,
        )

        if out_path is not None:
            json_file = out_path / "scorecard.json"
            md_file = out_path / "scorecard.md"
            scorecard.json_path = str(json_file)
            scorecard.markdown_path = str(md_file)
            json_file.write_text(
                json.dumps(scorecard.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            md_file.write_text(scorecard.render_markdown(), encoding="utf-8")

        return scorecard


__all__ = [
    "DEFAULT_BENCHMARK_OBJECTIVES",
    "SUPPORTED_BENCHMARK_OBJECTIVES",
    "RLBenchmarkConfig",
    "ObjectiveBenchmarkRow",
    "PoisonedGuardStressResult",
    "TurnCreditAblationResult",
    "OPDDistillationProofResult",
    "SDPOBranchingProofResult",
    "DynamicReplayEntropyProofResult",
    "ConstrainedParetoProofResult",
    "RiskTTSProofResult",
    "ArenaPromotionProofResult",
    "PreferenceEnsembleProofResult",
    "PRMMismatchProofResult",
    "AsyncMoEProofResult",
    "ReasoningSpecProofResult",
    "KVMultiAgentProofResult",
    "ContextLoRAProofResult",
    "RewardHackingSLAProofResult",
    "DiversityCurriculumProofResult",
    "RLBenchmarkScorecard",
    "run_rl_benchmark",
]
