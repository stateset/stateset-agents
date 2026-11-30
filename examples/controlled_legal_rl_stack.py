#!/usr/bin/env python3
"""End-to-end runnable demo of the StateSet Controlled Multi-Model Legal RL Stack.

Demonstrates:
1. Closed-universe Client Matter Sandboxes (key + peripheral docs, confined tools)
2. Hierarchical Issue-Group Binary Rubric Reward (zero explicit length penalty)
3. Rank-64 LoRA + CISPO + Dr. GRPO (`dr_cispo`) optimization controls
4. Nemotron 3.5 Super VL anchor hyperparameter sweep transferred to Muse Spark Open,
   Beam 1.0, GLM-5.3 (distributed FSDP+vLLM) and Inkling 2 Small (Tinker) on StateSet Sandboxes
5. Running ControlledStudyRunner + exporting SHA-256 study manifest, Appendix A-D,
   and per-model cluster launch bundles
"""

from __future__ import annotations

import json
from pathlib import Path

from stateset_agents.training.controlled_study import (
    ControlledModelRunPlan,
    ControlledStudyConfig,
    ControlledStudyRunner,
    ModelStudyOutcome,
    StudyModelSpec,
    SweepTrialResult,
    build_controlled_run_plans,
    export_study_launch_bundles,
    run_offline_sandbox_stack_smoke_sync,
)


def _offline_sweep_evaluator(
    anchor: StudyModelSpec, lr: float, group_size: int
) -> SweepTrialResult:
    """Deterministic illustrative sweep evaluator for offline dry runs."""
    lr_bonus = 0.14 if lr == 1e-4 else (0.08 if lr == 3e-5 else 0.05)
    gs_bonus = 0.09 if group_size == 8 else (0.06 if group_size == 16 else 0.02)
    reward = round(0.66 + lr_bonus + gs_bonus, 4)
    return SweepTrialResult(
        anchor_model=anchor.display_name,
        learning_rate=lr,
        rollout_group_size=group_size,
        validation_reward=reward,
        criteria_pass_rate=round(min(1.0, reward + 0.03), 4),
        issue_group_pass_rate=round(max(0.0, reward - 0.04), 4),
        all_pass_rate=round(max(0.0, reward - 0.16), 4),
    )


def _offline_model_evaluator(plan: ControlledModelRunPlan) -> ModelStudyOutcome:
    """Deterministic offline evaluation summary for the example script."""
    base_scores = {
        "Muse Spark Open": 0.88,
        "Nemotron 3.5 Super VL": 0.85,
        "Beam 1.0": 0.90,
        "GLM-5.3": 0.86,
        "Inkling 2 Small": 0.87,
    }
    score = base_scores.get(plan.model.display_name, 0.84)
    return ModelStudyOutcome(
        display_name=plan.model.display_name,
        model_id=plan.model.model_id,
        training_backend=plan.model.training_backend,
        learning_rate=plan.optimization.learning_rate,
        rollout_group_size=plan.optimization.rollout_group_size,
        mean_reward=score,
        criteria_pass_rate=score,
        issue_group_pass_rate=round(score - 0.03, 4),
        all_pass_rate=round(score - 0.10, 4),
        mean_completion_tokens=410.0,
        episodes_evaluated=len(plan.matter_ids) * plan.optimization.rollout_group_size,
    )


def main() -> None:
    cfg = ControlledStudyConfig()
    out_dir = Path("outputs/controlled_legal_rl_stack")
    study = ControlledStudyRunner(cfg).run(
        sweep_evaluator=_offline_sweep_evaluator,
        model_runner=_offline_model_evaluator,
        output_dir=out_dir,
    )
    smoke = run_offline_sandbox_stack_smoke_sync(cfg)
    plans = build_controlled_run_plans(cfg)
    cluster_kit = export_study_launch_bundles(out_dir / "cluster_kit", cfg, plans)

    print("=== Controlled Multi-Model RL Stack Smoke ===")
    print(
        json.dumps(
            {
                "anchor_sweep_winner": study["sweep_selection"],
                "leaderboard_top": study["leaderboard"][0],
                "sandbox_smoke": {
                    "strong_beats_partial": smoke["strong_beats_partial"],
                    "group_advantages": smoke["group_advantages"],
                },
                "master_launch_script": cluster_kit["master_launch_script"],
                "results_path": study["results_path"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
