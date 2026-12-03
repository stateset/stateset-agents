"""Frontier model readiness and distributed text fine-tuning commands."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from stateset_agents.cli import app
from stateset_agents.core.frontier_models import FRONTIER_MODELS, get_frontier_model
from stateset_agents.training.frontier_sft import (
    FrontierSFTConfig,
    describe_frontier_sft,
    train_frontier_sft,
)


@app.command("frontier-models")
def frontier_models(
    model: str | None = typer.Option(
        None, "--model", help="Preset key or official model ID"
    ),
) -> None:
    """List pinned checkpoints, adapter targets and explicit training blockers."""
    try:
        models = (get_frontier_model(model),) if model else FRONTIER_MODELS
        typer.echo(json.dumps([item.describe() for item in models], indent=2))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("frontier-sft")
def frontier_sft(
    model: str | None = typer.Option(
        None, "--model", help="Preset key or official model ID"
    ),
    config: Path | None = typer.Option(None, "--config", help="SFT JSON configuration"),
    train_data: Path | None = typer.Option(None, "--train-data"),
    validation_data: Path | None = typer.Option(None, "--validation-data"),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
    write_config: Path | None = typer.Option(None, "--write-config"),
    check_data: bool = typer.Option(False, "--check-data"),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run"),
) -> None:
    """Preview or train a pinned frontier checkpoint with distributed text LoRA."""
    try:
        values = json.loads(config.read_text(encoding="utf-8")) if config else {}
        if not isinstance(values, dict):
            raise ValueError("configuration must be a JSON object")
        values.update(
            {
                name: str(value)
                for name, value in (
                    ("model", model),
                    ("train_data", train_data),
                    ("validation_data", validation_data),
                    ("output_dir", output_dir),
                )
                if value is not None
            }
        )
        settings = FrontierSFTConfig.model_validate(values)
        if write_config:
            write_config.parent.mkdir(parents=True, exist_ok=True)
            write_config.write_text(
                settings.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            typer.echo(str(write_config))
            return
        report = (
            describe_frontier_sft(settings, check_data=check_data)
            if dry_run
            else train_frontier_sft(settings)
        )
        typer.echo(json.dumps(report, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("frontier-rl")
def frontier_rl(
    model: str | None = typer.Option(
        None,
        "--model",
        help="Frontier RL model key, display name, or HF ID (omit or use --list to list all 6).",
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Training backend override (distributed_fsdp_vllm, tinker, river, runpod).",
    ),
    objective: str = typer.Option(
        "dr_cispo",
        "--objective",
        help="RL objective preset (dr_cispo, cispo, dr_grpo, gspo, dapo, grpo).",
    ),
    lora_rank: int = typer.Option(64, "--lora-rank", min=1, max=256),
    lora_alpha: int = typer.Option(128, "--lora-alpha", min=1),
    learning_rate: float = typer.Option(1e-4, "--learning-rate"),
    group_size: int = typer.Option(8, "--group-size", min=2),
    max_completion_length: int = typer.Option(4096, "--max-completion-length", min=1),
    sandbox_domain: str = typer.Option("client_matter", "--sandbox-domain"),
    write_config: Path | None = typer.Option(
        None, "--write-config", help="Write validated RL preview JSON to a file."
    ),
    list_models: bool = typer.Option(
        False, "--list", help="List all 6 audited frontier RL models and exit."
    ),
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Run live FrontierRLRunner rank-64 RL updates instead of previewing.",
    ),
    rounds: int = typer.Option(2, "--rounds", min=1),
    update_epochs: int = typer.Option(
        1,
        "--update-epochs",
        min=1,
        help="Off-policy CISPO optimizer epochs per rollout group (default 1).",
    ),
    tasks_file: Path | None = typer.Option(
        None,
        "--tasks-file",
        help="Optional JSON/JSONL file of custom closed-universe client matter tasks.",
    ),
    output_dir: Path = typer.Option(
        Path("outputs/frontier_rl"),
        "--output-dir",
        help="Output directory for LoRA checkpoints and frontier_rl_metrics.json.",
    ),
    export_bundle: Path | None = typer.Option(
        None,
        "--export-bundle",
        help="Export cluster FSDP2+vLLM or Tinker launch bundle (rl_config.json, launch.sh).",
    ),
    model_path: str | None = typer.Option(
        None,
        "--model-path",
        help="Optional local or HF proxy model override when executing on single-GPU/Colab.",
    ),
    lora_regex: str | None = typer.Option(
        None,
        "--lora-regex",
        help="Optional attention LoRA target regex override for proxy models.",
    ),
    judge_model: str | None = typer.Option(
        None,
        "--judge-model",
        help="Optional live binary LLM judge model (e.g. claude-sonnet-4-6, gpt-4.1).",
    ),
    judge_base_url: str | None = typer.Option(
        None,
        "--judge-base-url",
        help="Optional OpenAI-compatible judge base URL (e.g. http://localhost:8000/v1).",
    ),
    vllm_rollout_url: str | None = typer.Option(
        None,
        "--vllm-rollout-url",
        help="Optional disaggregated vLLM OpenAI-compatible base URL for async rollouts.",
    ),
    vllm_sync_url: str | None = typer.Option(
        None,
        "--vllm-sync-url",
        help="Optional disaggregated vLLM server URL for live per-round LoRA hot-swap sync.",
    ),
    resume_from: Path | None = typer.Option(
        None,
        "--resume-from",
        help="Optional checkpoint directory (or output_dir with latest_checkpoint.json) to resume from.",
    ),
    checkpoint_every_round: bool = typer.Option(
        False,
        "--checkpoint-every-round/--no-checkpoint-every-round",
        help="Persist pickle-free LoRA + AdamW safetensors checkpoints after each RL round.",
    ),
    turn_credit_mode: str = typer.Option(
        "none",
        "--turn-credit-mode",
        help="Per-turn credit assignment mode: none, prm_discounted, gigpo, or hybrid.",
    ),
    step_credit_weight: float = typer.Option(
        0.5,
        "--step-credit-weight",
        help="Weight for GiGPO micro anchor-state step credit or PRM blending (default 0.5).",
    ),
    adaptive_curriculum: bool = typer.Option(
        False,
        "--adaptive-curriculum/--no-adaptive-curriculum",
        help="Prioritize 20-80% frontier-band tasks and synthesize harder self-play variants on mastery.",
    ),
    opd_coef: float = typer.Option(
        0.0,
        "--opd-coef",
        min=0.0,
        help="On-Policy Reverse-KL Policy Distillation coefficient (0.0 disables OPD).",
    ),
    opd_adv_clip: float = typer.Option(
        5.0,
        "--opd-adv-clip",
        help="Symmetric clip bound for dense per-token OPD reverse-KL advantages.",
    ),
    sdpo_coef: float = typer.Option(
        0.0,
        "--sdpo-coef",
        min=0.0,
        help="Zero-teacher Self-Distilled Policy Optimization (SDPO) coefficient (0.0 disables SDPO).",
    ),
    sdpo_adv_clip: float = typer.Option(
        5.0,
        "--sdpo-adv-clip",
        help="Symmetric clip bound for dense per-token SDPO hindsight reverse-KL advantages.",
    ),
    dynamic_sampling: bool = typer.Option(
        False,
        "--dynamic-sampling/--no-dynamic-sampling",
        help="Enable DAPO dynamic oversampling to rescue zero-variance rollout groups.",
    ),
    verified_replay: bool = typer.Option(
        False,
        "--verified-replay/--no-verified-replay",
        help="Enable bounded VerifiedReplayBuffer injection for all-failure zero-variance rollout groups.",
    ),
    overlong_max_len: int = typer.Option(
        0,
        "--overlong-max-len",
        min=0,
        help="Optional DAPO soft overlong response budget in tokens (0 disables).",
    ),
    overlong_cache_len: int = typer.Option(
        0,
        "--overlong-cache-len",
        min=0,
        help="Soft linear-ramp buffer length below --overlong-max-len.",
    ),
    overlong_penalty: float = typer.Option(
        0.0,
        "--overlong-penalty",
        min=0.0,
        help="Maximum DAPO soft overlong punishment magnitude (0.0 disables).",
    ),
    constraint_cost_limit: float | None = typer.Option(
        None,
        "--constraint-cost-limit",
        min=0.0,
        help="Optional Primal-Dual Lagrangian SLA safety cost limit (enables policy_violation constraint).",
    ),
    constraint_dual_lr: float = typer.Option(
        0.25,
        "--constraint-dual-lr",
        min=0.0,
        help="Dual-ascent learning rate for Primal-Dual Lagrangian multipliers.",
    ),
    cvar_alpha: float = typer.Option(
        0.25,
        "--cvar-alpha",
        help="Lower-tail CVaR quantile in (0, 1] for risk-sensitive RL.",
    ),
    cvar_risk_weight: float = typer.Option(
        0.0,
        "--cvar-risk-weight",
        min=0.0,
        max=1.0,
        help="Weight on lower-tail CVaR objective in [0, 1] (0.0 disables CVaR risk shaping).",
    ),
    adaptive_kl_target: float | None = typer.Option(
        None,
        "--adaptive-kl-target",
        help="Optional target k3 KL divergence for AdaptiveKLController.",
    ),
    domain_mix: bool = typer.Option(
        False,
        "--domain-mix/--no-domain-mix",
        help="Enable OnlineDataMixController multiplicative-weights domain balancing.",
    ),
    domain_mix_eta: float = typer.Option(
        0.5,
        "--domain-mix-eta",
        min=0.0,
        help="Learning rate for online domain-mix weight updates.",
    ),
    preference_mode: str = typer.Option(
        "none",
        "--preference-mode",
        help="Optional offline-to-online preference objective: none | dpo | simpo | orpo | ipo.",
    ),
    preference_beta: float = typer.Option(
        0.1,
        "--preference-beta",
        help="Preference temperature/margin scale beta (> 0).",
    ),
    preference_coef: float = typer.Option(
        0.0,
        "--preference-coef",
        min=0.0,
        help="Auxiliary preference gradient weight blended into online RL advantages.",
    ),
    rollout_mismatch_warn_gap: float | None = typer.Option(
        None,
        "--rollout-mismatch-warn-gap",
        min=0.0,
        help="Optional p95 abs logprob gap threshold for FP8/MXFP4 rollout-vs-BF16 trainer mismatch auditing.",
    ),
    rollout_mismatch_tis_cap: float = typer.Option(
        2.0,
        "--rollout-mismatch-tis-cap",
        min=1.0,
        help="Truncated Importance Sampling (TIS) cap for rollout-vs-trainer mismatch correction.",
    ),
    async_staleness_half_life: float | None = typer.Option(
        None,
        "--async-staleness-half-life",
        help="Optional half-life in policy rounds for exponential async staleness decay weighting.",
    ),
    async_staleness_max_lag: int = typer.Option(
        4,
        "--async-staleness-max-lag",
        min=0,
        help="Maximum tolerated policy-version lag before hard-dropping stale async rollouts.",
    ),
    reasoning_target_budget: float | None = typer.Option(
        None,
        "--reasoning-target-budget",
        min=1.0,
        help="Optional target thinking-token budget for adaptive reasoning-budget efficiency shaping.",
    ),
    reasoning_efficiency_weight: float = typer.Option(
        0.15,
        "--reasoning-efficiency-weight",
        min=0.0,
        max=1.0,
        help="Weight on reasoning-budget efficiency reward delta when --reasoning-target-budget is set.",
    ),
    kv_cache_budget_gb: float | None = typer.Option(
        None,
        "--kv-cache-budget-gb",
        min=0.01,
        help="Optional per-node PagedAttention KV-cache GiB budget for prefix-sharing memory telemetry.",
    ),
    kv_bytes_per_token: float = typer.Option(
        131072.0,
        "--kv-bytes-per-token",
        min=1.0,
        help="KV-cache footprint in bytes per token (default 131072 = 128 KiB/token).",
    ),
    context_budget_tokens: float | None = typer.Option(
        None,
        "--context-budget-tokens",
        min=1.0,
        help="Optional context-window token budget for long-horizon trajectory compaction auditing.",
    ),
    lora_max_forgetting_drift: float | None = typer.Option(
        None,
        "--lora-max-forgetting-drift",
        min=0.001,
        help="Optional max anchor-weighted LoRA forgetting drift threshold for spectral plasticity auditing.",
    ),
    reward_hacking_max_length_corr: float | None = typer.Option(
        None,
        "--reward-hacking-max-length-corr",
        min=0.05,
        max=1.0,
        help="Optional max Pearson/Spearman length-vs-reward correlation before flagging reward hacking.",
    ),
    tool_sla_p95_ms: float | None = typer.Option(
        None,
        "--tool-sla-p95-ms",
        min=1.0,
        help="Optional p95 latency SLA ceiling in milliseconds for MCP/sandbox tool circuit-breaker auditing.",
    ),
    diversity_dup_sim_threshold: float | None = typer.Option(
        None,
        "--diversity-dup-sim-threshold",
        min=0.50,
        max=0.9999,
        help="Optional cosine similarity threshold for trajectory deduplication & mode-collapse auditing.",
    ),
    curriculum_mastery_threshold: float | None = typer.Option(
        None,
        "--curriculum-mastery-threshold",
        min=0.55,
        max=1.0,
        help="Optional pass-rate mastery threshold for ZPD curriculum frontier scheduling telemetry.",
    ),
) -> None:
    """Preview, export cluster launch bundles, or execute rank-64 Dr. GRPO + CISPO RL."""
    from stateset_agents.core.client_matter_sandbox import load_client_matter_tasks
    from stateset_agents.rewards.rubric_reward import create_llm_rubric_judge
    from stateset_agents.training.frontier_rl import (
        FRONTIER_RL_MODELS,
        FrontierRLConfig,
        FrontierRLRunner,
        VLLMLoRASyncClient,
        create_vllm_rollout_fn,
        describe_frontier_rl,
        export_frontier_rl_launch_bundle,
    )

    try:
        if list_models or model is None:
            typer.echo(
                json.dumps(
                    [spec.to_dict() for spec in FRONTIER_RL_MODELS.values()], indent=2
                )
            )
            return
        cfg = FrontierRLConfig(
            model=model,
            backend=backend,
            objective=objective,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            learning_rate=learning_rate,
            rollout_group_size=group_size,
            max_completion_length=max_completion_length,
            sandbox_domain=sandbox_domain,
        )
        if export_bundle is not None:
            bundle = export_frontier_rl_launch_bundle(
                cfg,
                export_bundle,
                rounds=rounds,
                update_epochs=update_epochs,
                tasks_file=str(tasks_file) if tasks_file is not None else None,
                judge_model=judge_model,
                vllm_rollout_url=vllm_rollout_url,
                vllm_sync_url=vllm_sync_url,
                checkpoint_every_round=checkpoint_every_round or bool(vllm_sync_url),
            )
            typer.echo(json.dumps(bundle, indent=2))
            return
        if execute:
            tasks = (
                load_client_matter_tasks(tasks_file) if tasks_file is not None else None
            )
            judge = (
                create_llm_rubric_judge(judge_model, base_url=judge_base_url)
                if judge_model
                else None
            )
            sync_client = VLLMLoRASyncClient(vllm_sync_url) if vllm_sync_url else None
            base_served_model = model_path or cfg.spec.model_id
            rollout_fn = (
                create_vllm_rollout_fn(
                    base_url=vllm_rollout_url,
                    model=base_served_model,
                    max_steps=cfg.max_steps,
                    active_model_fn=(
                        (lambda: sync_client.active_adapter or base_served_model)
                        if sync_client is not None
                        else None
                    ),
                )
                if vllm_rollout_url
                else None
            )
            runner = FrontierRLRunner(
                cfg,
                model_path_override=model_path,
                lora_target_regex_override=lora_regex,
                judge=judge,
                rollout_fn=rollout_fn,
                update_epochs=update_epochs,
            )
            c_specs = None
            if constraint_cost_limit is not None:
                from stateset_agents.training.constrained_rl import ConstraintSpec

                c_specs = [
                    ConstraintSpec(
                        name="policy_violation",
                        cost_limit=float(constraint_cost_limit),
                        dual_lr=float(constraint_dual_lr),
                    )
                ]
            result = runner.train_client_matters(
                tasks,
                rounds=rounds,
                output_dir=output_dir,
                resume_from=resume_from,
                checkpoint_every_round=checkpoint_every_round,
                vllm_sync_client=sync_client,
                turn_credit_mode=turn_credit_mode,
                step_credit_weight=step_credit_weight,
                use_adaptive_curriculum=adaptive_curriculum,
                opd_coef=opd_coef,
                opd_adv_clip=opd_adv_clip,
                sdpo_coef=sdpo_coef,
                sdpo_adv_clip=sdpo_adv_clip,
                enable_dynamic_sampling=dynamic_sampling,
                enable_verified_replay=verified_replay,
                overlong_max_length=overlong_max_len,
                overlong_cache_length=overlong_cache_len,
                overlong_penalty=overlong_penalty,
                constraint_specs=c_specs,
                cvar_alpha=cvar_alpha,
                cvar_risk_weight=cvar_risk_weight,
                adaptive_kl_target=adaptive_kl_target,
                enable_domain_mix=domain_mix,
                domain_mix_eta=domain_mix_eta,
                preference_mode=preference_mode,
                preference_beta=preference_beta,
                preference_coef=preference_coef,
                rollout_mismatch_warn_gap=rollout_mismatch_warn_gap,
                rollout_mismatch_tis_cap=rollout_mismatch_tis_cap,
                async_staleness_half_life=async_staleness_half_life,
                async_staleness_max_lag=async_staleness_max_lag,
                reasoning_target_budget=reasoning_target_budget,
                reasoning_efficiency_weight=reasoning_efficiency_weight,
                kv_cache_budget_gb=kv_cache_budget_gb,
                kv_bytes_per_token=kv_bytes_per_token,
                context_budget_tokens=context_budget_tokens,
                lora_max_forgetting_drift=lora_max_forgetting_drift,
                reward_hacking_max_length_corr=reward_hacking_max_length_corr,
                tool_sla_p95_ms=tool_sla_p95_ms,
                diversity_dup_sim_threshold=diversity_dup_sim_threshold,
                curriculum_mastery_threshold=curriculum_mastery_threshold,
            )
            typer.echo(json.dumps(result.to_dict(), indent=2))
            return
        preview = describe_frontier_rl(cfg)
        if write_config is not None:
            write_config.parent.mkdir(parents=True, exist_ok=True)
            write_config.write_text(
                json.dumps(preview, indent=2) + "\n", encoding="utf-8"
            )
            typer.echo(str(write_config))
            return
        typer.echo(json.dumps(preview, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("controlled-study")
def controlled_study(
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Optional directory to write study_manifest.json and appendix_training_config.md.",
    ),
    primary_backend: str = typer.Option(
        "distributed_fsdp_vllm",
        "--primary-backend",
        help="Backend for Muse Spark Open, Nemotron 3.5 Super VL, Beam 1.0, and GLM-5.3.",
    ),
    pre_release_backend: str = typer.Option(
        "tinker",
        "--pre-release-backend",
        help="Backend for Inkling 2 Small (supports fine-tuning prior to weight release).",
    ),
    lora_rank: int = typer.Option(64, "--lora-rank", min=1, max=256),
    learning_rate: float = typer.Option(1e-4, "--learning-rate"),
    group_size: int = typer.Option(8, "--group-size", min=2),
    smoke: bool = typer.Option(
        False,
        "--smoke",
        help="Run offline closed-universe ClientMatterSandbox Dr. GRPO smoke rollouts.",
    ),
    export_bundles: bool = typer.Option(
        False,
        "--export-bundles",
        help="Also emit per-model cluster FSDP2+vLLM/Tinker launch bundles and run_all_5_models.sh inside --output-dir.",
    ),
    rounds: int = typer.Option(4, "--rounds", min=1),
    update_epochs: int = typer.Option(2, "--update-epochs", min=1),
    tasks_file: Path | None = typer.Option(
        None,
        "--tasks-file",
        help="Optional custom JSON/JSONL closed-universe client matter tasks file.",
    ),
    judge_model: str | None = typer.Option(
        None,
        "--judge-model",
        help="Shared binary LLM judge model for all 5 models (default: study config).",
    ),
    vllm_rollout_url: str | None = typer.Option(
        None,
        "--vllm-rollout-url",
        help="Optional disaggregated vLLM rollout server URL for FSDP bundles.",
    ),
) -> None:
    """Validate the 5-model controlled RL study controls and export its Appendix/cluster kit."""
    from stateset_agents.core.client_matter_sandbox import load_client_matter_tasks
    from stateset_agents.training.controlled_study import (
        ControlledStudyConfig,
        OptimizationStackConfig,
        build_controlled_run_plans,
        default_frontier_study_models,
        export_study_bundle,
        export_study_launch_bundles,
        run_offline_sandbox_stack_smoke_sync,
        validate_study_controls,
    )

    try:
        custom_tasks = (
            tuple(load_client_matter_tasks(tasks_file))
            if tasks_file is not None
            else None
        )
        cfg_kwargs: dict[str, object] = {
            "models": default_frontier_study_models(
                primary_training_backend=primary_backend,
                pre_release_backend=pre_release_backend,
            ),
            "optimization": OptimizationStackConfig(
                lora_rank=lora_rank,
                lora_alpha=lora_rank * 2,
                learning_rate=learning_rate,
                rollout_group_size=group_size,
            ),
        }
        if judge_model:
            cfg_kwargs["judge_model"] = judge_model
        if custom_tasks is not None:
            cfg_kwargs["tasks"] = custom_tasks
        cfg = ControlledStudyConfig(**cfg_kwargs)  # type: ignore[arg-type]
        plans = build_controlled_run_plans(cfg)
        controls = validate_study_controls(plans)
        payload: dict[str, object] = {
            "study_name": cfg.study_name,
            "controls": controls,
            "models": [p.model.to_dict() for p in plans],
        }
        if smoke:
            payload["sandbox_smoke"] = run_offline_sandbox_stack_smoke_sync(cfg)
        if export_bundles and output_dir is None:
            raise ValueError("--export-bundles requires --output-dir")
        if output_dir is not None:
            if export_bundles:
                payload["bundle"] = export_study_launch_bundles(
                    output_dir,
                    cfg,
                    plans,
                    rounds=rounds,
                    update_epochs=update_epochs,
                    tasks_file=str(tasks_file) if tasks_file is not None else None,
                    judge_model=judge_model,
                    vllm_rollout_url=vllm_rollout_url,
                )
            else:
                payload["bundle"] = export_study_bundle(output_dir, cfg, plans)
        typer.echo(json.dumps(payload, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("tinker-rl")
def tinker_rl(
    base_model: str = typer.Option(
        "thinkingmachines/Inkling-2-Small",
        "--base-model",
        help="Tinker base model ID (default: thinkingmachines/Inkling-2-Small).",
    ),
    lora_rank: int = typer.Option(64, "--lora-rank", min=1, max=256),
    learning_rate: float = typer.Option(1e-4, "--learning-rate"),
    group_size: int = typer.Option(8, "--group-size", min=2),
    rounds: int = typer.Option(4, "--rounds", min=1),
    max_tokens: int = typer.Option(1024, "--max-tokens", min=1),
    max_steps: int = typer.Option(12, "--max-steps", min=1),
    loss_fn: str = typer.Option(
        "cispo", "--loss-fn", help="Tinker RL loss (cispo, importance_sampling, ppo)."
    ),
    output_dir: Path = typer.Option(
        Path("outputs/tinker_rl"),
        "--output-dir",
        help="Directory for tinker_checkpoint.json and round metrics.",
    ),
    judge_model: str | None = typer.Option(
        None,
        "--judge-model",
        help="Optional live binary LLM judge model (e.g. claude-sonnet-4-6, gpt-4.1).",
    ),
    judge_base_url: str | None = typer.Option(
        None,
        "--judge-base-url",
        help="Optional OpenAI-compatible judge base URL (e.g. http://localhost:8000/v1).",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--no-dry-run",
        help="Preview validated config (default) or execute live TinkerRLRunner.",
    ),
) -> None:
    """Preview or execute online Tinker RL (Inkling 2 Small, r=64 CISPO + Dr. GRPO)."""
    from stateset_agents.remote.tinker_rl import TinkerRLConfig, TinkerRLRunner
    from stateset_agents.rewards.rubric_reward import create_llm_rubric_judge

    try:
        cfg = TinkerRLConfig(
            base_model=base_model,
            lora_rank=lora_rank,
            learning_rate=learning_rate,
            rollout_group_size=group_size,
            rounds=rounds,
            max_tokens=max_tokens,
            max_steps=max_steps,
            loss_fn=loss_fn,
        )
        if dry_run:
            typer.echo(
                json.dumps(
                    {
                        "dry_run": True,
                        "provider": "tinker",
                        "rollout_backend": "stateset_sandboxes",
                        "judge_model": judge_model or "deterministic",
                        "config": cfg.to_dict(),
                        "loss_fn_config": cfg.loss_fn_config(),
                    },
                    indent=2,
                )
            )
            return
        judge = (
            create_llm_rubric_judge(judge_model, base_url=judge_base_url)
            if judge_model
            else None
        )
        runner = TinkerRLRunner(cfg, judge=judge)
        result = runner.train_client_matters(output_dir=output_dir)
        typer.echo(json.dumps(result.to_dict(), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("compile-sandbox")
def compile_sandbox(
    traces: Path | None = typer.Option(
        None,
        "--traces",
        help="Path to production trace .json or .jsonl file (OpenAI chat or StateSet trace format).",
    ),
    demo: bool = typer.Option(
        False,
        "--demo",
        help="Compile the 3 built-in multi-domain demo traces without an input file.",
    ),
    output_dir: Path = typer.Option(
        Path("outputs/compiled_sandboxes"),
        "--output-dir",
        help="Output directory for compiled_tasks.jsonl, compiled_client_matters.jsonl, canary_report.json, and manifest.json.",
    ),
    min_separation: float = typer.Option(
        0.25,
        "--min-separation",
        help="Minimum golden-vs-adversarial reward margin required for canary verification.",
    ),
    max_steps: int = typer.Option(
        12,
        "--max-steps",
        help="Maximum confined tool steps per compiled replay episode.",
    ),
    include_failed: bool = typer.Option(
        False,
        "--include-failed/--skip-failed",
        help="Include traces labeled passed=false (default skips failed traces).",
    ),
    require_canary_pass: bool = typer.Option(
        True,
        "--require-canary-pass/--allow-canary-warn",
        help="Fail closed if any compiled rubric fails anti-reward-hacking canary separation.",
    ),
) -> None:
    """Compile production agent traces into offline replay sandboxes, binary rubrics, and RL tasks."""
    from stateset_agents.core.trace_sandbox_compiler import (
        compile_traces_to_bundle,
        demo_production_traces,
        load_production_traces,
    )

    try:
        if traces is None and not demo:
            raise ValueError("Provide --traces <path.jsonl> or pass --demo.")
        records = (
            demo_production_traces()
            if (demo and traces is None)
            else load_production_traces(traces)  # type: ignore[arg-type]
        )
        report = compile_traces_to_bundle(
            records,
            output_dir,
            min_separation=min_separation,
            max_steps=max_steps,
            include_failed_traces=include_failed,
            require_canary_pass=require_canary_pass,
        )
        typer.echo(json.dumps(report.to_dict(), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("benchmark-rl")
def benchmark_rl(
    objectives: str = typer.Option(
        "dr_cispo,gspo,dapo,grpo",
        "--objectives",
        help="Comma-separated RL objectives to compare head-to-head (dr_cispo,cispo,dr_grpo,gspo,dapo,grpo).",
    ),
    rounds: int = typer.Option(
        3,
        "--rounds",
        min=1,
        max=20,
        help="Training rounds per objective from identical initial weights.",
    ),
    group_size: int = typer.Option(
        4,
        "--group-size",
        min=2,
        max=32,
        help="Rollouts per task group.",
    ),
    traces: Path | None = typer.Option(
        None,
        "--traces",
        help="Optional production trace .json/.jsonl file to compile into verifiable sandboxes (defaults to demo traces).",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Optional directory to write tamper-evident scorecard.json and scorecard.md.",
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic random seed."),
    health_guard: bool = typer.Option(
        True,
        "--health-guard/--no-health-guard",
        help="Enable Rust v0.3.0 Kish ESS / Schulman k3 KL off-policy rollout health guard.",
    ),
    stress_test: bool = typer.Option(
        True,
        "--stress-test/--no-stress-test",
        help="Include guarded-vs-unguarded poisoned off-policy rollback stress test.",
    ),
    rust_bench: bool = typer.Option(
        True,
        "--rust-bench/--no-rust-bench",
        help="Include native Rust stateset_rl_core vs NumPy kernel micro-benchmark.",
    ),
    as_markdown: bool = typer.Option(
        False,
        "--markdown",
        help="Print the GitHub-flavored Markdown scorecard instead of JSON.",
    ),
    sdpo_branching_proof: bool = typer.Option(
        True,
        "--sdpo-branching-proof/--no-sdpo-branching-proof",
        help="Include zero-teacher SDPO plateau-escape and entropy-guided branching TreeRPO proof.",
    ),
    dynamic_replay_proof: bool = typer.Option(
        True,
        "--dynamic-replay-proof/--no-dynamic-replay-proof",
        help="Include DAPO dynamic replay rescue, soft overlong shaping, and entropy watchdog proof.",
    ),
    constrained_pareto_proof: bool = typer.Option(
        True,
        "--constrained-pareto-proof/--no-constrained-pareto-proof",
        help="Include Primal-Dual Lagrangian constraint enforcement, Pareto frontier, and reward-hacking drift proof.",
    ),
    risk_tts_proof: bool = typer.Option(
        True,
        "--risk-tts-proof/--no-risk-tts-proof",
        help="Include CVaR tail-safe RL, Adaptive KL control, and Best-of-N test-time scaling calibration proof.",
    ),
    arena_promotion_proof: bool = typer.Option(
        True,
        "--arena-promotion-proof/--no-arena-promotion-proof",
        help="Include Bradley-Terry Elo arena, paired bootstrap promotion gate, and online domain-mix proof.",
    ),
    preference_ensemble_proof: bool = typer.Option(
        True,
        "--preference-ensemble-proof/--no-preference-ensemble-proof",
        help="Include offline-to-online DPO/SimPO/ORPO/IPO preference alignment and Verifier Ensemble Meta-Judge proof.",
    ),
    prm_mismatch_proof: bool = typer.Option(
        True,
        "--prm-mismatch-proof/--no-prm-mismatch-proof",
        help="Include PRM multi-step beam early-pruning and FP8/MXFP4 rollout-vs-trainer TIS mismatch calibration proof.",
    ),
    async_moe_proof: bool = typer.Option(
        True,
        "--async-moe-proof/--no-async-moe-proof",
        help="Include disaggregated async staleness decay and MoE expert router load-balancing collapse guard proof.",
    ),
    reasoning_spec_proof: bool = typer.Option(
        True,
        "--reasoning-spec-proof/--no-reasoning-spec-proof",
        help="Include adaptive reasoning-budget controller and speculative draft-verify rollout gate proof.",
    ),
    kv_multi_agent_proof: bool = typer.Option(
        True,
        "--kv-multi-agent-proof/--no-kv-multi-agent-proof",
        help="Include PagedAttention KV-cache prefix-sharing scheduler and multi-agent tool-dependency credit proof.",
    ),
    context_lora_proof: bool = typer.Option(
        True,
        "--context-lora-proof/--no-context-lora-proof",
        help="Include context-window compaction auditor and LoRA spectral plasticity / forgetting guard proof.",
    ),
    reward_hacking_sla_proof: bool = typer.Option(
        True,
        "--reward-hacking-sla-proof/--no-reward-hacking-sla-proof",
        help="Include verifier reward-hacking auditor and tool-call latency/cost SLA circuit-breaker proof.",
    ),
    diversity_curriculum_proof: bool = typer.Option(
        True,
        "--diversity-curriculum-proof/--no-diversity-curriculum-proof",
        help="Include trajectory deduplication / mode-collapse guard and ZPD curriculum frontier proof.",
    ),
) -> None:
    """Run a controlled multi-algorithm RL benchmark scorecard (dr_cispo vs gspo vs dapo vs grpo)."""
    from stateset_agents.evaluation.rl_benchmark import (
        RLBenchmarkConfig,
        run_rl_benchmark,
    )

    try:
        parsed_objectives = tuple(
            o.strip().lower() for o in objectives.split(",") if o.strip()
        )
        cfg = RLBenchmarkConfig(
            objectives=parsed_objectives,
            rounds=rounds,
            group_size=group_size,
            seed=seed,
            rollout_health_guard=health_guard,
            include_poisoned_stress_test=stress_test,
            include_rust_kernel_bench=rust_bench,
            traces_path=str(traces) if traces is not None else None,
            include_sdpo_branching_proof=sdpo_branching_proof,
            include_dynamic_replay_proof=dynamic_replay_proof,
            include_constrained_pareto_proof=constrained_pareto_proof,
            include_risk_tts_proof=risk_tts_proof,
            include_arena_promotion_proof=arena_promotion_proof,
            include_preference_ensemble_proof=preference_ensemble_proof,
            include_prm_mismatch_proof=prm_mismatch_proof,
            include_async_moe_proof=async_moe_proof,
            include_reasoning_spec_proof=reasoning_spec_proof,
            include_kv_multi_agent_proof=kv_multi_agent_proof,
            include_context_lora_proof=context_lora_proof,
            include_reward_hacking_sla_proof=reward_hacking_sla_proof,
            include_diversity_curriculum_proof=diversity_curriculum_proof,
        )
        scorecard = run_rl_benchmark(cfg, output_dir=output_dir)
        if as_markdown:
            typer.echo(scorecard.render_markdown())
        else:
            typer.echo(json.dumps(scorecard.to_dict(), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
