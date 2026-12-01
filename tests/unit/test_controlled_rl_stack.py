"""Comprehensive unit & integration tests for the Controlled Multi-Model RL Stack:
- Closed-Universe Client Matter Sandbox (7th domain in MultiDomainSandboxPool + River bridge)
- Hierarchical Issue-Group Binary Rubric Reward (LLM judge + deterministic, zero length penalty)
- Rank-64 LoRA + Dr. GRPO / CISPO (`dr_cispo`) optimization & River `dr_grpo` normalization
- 5-Model Frontier Catalog, Nemotron 3.5 Super VL Anchor Sweep, Control Verification & Appendix Export
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    default_client_matter_tasks,
)
from stateset_agents.core.sandbox_pool import MultiDomainSandboxPool
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.remote.model_catalog import get_model_support
from stateset_agents.remote.river_environment import river_mcp_sandbox_factory
from stateset_agents.remote.river_rl import RiverRLConfig, normalize_datums
from stateset_agents.rewards.rubric_reward import (
    CriterionVerdict,
    HierarchicalRubricReward,
    LLMRubricJudge,
    RubricCriterion,
    RubricRewardConfig,
    score_rubric_verdicts,
)
from stateset_agents.training.controlled_study import (
    ControlledStudyConfig,
    SweepTrialResult,
    build_controlled_run_plans,
    compute_dr_grpo_group_advantages,
    export_study_bundle,
    render_appendix_markdown,
    run_anchor_hyperparameter_sweep,
    run_offline_sandbox_stack_smoke,
    validate_study_controls,
)
from stateset_agents.training.objectives import (
    OBJECTIVES,
    compute_advantages,
    policy_loss,
)


def test_new_stack_modules_have_zero_eager_torch_imports() -> None:
    code = (
        "import sys; "
        "import stateset_agents.rewards.rubric_reward; "
        "import stateset_agents.core.client_matter_sandbox; "
        "import stateset_agents.training.controlled_study; "
        "import stateset_agents.training.frontier_rl; "
        "import stateset_agents.remote.tinker_rl; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_hierarchical_rubric_reward_exact_formula_and_zero_length_penalty() -> None:
    cfg = RubricRewardConfig(
        criteria_weight=0.50,
        issue_group_weight=0.35,
        all_pass_bonus=0.15,
    )
    assert cfg.length_penalty == 0.0

    with pytest.raises(ValueError, match="length_penalty"):
        RubricRewardConfig(length_penalty=0.05)

    # 4 criteria across 2 issue groups: group A passes in full (2/2), group B passes 1/2
    verdicts = [
        CriterionVerdict("c1", "group_a", True),
        CriterionVerdict("c2", "group_a", True),
        CriterionVerdict("c3", "group_b", True),
        CriterionVerdict("c4", "group_b", False),
    ]
    partial = score_rubric_verdicts(verdicts, cfg)
    assert partial["criteria_fraction"] == pytest.approx(0.75)
    assert partial["issue_group_fraction"] == pytest.approx(0.50)
    assert partial["all_criteria_passed"] is False
    assert partial["all_pass_bonus_awarded"] == 0.0
    assert partial["length_penalty"] == 0.0
    assert partial["reward"] == pytest.approx(0.50 * 0.75 + 0.35 * 0.50)

    # All 4 criteria pass -> full criteria + full issue groups + all-pass bonus = 1.0
    all_pass = score_rubric_verdicts([replace(v, passed=True) for v in verdicts], cfg)
    assert all_pass["criteria_fraction"] == pytest.approx(1.0)
    assert all_pass["issue_group_fraction"] == pytest.approx(1.0)
    assert all_pass["all_criteria_passed"] is True
    assert all_pass["all_pass_bonus_awarded"] == pytest.approx(0.15)
    assert all_pass["reward"] == pytest.approx(1.0)


def test_llm_rubric_judge_parses_json_and_fails_closed() -> None:
    criteria = (
        RubricCriterion("c1", "States the 15-day notice rule", "notice"),
        RubricCriterion("c2", "States the $1,500 fee", "fees"),
    )

    async def _fake_llm(prompt: str) -> str:
        if "c1" in prompt:
            return '```json\n{"passed": true, "rationale": "Notice period cited."}\n```'
        return "not valid json at all"

    judge = LLMRubricJudge(_fake_llm, judge_model="mock-judge", strict_fail_closed=True)
    reward_fn = HierarchicalRubricReward(criteria=criteria, judge=judge)
    result = asyncio.run(
        reward_fn.compute_reward(
            [
                ConversationTurn(
                    role="assistant", content="15 days written notice required."
                )
            ],
            context={"instruction": "Summarize notice and fees."},
        )
    )
    assert result.metadata["criteria_passed"] == 1
    assert result.metadata["criteria_total"] == 2
    assert result.metadata["issue_groups_passed"] == 1
    assert result.metadata["all_criteria_passed"] is False
    assert result.breakdown["length_penalty"] == 0.0
    assert result.score == pytest.approx(0.50 * 0.5 + 0.35 * 0.5)


def test_client_matter_sandbox_tools_confinement_and_grading() -> None:
    tasks = default_client_matter_tasks()
    assert len(tasks) == 3
    task = tasks[0]
    sb = ClientMatterSandbox(task=task)

    files_res = sb.call_tool("list_matter_files", {})
    assert not files_res["isError"]
    names = {f["filename"] for f in files_res["files"]}
    assert set(task.key_filenames).issubset(names)
    assert set(task.peripheral_filenames).issubset(names)

    # Path traversal and outside-matter reads must fail closed
    assert sb.call_tool("read_document", {"filename": "../etc/passwd"})["isError"]
    assert sb.call_tool("read_document", {"filename": "missing.txt"})["isError"]

    # Search across closed-universe matter finds controlling amendment
    search_res = sb.call_tool("search_matter", {"query": "Permitted Transfer"})
    assert not search_res["isError"]
    assert any(
        m["filename"] == "first_amendment_2024.txt" for m in search_res["matches"]
    )

    doc_res = sb.call_tool("read_document", {"filename": "first_amendment_2024.txt"})
    assert not doc_res["isError"]
    assert "Permitted Transfer" in doc_res["content"]

    draft_res = sb.call_tool(
        "draft_work_product",
        {
            "title": "Acme Lease Assignment Memo",
            "content": (
                "Master Lease Section 12.2 deems a merger an assignment requiring consent, "
                "but First Amendment Section 3 creates a Permitted Transfer carve-out for "
                "Vertex's $62M net worth (exceeding $50M). Acme must send 15 days prior to "
                "closing written notice with certified financial statements and pay $1,500. "
                "Harborview counsel's October 2026 email reserves Section 18.1 remedies, "
                "subject to a 15 business days cure period."
            ),
        },
    )
    assert draft_res["saved"] is True
    assert sb.call_tool("read_draft", {})["revision"] == 1

    done_res = sb.call_tool("signal_complete", {"summary": "Ready for partner review."})
    assert done_res["done"] is True
    assert sb.is_done is True

    score, details = sb.verify(None, [])
    assert score == pytest.approx(1.0)
    assert details["verified"] is True
    assert details["all_criteria_passed"] is True
    assert details["workspace"]["key_files_read"] == ["first_amendment_2024.txt"]
    assert details["workspace"]["peripheral_files_read"] == []


def test_client_matter_execution_limit_and_river_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    tiny_task = replace(default_client_matter_tasks()[0], max_steps=2)
    sb = ClientMatterSandbox(task=tiny_task)
    assert not sb.call_tool("list_matter_files", {})["isError"]
    assert not sb.call_tool("list_matter_files", {})["isError"]
    assert sb.execution_limit_reached is True
    over = sb.call_tool("search_matter", {"query": "Lease"})
    assert over["isError"] is True
    assert over["done"] is True

    # Verify River sandbox factory supports client_matter cleanly (even without river-client wheel)
    assert "client_matter" in MultiDomainSandboxPool.SUPPORTED_DOMAINS

    class _StubEnv:
        pass

    class _StubStepResult:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    fake_rl = types.SimpleNamespace(Env=_StubEnv, StepResult=_StubStepResult)
    fake_river = types.ModuleType("river_client")
    fake_river.rl = fake_rl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "river_client", fake_river)

    factory = river_mcp_sandbox_factory("client_matter", max_turns=4)
    env = factory()
    msgs = asyncio.run(env.reset({"case_id": "river-matter-smoke"}))
    assert isinstance(msgs, list) and len(msgs) == 1


def test_dr_cispo_objective_chunked_loss_and_river_dr_grpo_normalization() -> None:
    torch = pytest.importorskip("torch")
    from stateset_agents.training.chunked_rl_loss import chunked_rl_policy_loss

    # 1. PolicyObjective preset matches Dr. GRPO + CISPO exactly
    obj = OBJECTIVES["dr_cispo"]
    assert obj.advantage == "group_mean"
    assert obj.clip == "cispo"
    assert obj.aggregate == "seq_sum_const"

    rewards = torch.tensor([1.0, 0.5, 0.0, 0.5])
    group_ids = torch.tensor([0, 0, 0, 0])
    adv = compute_advantages(rewards, group_ids, obj)
    # Exact reward - mean(rewards) with NO std division
    assert torch.allclose(adv, torch.tensor([0.5, 0.0, -0.5, 0.0]), atol=1e-6)
    assert compute_dr_grpo_group_advantages([1.0, 0.5, 0.0, 0.5]) == [
        0.5,
        0.0,
        -0.5,
        0.0,
    ]

    # 2. Chunked dr_cispo loss produces finite gradients and respects constant-length norm
    torch.manual_seed(11)
    bsz, seq_len, hidden_dim, vocab_size = 2, 16, 12, 64
    h = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    w = torch.randn(vocab_size, hidden_dim, requires_grad=True)
    ids = torch.randint(0, vocab_size, (bsz, seq_len))
    mask = torch.ones(bsz, seq_len)
    mask[:, :4] = 0.0
    old_lp = torch.full((bsz, seq_len - 1), -2.5)
    roll_lp = old_lp - 0.15

    res = chunked_rl_policy_loss(
        h,
        w,
        ids,
        mask,
        old_lp,
        torch.tensor([0.5, -0.5]),
        algorithm="dr_cispo",
        rollout_logprobs=roll_lp,
        tis_clip_max=2.0,
        chunk_size=8,
        max_completion_length=32,
    )
    res["loss"].backward()
    assert torch.isfinite(res["loss"])
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    # Cross-check with declarative objectives.policy_loss on the same logprobs
    logits = torch.nn.functional.linear(h.detach(), w.detach())
    from stateset_agents.training.rl_losses import gather_token_logprobs

    cur_lp, shifted_mask = gather_token_logprobs(logits, ids, mask)
    ref_obj = obj.with_(max_completion_length=32)
    ref_out = policy_loss(
        logp_cur=cur_lp,
        logp_old=old_lp,
        mask=shifted_mask,
        advantages=torch.tensor([0.5, -0.5]),
        objective=ref_obj,
    )
    chunk_no_tis = chunked_rl_policy_loss(
        h.detach(),
        w.detach(),
        ids,
        mask,
        old_lp,
        torch.tensor([0.5, -0.5]),
        algorithm="dr_cispo",
        chunk_size=8,
        max_completion_length=32,
    )
    assert float(chunk_no_tis["pg_loss"]) == pytest.approx(
        float(ref_out.loss.item()), abs=1e-5
    )

    # 3. River RL dr_grpo normalization divides by retained * constant_length (no length bias)
    rcfg = RiverRLConfig(loss_fn="cispo", normalization="dr_grpo")
    assert rcfg.normalization == "dr_grpo"
    datums = [
        {"advantages": [0.0, 0.5, 0.5]},  # 2 active tokens
        {"advantages": [0.0, -0.5, -0.5, -0.5, -0.5]},  # 4 active tokens
    ]
    normed, total_toks = normalize_datums(datums, "dr_grpo", constant_length=10)
    assert total_toks == 6
    # Both sequences use denominator = retained (2) * constant_length (10) = 20
    assert normed[0]["advantages"] == pytest.approx([0.0, 0.025, 0.025])
    assert normed[1]["advantages"] == pytest.approx(
        [0.0, -0.025, -0.025, -0.025, -0.025]
    )


def test_five_model_catalog_sweep_transfer_controls_and_appendix(
    tmp_path: Path,
) -> None:
    # 1. All 5 study models resolve in model_catalog with audited HF checkpoint IDs
    for name, expected_id, expected_provider in [
        ("Muse Spark Open", "meta-models/Muse-Spark-Open-816B-A42B", "runpod"),
        (
            "Nemotron 3.5 Super VL",
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            "runpod",
        ),
        ("Beam 1.0", "reflection/Beam-1.0-501B-A23B", "runpod"),
        ("GLM-5.3", "zai-org/GLM-5.3", "runpod"),
        ("Inkling 2 Small", "thinkingmachines/Inkling-2-Small", "tinker"),
    ]:
        entry = get_model_support(name)
        assert entry is not None, f"Missing model_catalog entry for {name}"
        assert entry.model == expected_id
        assert entry.recommended_provider == expected_provider

    # 2. Sweep exclusively on Nemotron 3.5 Super VL, then transfer to all 5 models
    cfg = ControlledStudyConfig()
    seen_models: set[str] = set()

    def _eval(spec, lr: float, group_size: int) -> SweepTrialResult:
        seen_models.add(spec.display_name)
        # Peak reward at lr=1e-4, group_size=8
        score = 0.88 if (lr == 1e-4 and group_size == 8) else 0.72
        return SweepTrialResult(
            anchor_model=spec.display_name,
            learning_rate=lr,
            rollout_group_size=group_size,
            validation_reward=score,
            criteria_pass_rate=score,
            issue_group_pass_rate=score - 0.05,
            all_pass_rate=score - 0.15,
        )

    selection = run_anchor_hyperparameter_sweep(cfg, _eval)
    assert seen_models == {"Nemotron 3.5 Super VL"}
    assert selection.selected_learning_rate == pytest.approx(1e-4)
    assert selection.selected_rollout_group_size == 8

    plans = build_controlled_run_plans(cfg, selection)
    assert len(plans) == 5
    controls = validate_study_controls(plans)
    assert controls["controls_verified"] is True
    assert controls["shared_lora_rank"] == 64
    assert controls["shared_objective"] == "dr_cispo"
    assert controls["length_penalty"] == 0.0
    assert {p.model.display_name: p.model.training_backend for p in plans} == {
        "Muse Spark Open": "distributed_fsdp_vllm",
        "Nemotron 3.5 Super VL": "distributed_fsdp_vllm",
        "Beam 1.0": "distributed_fsdp_vllm",
        "GLM-5.3": "distributed_fsdp_vllm",
        "Inkling 2 Small": "tinker",
    }

    # River max rank (32) must fail closed when combined with lora_rank=64
    river_plans = list(plans)
    river_plans[0] = replace(
        river_plans[0],
        model=replace(river_plans[0].model, training_backend="river"),
    )
    with pytest.raises(ValueError, match="MAX_LORA_RANK=32"):
        validate_study_controls(river_plans)

    # Control drift must fail closed
    drifted = list(plans)
    drifted[1] = replace(
        drifted[1], optimization=replace(drifted[1].optimization, learning_rate=3e-4)
    )
    with pytest.raises(ValueError, match="hyperparameter drift"):
        validate_study_controls(drifted)

    # Offline sandbox stack smoke proves ClientMatterSandbox + Dr. GRPO group_mean advantages
    smoke = asyncio.run(run_offline_sandbox_stack_smoke(cfg))
    assert smoke["strong_beats_partial"] is True
    assert smoke["group_advantages"][0] > 0.0
    assert smoke["group_advantages"][1] < 0.0

    # Export SHA-256 manifest + Appendix Markdown
    bundle = export_study_bundle(tmp_path, cfg, plans, selection=selection)
    assert len(bundle["manifest_sha256"]) == 64
    manifest = json.loads(Path(bundle["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["controls"]["controls_verified"] is True
    appendix = render_appendix_markdown(cfg, plans, selection=selection)
    for expected in (
        "Muse Spark Open",
        "Nemotron 3.5 Super VL",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "Beam 1.0",
        "reflection/Beam-1.0-501B-A23B",
        "GLM-5.3",
        "Inkling 2 Small",
        "StateSet Sandboxes",
        "dr_cispo",
        "rank-64 LoRA",
        "Appendix C",
    ):
        assert expected in appendix


def test_frontier_rl_registry_and_peft_attention_only_lora_for_all_five_models() -> (
    None
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")

    from stateset_agents.training.frontier_rl import (
        FRONTIER_RL_MODELS,
        FrontierRLConfig,
        apply_frontier_text_lora,
        describe_frontier_rl,
        resolve_frontier_rl_model,
    )

    assert set(FRONTIER_RL_MODELS.keys()) == {
        "muse-spark-open",
        "nemotron-3.5-super-vl",
        "beam-1.0",
        "glm5.3",
        "inkling-2-small",
        "ergo-bf16",
    }

    for key in FRONTIER_RL_MODELS:
        cfg = FrontierRLConfig(model=key, lora_rank=64, objective="dr_cispo")
        preview = describe_frontier_rl(cfg)
        assert preview["lora"]["rank"] == 64
        assert preview["advantage_normalization"] == "group_mean"
        assert preview["loss_normalization"] == "seq_sum_const"

    # River rank cap fails closed on FrontierRLConfig
    with pytest.raises(ValueError, match="River caps LoRA rank at 32"):
        FrontierRLConfig(model="beam-1.0", backend="river", lora_rank=64)

    # Inkling 2 Small blocks naive local HF NVFP4 training and requires Tinker
    with pytest.raises(ValueError, match="ModelOpt NVFP4"):
        FrontierRLConfig(model="inkling-2-small", backend="distributed_fsdp_vllm")

    # Build tiny PyTorch modules mirroring real Beam 1.0 & Nemotron 3.5 Super VL naming
    class _FakeBeamModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            layer0 = torch.nn.Module()
            layer0.self_attn = torch.nn.ModuleDict(
                {
                    "q_proj": torch.nn.Linear(8, 8, bias=False),
                    "k_proj": torch.nn.Linear(8, 8, bias=False),
                    "v_proj": torch.nn.Linear(8, 8, bias=False),
                    "o_proj": torch.nn.Linear(8, 8, bias=False),
                    "gate_proj": torch.nn.Linear(8, 8, bias=False),
                }
            )
            layer0.mlp = torch.nn.ModuleDict(
                {"gate_proj": torch.nn.Linear(8, 8, bias=False)}
            )
            self.model.layers = torch.nn.ModuleList([layer0])

    beam_spec = resolve_frontier_rl_model("Beam 1.0")
    beam_peft, beam_stats = apply_frontier_text_lora(
        _FakeBeamModel(), beam_spec, lora_rank=4, lora_alpha=8
    )
    assert beam_stats["matched_module_count"] == 5
    assert beam_stats["trainable_params"] > 0
    assert not any(
        "mlp.gate_proj" in n and p.requires_grad
        for n, p in beam_peft.named_parameters()
    )

    class _FakeNemotronVLModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = torch.nn.ModuleDict(
                {"q_proj": torch.nn.Linear(8, 8, bias=False)}
            )
            self.language_model = torch.nn.Module()
            self.language_model.backbone = torch.nn.Module()
            layer0 = torch.nn.Module()
            layer0.mixer = torch.nn.ModuleDict(
                {
                    "in_proj": torch.nn.Linear(8, 8, bias=False),
                    "q_proj": torch.nn.Linear(8, 8, bias=False),
                    "k_proj": torch.nn.Linear(8, 8, bias=False),
                    "v_proj": torch.nn.Linear(8, 8, bias=False),
                    "o_proj": torch.nn.Linear(8, 8, bias=False),
                }
            )
            self.language_model.backbone.layers = torch.nn.ModuleList([layer0])

    nemo_spec = resolve_frontier_rl_model("Nemotron 3.5 Super VL")
    nemo_peft, nemo_stats = apply_frontier_text_lora(
        _FakeNemotronVLModel(), nemo_spec, lora_rank=4, lora_alpha=8
    )
    assert nemo_stats["matched_module_count"] == 4
    assert not any(
        ("vision_tower" in n or "in_proj" in n) and p.requires_grad
        for n, p in nemo_peft.named_parameters()
    )

    # Amazon Ergo: "ergo" alias resolves to BF16 training checkpoint while MXFP4/MXFP8 fail closed
    assert resolve_frontier_rl_model("ergo").model_id == "Amazon-FMR/Ergo-bf16"
    assert resolve_frontier_rl_model("Amazon Ergo").key == "ergo-bf16"
    for blocked_ergo in ("Amazon-FMR/Ergo", "Amazon-FMR/Ergo-mxfp8", "ergo-mxfp8"):
        with pytest.raises(ValueError, match="ergo-bf16"):
            FrontierRLConfig(model=blocked_ergo)

    class _FakeErgoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer0 = torch.nn.Module()
            layer0.attention = torch.nn.ModuleDict(
                {
                    "wqkv": torch.nn.Linear(8, 24, bias=False),
                    "wo": torch.nn.Linear(8, 8, bias=False),
                }
            )
            layer0.feed_forward = torch.nn.ModuleDict(
                {
                    "up": torch.nn.Linear(8, 16, bias=False),
                    "down": torch.nn.Linear(16, 8, bias=False),
                }
            )
            self.layers = torch.nn.ModuleList([layer0])

    ergo_spec = resolve_frontier_rl_model("ergo-bf16")
    ergo_peft, ergo_stats = apply_frontier_text_lora(
        _FakeErgoModel(), ergo_spec, lora_rank=4, lora_alpha=8
    )
    assert ergo_stats["matched_module_count"] == 2
    assert ergo_stats["trainable_params"] > 0
    assert not any(
        "feed_forward" in n and p.requires_grad for n, p in ergo_peft.named_parameters()
    )


def test_tinker_online_rl_runner_and_executor_cispo_dr_grpo(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import time
    from types import SimpleNamespace

    from stateset_agents.remote.job import JobStatus, RemoteJobSpec
    from stateset_agents.remote.tinker import INKLING_2_SMALL, TinkerExecutor
    from stateset_agents.remote.tinker_rl import TinkerRLConfig, TinkerRLRunner

    calls: dict[str, list[object]] = {
        "create_lora": [],
        "forward_backward": [],
        "optim_step": [],
    }

    class _FakeTokenizer:
        def encode(self, text: str) -> list[int]:
            return [max(1, ord(c) % 250) for c in text[:24]] or [1, 2]

        def decode(self, tokens: list[int]) -> str:
            return "".join(chr(t) for t in tokens)

    class _FakeSampler:
        def __init__(self) -> None:
            self._call_count = 0
            self.model_path = "tinker://inkling2/sampler-r0"

        def sample(self, *, prompt, num_samples=1, sampling_params=None, **kwargs):
            del prompt, num_samples, sampling_params, kwargs
            idx = self._call_count
            self._call_count += 1
            if idx % 2 == 0:
                text = (
                    '<tool_call>{"name": "draft_work_product", "arguments": {'
                    '"title": "Acme Memo", "content": "Master Lease Section 12.2 deems a '
                    "merger an assignment requiring consent, but First Amendment Section 3 "
                    "creates a Permitted Transfer carve-out since Vertex has $62M net worth "
                    "(exceeding $50M). Acme must deliver 15 days prior to closing written "
                    "notice with certified financial statements and pay $1,500. Per Harborview "
                    'counsel October 2026 email, Section 18.1 gives 15 business days cure."}}'
                    '</tool_call><tool_call>{"name": "signal_complete", "arguments": {}}'
                    "</tool_call>"
                )
            else:
                text = (
                    '<tool_call>{"name": "draft_work_product", "arguments": {'
                    '"title": "Short", "content": "No consent needed."}}'
                    '</tool_call><tool_call>{"name": "signal_complete", "arguments": {}}'
                    "</tool_call>"
                )
            toks = [11, 12, 13, 14]
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=toks,
                        logprobs=[-0.4, -0.5, -0.3, -0.2],
                        text=text,
                    )
                ]
            )

    class _FakeTrainingClient:
        def get_tokenizer(self) -> _FakeTokenizer:
            return _FakeTokenizer()

        def save_weights_and_get_sampling_client(self, *, name: str):
            del name
            return _FakeSampler()

        def forward_backward(self, batch, *, loss_fn, loss_fn_config=None):
            calls["forward_backward"].append((len(batch), loss_fn, loss_fn_config))
            return SimpleNamespace(result=lambda: {"loss": 0.12})

        def optim_step(self, params):
            calls["optim_step"].append(params)
            return SimpleNamespace(result=lambda: {"ok": True})

        def save_weights_for_sampler(self, name: str):
            return SimpleNamespace(path=f"tinker://inkling2/{name}")

        def save_state(self, name: str):
            return SimpleNamespace(path=f"tinker://inkling2/{name}")

    class _FakeServiceClient:
        def create_lora_training_client(self, *, base_model: str, rank: int):
            calls["create_lora"].append((base_model, rank))
            return _FakeTrainingClient()

    fake_tinker = SimpleNamespace(
        ServiceClient=_FakeServiceClient,
        TensorData=SimpleNamespace(from_torch=lambda t: t),
        ModelInput=SimpleNamespace(from_ints=lambda ids: list(ids)),
        Datum=lambda *, model_input, loss_fn_inputs: {
            "model_input": model_input,
            "loss_fn_inputs": loss_fn_inputs,
        },
        AdamParams=lambda *, learning_rate: {"learning_rate": learning_rate},
        SamplingParams=lambda **kw: kw,
    )

    cfg = TinkerRLConfig(
        base_model=INKLING_2_SMALL,
        lora_rank=64,
        learning_rate=1e-4,
        rollout_group_size=2,
        rounds=2,
        loss_fn="cispo",
        advantage_normalization="dr_grpo",
        loss_normalization="dr_grpo",
        max_tokens=256,
        max_steps=4,
    )
    runner = TinkerRLRunner(
        cfg,
        service_client=_FakeServiceClient(),
        tinker_module=fake_tinker,
        tokenizer=_FakeTokenizer(),
    )
    res = runner.train_client_matters(
        output_dir=tmp_path / "tinker_rl_out",
        tasks=[default_client_matter_tasks()[0]],
    )
    assert res.base_model == INKLING_2_SMALL
    assert res.lora_rank == 64
    assert res.loss_fn == "cispo"
    assert calls["create_lora"] == [(INKLING_2_SMALL, 64)]
    assert len(calls["forward_backward"]) == 2
    assert all(fn == "cispo" for _, fn, _ in calls["forward_backward"])
    assert all(
        cfg_map is not None and cfg_map["eps_max"] == 6.0
        for _, _, cfg_map in calls["forward_backward"]
    )
    assert len(calls["optim_step"]) == 2
    assert calls["optim_step"][0] == {"learning_rate": 1e-4}
    assert Path(res.pointer_path).is_file()
    pointer = json.loads(Path(res.pointer_path).read_text(encoding="utf-8"))
    assert pointer["lora_rank"] == 64
    assert pointer["loss_fn"] == "cispo"

    # Also verify TinkerExecutor forwards options={"loss_fn": "cispo", "loss_fn_config": ...}
    rl_jsonl = tmp_path / "offline_rl.jsonl"
    rl_jsonl.write_text(
        json.dumps(
            {
                "input_ids": [1, 2, 3],
                "target_tokens": [2, 3, 4],
                "logprobs": [-0.5, -0.4, -0.3],
                "advantages": [0.0, 0.5, 0.5],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ex = TinkerExecutor(
        service_client=_FakeServiceClient(),
        tinker_module=fake_tinker,
        tokenizer=_FakeTokenizer(),
    )
    spec = RemoteJobSpec(
        dataset=rl_jsonl,
        base_model=INKLING_2_SMALL,
        output_dir=tmp_path / "tinker_exec_out",
        job_kind="rl",
        lora_r=64,
        num_epochs=1,
        harvest={"loss_fn": "cispo", "loss_fn_config": {"eps_max": 6.0}},
    )
    handle = ex.submit(spec)
    for _ in range(50):
        if ex.status(handle) in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
            break
        time.sleep(0.02)
    assert ex.status(handle) is JobStatus.SUCCEEDED
    assert calls["forward_backward"][-1][1] == "cispo"
    assert calls["forward_backward"][-1][2] == {"eps_max": 6.0}


def test_frontier_rl_controlled_study_and_tinker_rl_cli_commands(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from stateset_agents.cli import app

    runner = CliRunner()

    # 1. frontier-rl --list returns all 6 audited frontier RL models
    list_res = runner.invoke(app, ["frontier-rl", "--list"])
    assert list_res.exit_code == 0, list_res.output
    listed = json.loads(list_res.stdout)
    assert len(listed) == 6
    assert {row["key"] for row in listed} == {
        "muse-spark-open",
        "nemotron-3.5-super-vl",
        "beam-1.0",
        "glm5.3",
        "inkling-2-small",
        "ergo-bf16",
    }

    # 2. frontier-rl --model beam-1.0 --write-config writes rank-64 dr_cispo preview
    cfg_path = tmp_path / "beam_rl.json"
    beam_res = runner.invoke(
        app,
        [
            "frontier-rl",
            "--model",
            "beam-1.0",
            "--lora-rank",
            "64",
            "--objective",
            "dr_cispo",
            "--write-config",
            str(cfg_path),
        ],
    )
    assert beam_res.exit_code == 0, beam_res.output
    written = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written["model"]["model_id"] == "reflection/Beam-1.0-501B-A23B"
    assert written["lora"]["rank"] == 64

    # River rank-cap guard fails closed from CLI
    bad_river = runner.invoke(
        app,
        [
            "frontier-rl",
            "--model",
            "beam-1.0",
            "--backend",
            "river",
            "--lora-rank",
            "64",
        ],
    )
    assert bad_river.exit_code != 0
    assert "32" in bad_river.output

    # 3. controlled-study --smoke --output-dir exports SHA-256 manifest + Appendix
    study_dir = tmp_path / "study_out"
    study_res = runner.invoke(
        app,
        ["controlled-study", "--smoke", "--output-dir", str(study_dir)],
    )
    assert study_res.exit_code == 0, study_res.output
    study_payload = json.loads(study_res.stdout)
    assert study_payload["controls"]["controls_verified"] is True
    assert study_payload["sandbox_smoke"]["strong_beats_partial"] is True
    assert (study_dir / "study_manifest.json").is_file()
    assert (study_dir / "appendix_training_config.md").is_file()

    # 4. tinker-rl --dry-run previews Inkling 2 Small rank-64 CISPO + Dr. GRPO config
    tinker_res = runner.invoke(
        app,
        [
            "tinker-rl",
            "--base-model",
            "thinkingmachines/Inkling-2-Small",
            "--lora-rank",
            "64",
            "--loss-fn",
            "cispo",
            "--dry-run",
        ],
    )
    assert tinker_res.exit_code == 0, tinker_res.output
    tinker_payload = json.loads(tinker_res.stdout)
    assert tinker_payload["dry_run"] is True
    assert tinker_payload["config"]["lora_rank"] == 64
    assert tinker_payload["loss_fn_config"]["eps_max"] == 6.0

    # 5. CLI commands keep zero eager torch/transformers/peft imports
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from stateset_agents.cli import app; from typer.testing import CliRunner; "
            "r=CliRunner().invoke(app,['frontier-rl','--list']); assert r.exit_code==0; "
            "assert not {'torch','transformers','peft','tinker'} & set(sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_client_matter_tasks_json_and_jsonl_roundtrip_and_fail_closed(
    tmp_path: Path,
) -> None:
    from stateset_agents.core.client_matter_sandbox import (
        default_client_matter_tasks,
        load_client_matter_tasks,
        save_client_matter_tasks,
    )

    tasks = default_client_matter_tasks()
    json_path = save_client_matter_tasks(tasks, tmp_path / "matters.json")
    jsonl_path = save_client_matter_tasks(tasks, tmp_path / "matters.jsonl")

    reloaded_json = load_client_matter_tasks(json_path)
    reloaded_jsonl = load_client_matter_tasks(jsonl_path)
    assert [t.matter_id for t in reloaded_json] == [t.matter_id for t in tasks]
    assert [t.matter_id for t in reloaded_jsonl] == [t.matter_id for t in tasks]
    assert reloaded_jsonl[0].to_dict() == tasks[0].to_dict()

    # Path-traversal filename fails closed during load
    bad_path = tmp_path / "bad.json"
    bad_payload = tasks[0].to_dict()
    bad_payload["documents"][0]["filename"] = "../etc/passwd"
    bad_path.write_text(json.dumps([bad_payload]), encoding="utf-8")
    with pytest.raises(ValueError, match="flat basename"):
        load_client_matter_tasks(bad_path)


def test_frontier_rl_runner_real_lora_dr_cispo_training_beam_and_nemotron_vl(
    tmp_path: Path,
) -> None:
    import torch
    import torch.nn as nn

    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
    )

    torch.manual_seed(7)
    vocab = 32
    dim = 16

    class _BeamBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            layer = nn.Module()
            self_attn = nn.Module()
            self_attn.q_proj = nn.Linear(dim, dim, bias=False)
            self_attn.k_proj = nn.Linear(dim, dim, bias=False)
            self_attn.v_proj = nn.Linear(dim, dim, bias=False)
            self_attn.o_proj = nn.Linear(dim, dim, bias=False)
            self_attn.gate_proj = nn.Linear(dim, dim, bias=False)
            mlp = nn.Module()
            mlp.gate_proj = nn.Linear(dim, dim, bias=False)
            mlp.experts = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
            layer.self_attn = self_attn
            layer.mlp = mlp
            self.layers = nn.ModuleList([layer])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            attn = self.layers[0].self_attn
            q = attn.q_proj(h) + attn.k_proj(h) + attn.v_proj(h)
            gated = attn.o_proj(q * torch.sigmoid(attn.gate_proj(h)))
            mlp_out = self.layers[0].mlp.experts[0](self.layers[0].mlp.gate_proj(h))
            return h + gated + 0.1 * mlp_out

    class _FakeBeamLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _BeamBackbone()
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model(input_ids))

    class _NemotronLangBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            layer = nn.Module()
            self_attn = nn.Module()
            self_attn.q_proj = nn.Linear(dim, dim, bias=False)
            self_attn.k_proj = nn.Linear(dim, dim, bias=False)
            self_attn.v_proj = nn.Linear(dim, dim, bias=False)
            self_attn.o_proj = nn.Linear(dim, dim, bias=False)
            mixer = nn.Module()
            mixer.in_proj = nn.Linear(dim, dim, bias=False)
            layer.self_attn = self_attn
            layer.mixer = mixer
            self.layers = nn.ModuleList([layer])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            attn = self.layers[0].self_attn
            a = attn.o_proj(attn.q_proj(h) + attn.k_proj(h) + attn.v_proj(h))
            m = self.layers[0].mixer.in_proj(h)
            return h + a + 0.1 * m

    class _FakeNemotronVL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = _NemotronLangBackbone()
            self.language_model.lm_head = nn.Linear(dim, vocab, bias=False)
            self.vision_model = nn.Module()
            self.vision_model.q_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.language_model.model(input_ids)
            return self.language_model.lm_head(h)

    def _rollout_hook(
        model: Any,
        tokenizer: Any,
        sandbox: ClientMatterSandbox,
        round_idx: int,
        rollout_idx: int,
    ) -> FrontierRolloutSample:
        del tokenizer, round_idx
        sandbox.call_tool("list_matter_files", {})
        if rollout_idx % 2 == 0:
            draft = (
                "Under the First Amendment (2024) Permitted Transfer carve-out, "
                "landlord consent is not required for the Vertex merger because $62M "
                "exceeds the $50M tangible net worth threshold. Acme must give 10 "
                "business days advance written notice and the $5,000 fee is waived. "
                "Unauthorized assignment has a 15 business days written cure period "
                "under Section 18.1."
            )
            seq = [1, 2, 3, 4, 5, 6, 7, 8]
        else:
            draft = "Landlord consent is required under Section 12.2."
            seq = [1, 2, 3, 9, 10, 11, 12, 13]
        sandbox.call_tool("draft_work_product", {"content": draft})
        sandbox.call_tool("signal_complete", {})
        with torch.no_grad():
            t = torch.tensor([seq], dtype=torch.long)
            logits = model(t)
            lp = (
                torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
                .gather(-1, t[:, 1:].unsqueeze(-1))
                .squeeze(-1)[0]
            )
            old_lp = [float(x) for x in lp.tolist()]
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 0, 1, 1, 1, 1, 1],
            old_logprobs=old_lp,
            deliverable_text=draft,
            steps_taken=sandbox.steps_taken,
        )

    task = default_client_matter_tasks()[0]

    # 1. Beam 1.0 real rank-64 attention LoRA + dr_cispo chunked gradient step
    beam_model = _FakeBeamLM()
    mlp_before = beam_model.model.layers[0].mlp.gate_proj.weight.detach().clone()
    expert_before = beam_model.model.layers[0].mlp.experts[0].weight.detach().clone()
    beam_runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=64,
            lora_alpha=128,
            learning_rate=1e-2,
            rollout_group_size=4,
            max_completion_length=16,
        ),
        model=beam_model,
        rollout_fn=_rollout_hook,
    )
    beam_res = beam_runner.train_client_matters(
        [task], rounds=2, output_dir=tmp_path / "beam_run"
    )
    assert beam_res.matched_module_count == 5
    assert beam_res.trainable_params > 0
    assert len(beam_res.rounds) == 2
    assert all(r.optimizer_steps == 1 for r in beam_res.rounds)
    assert all(
        r.kernel_backend in {"torch_chunked", "triton_cuda"} for r in beam_res.rounds
    )
    assert all(math.isfinite(r.loss) for r in beam_res.rounds)
    assert (Path(beam_res.checkpoint_dir) / "adapter_model.safetensors").is_file() or (
        Path(beam_res.checkpoint_dir) / "adapter_manifest.json"
    ).is_file()
    assert Path(beam_res.metrics_path).is_file()
    assert (tmp_path / "beam_run" / "frontier_rl_summary.json").is_file()
    # Non-attention MLP & MoE expert weights stayed 100% frozen
    assert torch.equal(
        beam_model.model.layers[0].mlp.gate_proj.weight.detach(), mlp_before
    )
    assert torch.equal(
        beam_model.model.layers[0].mlp.experts[0].weight.detach(), expert_before
    )

    # 2. Nemotron 3.5 Super VL real rank-64 LoRA: attention updates, vision & Mamba frozen
    nemo_model = _FakeNemotronVL()
    vision_before = nemo_model.vision_model.q_proj.weight.detach().clone()
    mamba_before = (
        nemo_model.language_model.model.layers[0].mixer.in_proj.weight.detach().clone()
    )
    nemo_runner = FrontierRLRunner(
        FrontierRLConfig(
            model="nemotron-3.5-super-vl",
            objective="dr_cispo",
            lora_rank=64,
            lora_alpha=128,
            learning_rate=1e-2,
            rollout_group_size=4,
            max_completion_length=16,
        ),
        model=nemo_model,
        rollout_fn=_rollout_hook,
    )
    nemo_res = nemo_runner.train_client_matters(
        [task], rounds=1, output_dir=tmp_path / "nemo_run"
    )
    assert nemo_res.matched_module_count == 4
    assert nemo_res.rounds[0].optimizer_steps == 1
    assert nemo_res.rounds[0].kernel_backend in {"torch_chunked", "triton_cuda"}
    assert torch.equal(nemo_model.vision_model.q_proj.weight.detach(), vision_before)
    assert torch.equal(
        nemo_model.language_model.model.layers[0].mixer.in_proj.weight.detach(),
        mamba_before,
    )


def test_frontier_rl_runner_dispatches_inkling_2_small_to_tinker_rl(
    tmp_path: Path,
) -> None:
    from stateset_agents.core.client_matter_sandbox import default_client_matter_tasks
    from stateset_agents.training.frontier_rl import FrontierRLConfig, FrontierRLRunner

    class _Done:
        def __init__(self, value: Any) -> None:
            self._v = value

        def result(self) -> Any:
            return self._v

    class _FakeTokenizer:
        def encode(self, text: str) -> list[int]:
            return [10 + (ord(ch) % 20) for ch in text[:12]] or [1, 2]

        def decode(self, tokens: list[int]) -> str:
            return f"tok:{len(tokens)}"

    class _FakeSampler:
        def __init__(self) -> None:
            self.n = 0

        def sample(
            self, prompt: Any, num_samples: int = 1, sampling_params: Any = None
        ) -> Any:
            del prompt, num_samples, sampling_params
            self.n += 1
            if self.n % 2 == 1:
                text = (
                    '<tool_call>{"name": "draft_work_product", "arguments": {"content": '
                    '"First Amendment (2024) Permitted Transfer $62M exceeds $50M, '
                    "no landlord consent required, 10 business days notice, $5,000 fee waived, "
                    '15 business days cure under Section 18.1."}}</tool_call>'
                    '<tool_call>{"name": "signal_complete", "arguments": {}}</tool_call>'
                )
            else:
                text = (
                    '<tool_call>{"name": "draft_work_product", "arguments": {"content": '
                    '"Consent required."}}</tool_call>'
                    '<tool_call>{"name": "signal_complete", "arguments": {}}</tool_call>'
                )
            return _Done(
                {
                    "sequences": [
                        {
                            "tokens": [2, 3, 4],
                            "logprobs": [-0.3, -0.4, -0.5],
                            "text": text,
                        }
                    ]
                }
            )

    seen_calls: list[dict[str, Any]] = []

    class _FakeTrainingClient:
        def get_tokenizer(self) -> Any:
            return _FakeTokenizer()

        def save_weights_and_get_sampling_client(self, name: str = "") -> Any:
            del name
            return _FakeSampler()

        def forward_backward(
            self,
            batch: list[Any],
            *,
            loss_fn: str,
            loss_fn_config: dict[str, Any] | None = None,
        ) -> Any:
            seen_calls.append(
                {"batch": len(batch), "loss_fn": loss_fn, "cfg": loss_fn_config}
            )
            return _Done({"loss": 0.1})

        def optim_step(self, params: Any) -> Any:
            del params
            return _Done({"ok": True})

        def save_weights_for_sampler(self, name: str = "") -> Any:
            return _Done({"path": f"tinker://inkling-sampler/{name}"})

        def save_state(self, name: str = "") -> Any:
            return _Done({"path": f"tinker://inkling-state/{name}"})

    class _FakeServiceClient:
        def create_lora_training_client(self, *, base_model: str, rank: int) -> Any:
            assert base_model == "thinkingmachines/Inkling-2-Small"
            assert rank == 64
            return _FakeTrainingClient()

    class _FakeTinkerMod:
        class ModelInput:
            @staticmethod
            def from_ints(tokens: list[int]) -> dict[str, Any]:
                return {"tokens": list(tokens)}

        class SamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class AdamParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class Datum:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class TensorData:
            @staticmethod
            def from_torch(tensor: Any) -> Any:
                return tensor

        types = type(
            "types",
            (),
            {
                "ModelInput": ModelInput,
                "SamplingParams": SamplingParams,
                "AdamParams": AdamParams,
                "Datum": Datum,
                "TensorData": TensorData,
            },
        )

    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="inkling-2-small",
            backend="tinker",
            objective="dr_cispo",
            lora_rank=64,
            rollout_group_size=2,
            max_steps=3,
        ),
        tinker_service_client=_FakeServiceClient(),
        tinker_module=_FakeTinkerMod(),
    )
    res = runner.train_client_matters(
        [default_client_matter_tasks()[0]], rounds=1, output_dir=tmp_path / "tinker_out"
    )
    assert res.backend == "tinker"
    assert res.model_key == "inkling-2-small"
    assert res.tinker_result is not None
    assert seen_calls and seen_calls[0]["loss_fn"] == "cispo"
    assert seen_calls[0]["cfg"]["eps_max"] == 6.0
    assert (tmp_path / "tinker_out" / "tinker_checkpoint.json").is_file()
    assert (tmp_path / "tinker_out" / "frontier_rl_summary.json").is_file()


def test_controlled_frontier_rl_colab_notebook_cells_execute_cleanly(
    tmp_path: Path,
) -> None:
    nb_path = (
        Path(__file__).resolve().parents[2]
        / "notebooks"
        / "controlled_frontier_rl_colab.ipynb"
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7

    ns: dict[str, Any] = {"__name__": "__main__"}
    # Execute Cell 1 (imports + detect_colab_runtime), Cell 2 (5-model roster),
    # Cell 3 (ClientMatterSandbox + JSONL loader), Cell 5 (sweep + Appendix),
    # Cell 6 (Tinker preview), Cell 7 (Trace-to-Sandbox Compiler & Rust parity).
    # Skip Cell 4 (live HF Qwen download) to stay deterministic & offline in CI.
    for idx in (0, 1, 2, 4, 5, 6):
        src = code_cells[idx].replace(
            'Path("/content/controlled_rl_out") if Path("/content").exists() else Path("outputs/controlled_rl_colab")',
            f'Path({str(tmp_path / "nb_out")!r})',
        )
        exec(
            compile(src, f"controlled_frontier_rl_colab.ipynb#cell{idx+1}", "exec"), ns
        )

    assert ns["controls"]["controls_verified"] is True
    assert Path(ns["bundle"]["manifest_path"]).is_file()
    assert Path(ns["bundle"]["appendix_path"]).is_file()
    assert ns["tinker_cfg"].lora_rank == 64
    assert ns["tinker_cfg"].loss_fn == "cispo"
    assert ns["compiled_report"].all_canaries_passed is True
    assert ns["rubric_score"]["length_penalty"] == 0.0


def test_create_llm_rubric_judge_anthropic_openai_vllm_and_security_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stateset_agents.rewards.rubric_reward import (
        RubricCriterion,
        create_llm_rubric_judge,
    )

    criterion = RubricCriterion(
        criterion_id="c1",
        issue_group="consent",
        description="States landlord consent is not required under the 2024 amendment.",
    )

    # 1. Anthropic Messages API transport + T=0.0 + fail-closed JSON parse
    anthropic_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def _fake_anthropic(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del timeout
        anthropic_calls.append((url, headers, payload))
        return {
            "content": [
                {
                    "type": "text",
                    "text": '{"passed": true, "rationale": "Cites 2024 amendment."}',
                }
            ]
        }

    anth_judge = create_llm_rubric_judge(
        "claude-sonnet-4-6",
        api_key="test-anth-key",
        transport_fn=_fake_anthropic,
    )
    verdicts = asyncio.run(
        anth_judge.evaluate_criteria(
            [criterion], "No consent required per 2024 amendment."
        )
    )
    assert verdicts[0].passed is True
    assert anthropic_calls[0][0] == "https://api.anthropic.com/v1/messages"
    assert anthropic_calls[0][1]["x-api-key"] == "test-anth-key"
    assert anthropic_calls[0][2]["temperature"] == 0.0

    # 2. OpenAI Chat Completions API transport
    openai_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _fake_openai(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del timeout
        openai_calls.append((url, headers, payload))
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"passed": false, "rationale": "Missing amendment."}'
                    }
                }
            ]
        }

    oa_judge = create_llm_rubric_judge(
        "gpt-4.1",
        api_key="test-oa-key",
        transport_fn=_fake_openai,
    )
    oa_verdicts = asyncio.run(
        oa_judge.evaluate_criteria([criterion], "Consent needed.")
    )
    assert oa_verdicts[0].passed is False
    assert openai_calls[0][0] == "https://api.openai.com/v1/chat/completions"
    assert openai_calls[0][1]["authorization"] == "Bearer test-oa-key"
    assert openai_calls[0][2]["response_format"] == {"type": "json_object"}

    # 3. Localhost vLLM OpenAI-compatible endpoint works without API key
    vllm_judge = create_llm_rubric_judge(
        "Qwen/Qwen3-32B",
        base_url="http://127.0.0.1:8000/v1",
        transport_fn=_fake_openai,
    )
    assert vllm_judge.judge_model == "Qwen/Qwen3-32B"

    # 4. Security guards: reject remote plaintext HTTP and missing remote API key
    with pytest.raises(ValueError, match="Plaintext http://"):
        create_llm_rubric_judge(
            "Qwen/Qwen3-32B", base_url="http://remote.example.com/v1"
        )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_llm_rubric_judge("claude-sonnet-4-6")


def test_frontier_rl_runner_multi_epoch_async_cispo_and_launch_bundle_export(
    tmp_path: Path,
) -> None:
    import torch
    import torch.nn as nn
    from typer.testing import CliRunner

    from stateset_agents.cli import app
    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
        export_frontier_rl_launch_bundle,
    )

    torch.manual_seed(11)
    vocab, dim = 24, 16

    class _TinyBeamBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            layer = nn.Module()
            attn = nn.Module()
            attn.q_proj = nn.Linear(dim, dim, bias=False)
            attn.k_proj = nn.Linear(dim, dim, bias=False)
            attn.v_proj = nn.Linear(dim, dim, bias=False)
            attn.o_proj = nn.Linear(dim, dim, bias=False)
            attn.gate_proj = nn.Linear(dim, dim, bias=False)
            layer.self_attn = attn
            self.layers = nn.ModuleList([layer])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            a = self.layers[0].self_attn
            return h + a.o_proj(
                (a.q_proj(h) + a.k_proj(h) + a.v_proj(h))
                * torch.sigmoid(a.gate_proj(h))
            )

    class _TinyBeam(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _TinyBeamBackbone()
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model(input_ids))

    model = _TinyBeam()

    def _hook(
        m: Any, tok: Any, sb: ClientMatterSandbox, r_idx: int, g_idx: int
    ) -> FrontierRolloutSample:
        del tok, r_idx
        seq = [1, 2, 3, 4, 5, 6] if g_idx % 2 == 0 else [1, 2, 7, 8, 9, 10]
        draft = (
            "First Amendment (2024) Permitted Transfer $62M exceeds $50M, no landlord consent, "
            "10 business days notice, $5,000 fee waived, 15 business days cure Section 18.1."
            if g_idx % 2 == 0
            else "Consent required."
        )
        sb.call_tool("draft_work_product", {"content": draft})
        sb.call_tool("signal_complete", {})
        with torch.no_grad():
            t = torch.tensor([seq], dtype=torch.long)
            lp = (
                torch.log_softmax(m(t)[:, :-1, :].float(), dim=-1)
                .gather(-1, t[:, 1:].unsqueeze(-1))
                .squeeze(-1)[0]
                .tolist()
            )
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[float(x) for x in lp],
            deliverable_text=draft,
        )

    runner = FrontierRLRunner(
        FrontierRLConfig(
            model="beam-1.0",
            objective="dr_cispo",
            lora_rank=64,
            learning_rate=5e-2,
            rollout_group_size=4,
            max_completion_length=16,
        ),
        model=model,
        rollout_fn=_hook,
        update_epochs=3,
    )
    res = runner.train_client_matters(
        [default_client_matter_tasks()[0]], rounds=1, output_dir=tmp_path / "async_rl"
    )
    assert res.rounds[0].optimizer_steps == 3
    assert math.isfinite(res.rounds[0].max_ratio)
    assert math.isfinite(res.rounds[0].approx_kl)
    # Multi-epoch updates shift policy away from frozen behavior logprobs
    assert abs(res.rounds[0].max_ratio - 1.0) > 1e-4

    # Cluster launch bundles: Beam 1.0 FSDP2+vLLM via CLI & Inkling 2 Small Tinker
    cli_runner = CliRunner()
    beam_bundle_dir = tmp_path / "beam_bundle"
    cli_out = cli_runner.invoke(
        app,
        [
            "frontier-rl",
            "--model",
            "beam-1.0",
            "--lora-rank",
            "64",
            "--update-epochs",
            "2",
            "--judge-model",
            "claude-sonnet-4-6",
            "--export-bundle",
            str(beam_bundle_dir),
        ],
    )
    assert cli_out.exit_code == 0, cli_out.output
    beam_bundle = json.loads(cli_out.stdout)
    assert Path(beam_bundle["config_path"]).is_file()
    assert Path(beam_bundle["fsdp_config_path"]).is_file()
    assert Path(beam_bundle["launch_script_path"]).is_file()
    assert "torchrun" in Path(beam_bundle["launch_script_path"]).read_text(
        encoding="utf-8"
    )
    assert "claude-sonnet-4-6" in Path(beam_bundle["launch_script_path"]).read_text(
        encoding="utf-8"
    )

    tinker_bundle = export_frontier_rl_launch_bundle(
        FrontierRLConfig(model="inkling-2-small", backend="tinker", lora_rank=64),
        tmp_path / "inkling_bundle",
        judge_model="claude-sonnet-4-6",
    )
    assert tinker_bundle["fsdp_config_path"] is None
    tinker_sh = Path(tinker_bundle["launch_script_path"]).read_text(encoding="utf-8")
    assert "tinker-rl" in tinker_sh and "TINKER_API_KEY" in tinker_sh


def test_controlled_study_runner_end_to_end_leaderboard_and_appendix_d(
    tmp_path: Path,
) -> None:
    from stateset_agents.training.controlled_study import (
        ControlledStudyConfig,
        ControlledStudyRunner,
        ModelStudyOutcome,
        SweepTrialResult,
    )

    cfg = ControlledStudyConfig()
    scores_by_model = {
        "Muse Spark Open": 0.89,
        "Nemotron 3.5 Super VL": 0.84,
        "Beam 1.0": 0.91,
        "GLM-5.3": 0.86,
        "Inkling 2 Small": 0.88,
    }

    def _sweep_eval(model_spec: Any, lr: float, gs: int) -> SweepTrialResult:
        val = 0.85 - abs(lr - 1e-4) * 200.0 - abs(gs - 8) * 0.005
        return SweepTrialResult(
            anchor_model=model_spec.display_name,
            learning_rate=lr,
            rollout_group_size=gs,
            validation_reward=val,
            criteria_pass_rate=val,
            issue_group_pass_rate=val * 0.95,
            all_pass_rate=val * 0.8,
        )

    def _run_model(plan: Any) -> ModelStudyOutcome:
        score = scores_by_model[plan.model.display_name]
        return ModelStudyOutcome(
            display_name=plan.model.display_name,
            model_id=plan.model.model_id,
            training_backend=plan.model.training_backend,
            learning_rate=plan.optimization.learning_rate,
            rollout_group_size=plan.optimization.rollout_group_size,
            mean_reward=score,
            criteria_pass_rate=score,
            issue_group_pass_rate=score - 0.03,
            all_pass_rate=score - 0.10,
            mean_completion_tokens=420.0,
            episodes_evaluated=24,
        )

    out_dir = tmp_path / "full_study"
    result = ControlledStudyRunner(cfg).run(
        sweep_evaluator=_sweep_eval,
        model_runner=_run_model,
        output_dir=out_dir,
    )
    assert result["controls"]["controls_verified"] is True
    assert len(result["leaderboard"]) == 5
    assert result["leaderboard"][0]["display_name"] == "Beam 1.0"
    assert (out_dir / "study_results.json").is_file()
    appendix_md = (out_dir / "appendix_training_config.md").read_text(encoding="utf-8")
    assert (
        "## Appendix D — Controlled Multi-Model Results (Zero Length Penalty)"
        in appendix_md
    )
    assert "Beam 1.0" in appendix_md and "Inkling 2 Small" in appendix_md


def test_client_matter_7th_domain_in_stdio_mcp_and_weight_studio_mcp() -> None:
    from stateset_agents.mcp_server import (
        _get_mcp_studio_runtime,
        studio_run_sandbox_pool,
    )
    from stateset_agents.weight_studio.mcp_bridge import handle_mcp_jsonrpc

    stdio_res = studio_run_sandbox_pool(
        domains=["client_matter"], include_failure_pairs=True
    )
    episodes = stdio_res.get("episodes") or []
    assert len(episodes) == 2
    by_id = {ep["episode_id"]: ep for ep in episodes}
    assert by_id["client_matter-ok"]["reward"] == pytest.approx(1.0)
    assert by_id["client_matter-fail"]["reward"] == pytest.approx(0.0)

    # Streamable HTTP MCP JSON-RPC bridge parity
    rt = _get_mcp_studio_runtime("")
    rpc = handle_mcp_jsonrpc(
        rt,
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "studio_run_sandbox_pool",
                "arguments": {
                    "domains": ["client_matter"],
                    "include_failure_pairs": True,
                },
            },
        },
    )
    assert rpc is not None and "result" in rpc
    structured = rpc["result"].get("structuredContent") or json.loads(
        rpc["result"]["content"][0]["text"]
    )
    http_eps = {ep["episode_id"]: ep for ep in (structured.get("episodes") or [])}
    assert http_eps["client_matter-ok"]["reward"] == pytest.approx(1.0)
    assert http_eps["client_matter-fail"]["reward"] == pytest.approx(0.0)


def test_create_vllm_rollout_fn_multi_turn_client_matter_and_security() -> None:
    from stateset_agents.training.frontier_rl import create_vllm_rollout_fn

    turns = [
        '<tool_call>{"name": "list_matter_files", "arguments": {}}</tool_call>',
        (
            '<tool_call>{"name": "draft_work_product", "arguments": {"content": '
            '"Master Lease Section 12.2 deems a merger an assignment requiring consent, '
            "but First Amendment Section 3 creates a Permitted Transfer carve-out because "
            "Vertex ($62M) exceeds the $50M tangible net worth threshold. Deliver written "
            "notice and certified financial statements at least 15 days prior to closing "
            "with the reduced $1,500 fee (Section 4). Section 18.1 provides a 15 business "
            'days cure period; per Harborview counsel October 2026 email, send immediately."}}'
            '</tool_call><tool_call>{"name": "signal_complete", "arguments": {}}</tool_call>'
        ),
    ]
    seen_reqs: list[dict[str, Any]] = []

    def _fake_vllm(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del headers, timeout
        assert url == "http://127.0.0.1:8000/v1/chat/completions"
        assert payload["logprobs"] is True
        idx = min(len(seen_reqs), len(turns) - 1)
        seen_reqs.append(payload)
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": turns[idx]},
                    "logprobs": {
                        "content": [
                            {"token": "a", "token_id": 11, "logprob": -0.25},
                            {"token": "b", "token_id": 12, "logprob": -0.35},
                            {"token": "c", "token_id": 13, "logprob": -0.45},
                        ]
                    },
                }
            ]
        }

    rollout_fn = create_vllm_rollout_fn(
        base_url="http://127.0.0.1:8000/v1",
        model="reflection/Beam-1.0-501B-A23B",
        transport_fn=_fake_vllm,
    )
    sb = ClientMatterSandbox(default_client_matter_tasks()[0])
    sample = rollout_fn(None, None, sb, 0, 0)
    assert len(seen_reqs) == 2
    assert sb.completed is True
    assert len(sample.old_logprobs) == len(sample.input_ids) - 1
    assert sum(sample.response_mask) == 3
    reward, details = sb.verify(None)
    assert reward == pytest.approx(1.0)
    assert details["all_criteria_passed"] is True

    # Remote plaintext HTTP fails closed
    with pytest.raises(ValueError, match="Plaintext http://"):
        create_vllm_rollout_fn(
            base_url="http://vllm.example.com/v1",
            model="reflection/Beam-1.0-501B-A23B",
        )


def test_controlled_study_export_all_5_model_launch_bundles_cli(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from stateset_agents.cli import app

    out_dir = tmp_path / "study_kit"
    res = CliRunner().invoke(
        app,
        [
            "controlled-study",
            "--output-dir",
            str(out_dir),
            "--export-bundles",
            "--lora-rank",
            "64",
            "--learning-rate",
            "1e-4",
            "--group-size",
            "8",
            "--judge-model",
            "claude-sonnet-4-6",
            "--vllm-rollout-url",
            "http://127.0.0.1:8000/v1",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["controls"]["controls_verified"] is True
    bundles = data["bundle"]["bundles"]
    assert set(bundles.keys()) == {
        "muse-spark-open",
        "nemotron-3.5-super-vl",
        "beam-1.0",
        "glm5.3",
        "inkling-2-small",
    }
    for key in ("muse-spark-open", "nemotron-3.5-super-vl", "beam-1.0", "glm5.3"):
        assert Path(bundles[key]["fsdp_config_path"]).is_file()
        sh_txt = Path(bundles[key]["launch_script_path"]).read_text(encoding="utf-8")
        assert "--vllm-rollout-url http://127.0.0.1:8000/v1" in sh_txt
        assert "claude-sonnet-4-6" in sh_txt
    assert bundles["inkling-2-small"]["fsdp_config_path"] is None
    master_sh = Path(data["bundle"]["master_launch_script"]).read_text(encoding="utf-8")
    # Nemotron 3.5 Super VL sweep anchor is ordered first
    assert master_sh.index("nemotron-3.5-super-vl") < master_sh.index("beam-1.0")
    assert "inkling-2-small" in master_sh


def test_frontier_rl_runner_real_lora_dr_cispo_training_muse_spark_and_glm53(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    import torch.nn as nn
    import transformers

    from stateset_agents.training.frontier_rl import (
        FrontierRLConfig,
        FrontierRLRunner,
        FrontierRolloutSample,
    )

    torch.manual_seed(19)
    vocab, dim = 24, 16

    class _MuseLangBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            layer = nn.Module()
            attn = nn.Module()
            attn.q_proj = nn.Linear(dim, dim, bias=False)
            attn.k_proj = nn.Linear(dim, dim, bias=False)
            attn.v_proj = nn.Linear(dim, dim, bias=False)
            attn.o_proj = nn.Linear(dim, dim, bias=False)
            experts = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
            layer.self_attn = attn
            layer.experts = experts
            self.layers = nn.ModuleList([layer])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            a = self.layers[0].self_attn
            e = self.layers[0].experts[0](h)
            return h + a.o_proj(a.q_proj(h) + a.k_proj(h) + a.v_proj(h)) + 0.1 * e

    class _FakeMuseSpark(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = _MuseLangBackbone()
            self.model.vision_encoder = nn.Module()
            self.model.vision_encoder.q_proj = nn.Linear(dim, dim, bias=False)
            self.model.audio_encoder = nn.Module()
            self.model.audio_encoder.q_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model.language_model(input_ids))

    class _GlmBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            layer = nn.Module()
            attn = nn.Module()
            attn.q_a_proj = nn.Linear(dim, dim, bias=False)
            attn.q_b_proj = nn.Linear(dim, dim, bias=False)
            attn.kv_a_proj_with_mqa = nn.Linear(dim, dim, bias=False)
            attn.kv_b_proj = nn.Linear(dim, dim, bias=False)
            attn.o_proj = nn.Linear(dim, dim, bias=False)
            mlp = nn.Module()
            mlp.experts = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
            layer.self_attn = attn
            layer.mlp = mlp
            self.layers = nn.ModuleList([layer])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            a = self.layers[0].self_attn
            q = a.q_b_proj(a.q_a_proj(h))
            kv = a.kv_b_proj(a.kv_a_proj_with_mqa(h))
            e = self.layers[0].mlp.experts[0](h)
            return h + a.o_proj(q + kv) + 0.1 * e

    class _FakeGlm53(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _GlmBackbone()
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model(input_ids))

    def _rollout(
        m: Any, tok: Any, sb: ClientMatterSandbox, r_idx: int, g_idx: int
    ) -> FrontierRolloutSample:
        del tok, r_idx
        seq = [1, 2, 3, 4, 5, 6] if g_idx % 2 == 0 else [1, 2, 7, 8, 9, 10]
        draft = (
            "Master Lease Section 12.2 deems a merger an assignment requiring consent, "
            "but First Amendment Section 3 creates a Permitted Transfer carve-out because "
            "Vertex ($62M) exceeds $50M net worth. Deliver written notice and certified "
            "financial statements 15 days prior to closing with the $1,500 fee (Section 4). "
            "Section 18.1 grants a 15 business days cure period; per Harborview counsel "
            "October 2026 email, send notice immediately."
            if g_idx % 2 == 0
            else "Consent required."
        )
        sb.call_tool("draft_work_product", {"content": draft})
        sb.call_tool("signal_complete", {})
        with torch.no_grad():
            t = torch.tensor([seq], dtype=torch.long)
            lp = (
                torch.log_softmax(m(t)[:, :-1, :].float(), dim=-1)
                .gather(-1, t[:, 1:].unsqueeze(-1))
                .squeeze(-1)[0]
                .tolist()
            )
        return FrontierRolloutSample(
            input_ids=seq,
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[float(x) for x in lp],
            deliverable_text=draft,
        )

    task = default_client_matter_tasks()[0]

    # 1. Muse Spark Open: language attention LoRA trains; vision, audio & MoE experts frozen
    muse_model = _FakeMuseSpark()
    vis_before = muse_model.model.vision_encoder.q_proj.weight.detach().clone()
    aud_before = muse_model.model.audio_encoder.q_proj.weight.detach().clone()
    exp_before = (
        muse_model.model.language_model.layers[0].experts[0].weight.detach().clone()
    )
    muse_res = FrontierRLRunner(
        FrontierRLConfig(
            model="muse-spark-open",
            objective="dr_cispo",
            lora_rank=64,
            learning_rate=2e-2,
            rollout_group_size=4,
            max_completion_length=16,
        ),
        model=muse_model,
        rollout_fn=_rollout,
    ).train_client_matters([task], rounds=1, output_dir=tmp_path / "muse_rl")
    assert muse_res.matched_module_count == 4
    assert muse_res.rounds[0].optimizer_steps == 1
    assert muse_res.rounds[0].kernel_backend in {"torch_chunked", "triton_cuda"}
    assert torch.equal(
        muse_model.model.vision_encoder.q_proj.weight.detach(), vis_before
    )
    assert torch.equal(
        muse_model.model.audio_encoder.q_proj.weight.detach(), aud_before
    )
    assert torch.equal(
        muse_model.model.language_model.layers[0].experts[0].weight.detach(), exp_before
    )

    # 2. GLM-5.3: sparse attention LoRA trains; MoE experts frozen
    glm_model = _FakeGlm53()
    glm_exp_before = glm_model.model.layers[0].mlp.experts[0].weight.detach().clone()
    glm_res = FrontierRLRunner(
        FrontierRLConfig(
            model="glm5.3",
            objective="dr_cispo",
            lora_rank=64,
            learning_rate=2e-2,
            rollout_group_size=4,
            max_completion_length=16,
        ),
        model=glm_model,
        rollout_fn=_rollout,
    ).train_client_matters([task], rounds=1, output_dir=tmp_path / "glm_rl")
    assert glm_res.matched_module_count == 5
    assert glm_res.rounds[0].optimizer_steps == 1
    assert glm_res.rounds[0].kernel_backend in {"torch_chunked", "triton_cuda"}
    assert torch.equal(
        glm_model.model.layers[0].mlp.experts[0].weight.detach(), glm_exp_before
    )

    # 3. GLM-5.3 HF loader enforces FineGrainedFP8Config(dequantize=True) fail-closed
    seen_load_kwargs: dict[str, Any] = {}

    class _FakeFP8Cfg:
        def __init__(self, *, dequantize: bool) -> None:
            self.dequantize = dequantize

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 0

    class _FakeGlmLoader:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            seen_load_kwargs["model_id"] = model_id
            seen_load_kwargs.update(kwargs)
            return _FakeGlm53()

    monkeypatch.setattr(
        transformers, "FineGrainedFP8Config", _FakeFP8Cfg, raising=False
    )
    monkeypatch.setattr(
        transformers, "GlmMoeDsaForCausalLM", _FakeGlmLoader, raising=False
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakeTok()),
    )
    glm_loader_runner = FrontierRLRunner(
        FrontierRLConfig(model="glm5.3", lora_rank=64, rollout_group_size=2),
        rollout_fn=_rollout,
    )
    _, _, info = glm_loader_runner._ensure_model_and_tokenizer()
    assert seen_load_kwargs["model_id"] == "zai-org/GLM-5.3"
    assert seen_load_kwargs["quantization_config"].dequantize is True
    assert info["matched_module_count"] == 5

    # Missing FineGrainedFP8Config fails closed instead of silently loading raw FP8
    monkeypatch.setattr(transformers, "FineGrainedFP8Config", None, raising=False)
    with pytest.raises(RuntimeError, match="FineGrainedFP8Config"):
        FrontierRLRunner(
            FrontierRLConfig(model="glm5.3", lora_rank=64, rollout_group_size=2)
        )._ensure_model_and_tokenizer()
