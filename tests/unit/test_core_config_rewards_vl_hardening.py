"""Deterministic hardening tests for config validation, structured output,
LLM-judge reward adapters, Kimi-K2.5 rewards, and Nemotron VL dataset/collator.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from stateset_agents.config.validation import (
    ConfigSchema,
    ConfigValidator,
    PreFlightChecker,
    ValidationError,
    ValidationResult,
)
from stateset_agents.core.reward_base import RewardFunction, RewardResult, RewardType
from stateset_agents.core.structured_output import (
    StructuredOutputConfig,
    StructuredOutputError,
    StructuredOutputMixin,
    create_structured_agent_class,
    extract_json_from_response,
    json_schema_from_type,
    repair_json_string,
)
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.data.nemotron_vl import NemotronVLCollator, NemotronVLDataset
from stateset_agents.rewards.kimi_k25_reward import (
    CodeExecutionReward,
    LongContextReward,
    MultimodalConsistencyReward,
    ThinkingModeReward,
    create_kimi_k25_conversational_reward,
    create_kimi_k25_customer_service_reward,
)
from stateset_agents.rewards.llm_judge_adapter import (
    LLMJudgeReward,
    LLMJudgeRewardComponent,
    LLMJudgeRewardWithFallback,
    _extract_query_and_response,
    create_rlaif_component,
    create_rlaif_reward,
)

# ---------------------------------------------------------------------------
# 1. stateset_agents.config.validation
# ---------------------------------------------------------------------------


def test_config_validator_training_agent_and_env(tmp_path: Path) -> None:
    assert "model_name" in ConfigSchema.TRAINING_CONFIG["required"]
    assert "model_name" in ConfigSchema.AGENT_CONFIG["required"]
    assert "scenarios" in ConfigSchema.ENVIRONMENT_CONFIG["required"]

    v = ConfigValidator()

    # Missing model_name fails
    bad = v.validate_training_config({})
    assert not bad
    assert not bad.has_warnings
    d = bad.to_dict()
    assert d["is_valid"] is False
    assert d["errors"][0]["field"] == "model_name"

    # Warnings across lr (high & low), batch_size, lora_r, effective_batch, num_generations
    warn_high = v.validate_training_config(
        {
            "model_name": "Qwen/Qwen3-8B",
            "learning_rate": 5e-3,
            "batch_size": 128,
            "use_lora": True,
            "lora_r": 512,
            "num_generations": 2,
        }
    )
    assert warn_high
    assert warn_high.has_warnings
    assert {w.field for w in warn_high.warnings} == {
        "learning_rate",
        "batch_size",
        "lora_r",
        "num_generations",
    }

    # Strict mode rejects warnings
    strict_res = v.validate_training_config(
        {
            "model_name": "Qwen/Qwen3-8B",
            "learning_rate": 1e-9,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
        },
        strict=True,
    )
    assert not strict_res
    assert {w.field for w in strict_res.warnings} == {
        "learning_rate",
        "effective_batch",
    }

    # Agent config validation
    assert not v.validate_agent_config({})
    ag_warn = v.validate_agent_config(
        {
            "model_name": "m",
            "temperature": 1.8,
            "top_p": 0.995,
            "max_new_tokens": 8192,
        }
    )
    assert ag_warn and ag_warn.has_warnings
    assert {w.field for w in ag_warn.warnings} == {
        "temperature",
        "top_p",
        "max_new_tokens",
    }

    # Environment config validation
    assert not v.validate_environment_config({"scenarios": []})
    env_warn = v.validate_environment_config(
        {"scenarios": [{"id": "s1"}], "max_turns": 100}
    )
    assert env_warn and env_warn.has_warnings
    assert env_warn.warnings[0].field == "max_turns"


def test_preflight_checker_system_and_training_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    # Regression: data_path check without output_dir must NOT raise UnboundLocalError for os
    missing_data = tmp_path / "does_not_exist.jsonl"
    res_missing = PreFlightChecker.check_training_readiness(
        {"model_name": "moellama-1t"}, data_path=str(missing_data)
    )
    assert not res_missing
    assert res_missing.errors[0].field == "data_path"
    assert any(w.field == "model_size" for w in res_missing.warnings)

    # Existing output_dir emits warning; fresh output_dir gets created
    existing_out = tmp_path / "existing"
    existing_out.mkdir()
    data_file = tmp_path / "train.jsonl"
    data_file.write_text("{}\n", encoding="utf-8")
    res_exist = PreFlightChecker.check_training_readiness(
        {"output_dir": str(existing_out), "use_lora": True}, data_path=str(data_file)
    )
    assert res_exist and res_exist.has_warnings

    new_out = tmp_path / "fresh_out"
    res_new = PreFlightChecker.check_training_readiness({"output_dir": str(new_out)})
    assert res_new and new_out.is_dir()

    # PermissionError on os.makedirs turns into ValidationError
    def _deny(*_a: Any, **_kw: Any) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(os, "makedirs", _deny)
    res_perm = PreFlightChecker.check_training_readiness(
        {"output_dir": str(tmp_path / "blocked")}
    )
    assert not res_perm
    assert res_perm.errors[0].field == "output_dir"

    # System requirements check works across CPU & mocked CUDA paths
    sys_res = PreFlightChecker.check_system_requirements()
    assert isinstance(sys_res, ValidationResult)
    assert isinstance(ValidationError("f", "m").severity, str)

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    res_zero_gpu = PreFlightChecker.check_system_requirements()
    assert res_zero_gpu and res_zero_gpu.warnings[0].field == "cuda"

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i: SimpleNamespace(total_memory=2e9),
    )
    res_small_gpu = PreFlightChecker.check_system_requirements()
    assert res_small_gpu and res_small_gpu.warnings[0].field == "gpu_memory"


# ---------------------------------------------------------------------------
# 2. stateset_agents.core.structured_output
# ---------------------------------------------------------------------------


class _OrderSummary(BaseModel):
    order_id: str
    refund_eligible: bool
    amount_cents: int


class _FakeStructuredAgent(StructuredOutputMixin):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    async def generate_response(
        self,
        messages: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> str:
        assert isinstance(messages, list)
        self.calls.append(list(messages))
        return self._responses.pop(0)


def test_structured_output_schema_repair_and_extraction() -> None:
    # PEP 604 `str | None` and `int | str` plus typing collections & Pydantic model
    assert json_schema_from_type(str | None) == {"type": "string", "nullable": True}
    assert json_schema_from_type(int | str) == {
        "anyOf": [{"type": "integer"}, {"type": "string"}]
    }
    assert json_schema_from_type(list[float]) == {
        "type": "array",
        "items": {"type": "number"},
    }
    assert json_schema_from_type(dict[str, bool]) == {
        "type": "object",
        "additionalProperties": {"type": "boolean"},
    }
    assert json_schema_from_type(type(None)) == {"type": "null"}
    assert json_schema_from_type(object) == {"type": "object"}
    assert "properties" in json_schema_from_type(_OrderSummary)

    # Nested LIFO repair (previously produced invalid `{"items": [1, 2}]`)
    repaired = repair_json_string("```json\n{'items': [1, 2,\n```")
    assert json.loads(repaired) == {"items": [1, 2]}
    assert json.loads(repair_json_string("prefix {'a': 1, }")) == {"a": 1}

    # Extraction across fenced block, raw object, raw array, plain text
    assert (
        extract_json_from_response('Note:\n```json\n{"ok": true}\n```')
        == '{"ok": true}'
    )
    assert extract_json_from_response('Answer: {"x": 1} done') == '{"x": 1}'
    assert extract_json_from_response("Items: [1, 2, 3] end") == "[1, 2, 3]"
    assert extract_json_from_response("no json here") == "no json here"

    agent_cls = create_structured_agent_class()
    assert issubclass(agent_cls, StructuredOutputMixin)


@pytest.mark.asyncio
async def test_structured_output_mixin_retries_and_pydantic_v2_schema_validation() -> (
    None
):
    # Missing both model and schema raises ValueError
    agent0 = _FakeStructuredAgent([])
    with pytest.raises(ValueError, match="Either response_model or json_schema"):
        await agent0.generate_structured("hi")

    with pytest.raises(TypeError, match="Pydantic BaseModel"):
        await agent0.generate_structured("hi", response_model=dict)

    # Pydantic model with invalid JSON -> Pydantic validation error -> valid response
    agent1 = _FakeStructuredAgent(
        [
            "not json at all",
            '{"order_id": "ORD-1", "refund_eligible": true}',  # missing amount_cents
            '```json\n{"order_id": "ORD-1", "refund_eligible": true, "amount_cents": 2500}\n```',
        ]
    )
    out = await agent1.generate_structured(
        [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "check"},
        ],
        response_model=_OrderSummary,
        config=StructuredOutputConfig(max_retries=3),
    )
    assert isinstance(out, _OrderSummary)
    assert out.amount_cents == 2500
    assert len(agent1.calls) == 3
    assert "did not match the required schema" in agent1.calls[2][-1]["content"]

    # Lightweight JSON-schema path (verifies Pydantic v2 ValidationError constructor fix!)
    schema = {
        "type": "object",
        "required": ["name", "tags", "count", "score", "active"],
        "properties": {
            "name": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "count": {"type": "integer"},
            "score": {"type": "number"},
            "active": {"type": "boolean"},
        },
    }
    agent2 = _FakeStructuredAgent(
        [
            '{"name": "ok", "tags": ["a"], "count": true, "score": 1.5, "active": true}',
            '{"name": "ok", "tags": ["a"], "count": 2, "score": 1.5, "active": true}',
        ]
    )
    valid_dict = await agent2.generate_structured(
        "extract", json_schema=schema, config=StructuredOutputConfig(max_retries=2)
    )
    assert valid_dict["count"] == 2
    assert "Expected integer, got bool" in agent2.calls[1][-1]["content"]

    # Exhausting retries raises StructuredOutputError with raw_outputs
    agent3 = _FakeStructuredAgent(['["not-an-object"]', '{"name": 123}'])
    with pytest.raises(StructuredOutputError) as exc_info:
        await agent3.generate_structured(
            "extract", json_schema=schema, config=StructuredOutputConfig(max_retries=2)
        )
    assert exc_info.value.attempts == 2
    assert len(exc_info.value.raw_outputs) == 2

    # Direct schema edge branches (array, string, number, boolean)
    for bad_val, sub_schema in [
        ("not-list", {"type": "array", "items": {"type": "string"}}),
        (123, {"type": "string"}),
        (True, {"type": "number"}),
        ("yes", {"type": "boolean"}),
        ({}, {"type": "object", "required": ["x"]}),
    ]:
        with pytest.raises(ValueError):
            agent3._validate_json_schema(bad_val, sub_schema)


# ---------------------------------------------------------------------------
# 3. stateset_agents.rewards.llm_judge_adapter
# ---------------------------------------------------------------------------


class _FakeJudge:
    def __init__(
        self, score: float = 0.85, fail: bool = False, with_config: bool = True
    ):
        self._score = score
        self._fail = fail
        if with_config:
            self.config = SimpleNamespace(model_name="fake-judge-v1")

    async def evaluate(self, *, query: str, response: str) -> float:
        if self._fail:
            raise RuntimeError("judge timeout")
        return self._score


class _FixedHeuristic(RewardFunction):
    def __init__(self, value: float = 0.4) -> None:
        super().__init__(weight=1.0, reward_type=RewardType.IMMEDIATE, name="fixed")
        self._value = value

    async def compute_reward(
        self, turns: list[ConversationTurn], context: dict[str, Any] | None = None
    ) -> RewardResult:
        return RewardResult(score=self._value, components={"fixed": self._value})


@pytest.mark.asyncio
async def test_llm_judge_adapters_and_factories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turns = [
        ConversationTurn(role="user", content="Refund order #1"),
        ConversationTurn(role="assistant", content="Refund issued for order #1."),
    ]
    assert _extract_query_and_response(turns, None) == (
        "Refund order #1",
        "Refund issued for order #1.",
    )
    assert _extract_query_and_response([], {"prompt": "hi"}) == ("hi", "")

    # LLMJudgeReward: success, missing .config attribute, empty response, exception fallback
    r_ok = await LLMJudgeReward(_FakeJudge(0.9)).compute_reward(turns)
    assert r_ok.score == pytest.approx(0.9)
    assert r_ok.metadata["judge_model"] == "fake-judge-v1"

    r_no_cfg = await LLMJudgeReward(_FakeJudge(0.8, with_config=False)).compute_reward(
        turns
    )
    assert r_no_cfg.score == pytest.approx(0.8)
    assert r_no_cfg.metadata["judge_model"] == "unknown"

    r_empty = await LLMJudgeReward(_FakeJudge(0.9)).compute_reward(
        [ConversationTurn(role="user", content="only user")]
    )
    assert r_empty.score == 0.0

    r_err = await LLMJudgeReward(_FakeJudge(fail=True)).compute_reward(turns)
    assert r_err.score == pytest.approx(0.5)

    # LLMJudgeRewardComponent
    comp = LLMJudgeRewardComponent(_FakeJudge(0.75), name="judge_c", weight=0.6)
    assert comp.get_info()["name"] == "judge_c"
    assert await comp.compute_score(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        context={"prompt": "fallback"},
    ) == pytest.approx(0.75)
    assert await comp.compute_score([{"role": "user", "content": "q"}]) == 0.0
    assert await LLMJudgeRewardComponent(_FakeJudge(fail=True)).compute_score(
        [{"role": "assistant", "content": "a"}]
    ) == pytest.approx(0.5)

    # LLMJudgeRewardWithFallback: active judge, failing judge, no judge, lazy heuristic
    wf_active = LLMJudgeRewardWithFallback(
        judge=_FakeJudge(0.8),
        judge_weight=0.7,
        heuristic_weight=0.3,
        heuristic=_FixedHeuristic(0.4),
    )
    res_active = await wf_active.compute_reward(turns)
    assert res_active.score == pytest.approx(0.7 * 0.8 + 0.3 * 0.4)
    assert res_active.metadata["mode"] == "llm_judge"

    wf_fail = LLMJudgeRewardWithFallback(
        judge=_FakeJudge(fail=True), heuristic=_FixedHeuristic(0.4)
    )
    res_fail = await wf_fail.compute_reward(turns)
    assert res_fail.score == pytest.approx(0.4)
    assert res_fail.metadata["mode"] == "heuristic_fallback"

    wf_default = LLMJudgeRewardWithFallback(judge=None)
    res_default = await wf_default.compute_reward(turns)
    assert res_default.metadata["mode"] == "heuristic_fallback"

    # Factories without API keys fall back cleanly
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    r_fb = create_rlaif_reward(provider="openai", api_key=None)
    assert isinstance(r_fb, LLMJudgeRewardWithFallback)
    assert r_fb.judge is None
    assert create_rlaif_component(provider="openai", api_key=None) is None

    # Factories with API key construct active judge wrappers without making network calls
    r_live = create_rlaif_reward(
        provider="openai",
        model_name="gpt-4o-mini",
        api_key="test-key-not-used",
        criteria=["helpfulness"],
    )
    assert r_live.judge is not None
    c_live = create_rlaif_component(
        provider="openai", model_name="gpt-4o-mini", api_key="test-key-not-used"
    )
    assert isinstance(c_live, LLMJudgeRewardComponent)

    # Bad criteria string fails safely into heuristic fallback
    r_bad = create_rlaif_reward(criteria=["not_a_real_criterion"], api_key="k")
    assert r_bad.judge is None


# ---------------------------------------------------------------------------
# 4. stateset_agents.rewards.kimi_k25_reward
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kimi_k25_reward_components_and_factories() -> None:
    # ThinkingModeReward
    tm = ThinkingModeReward(min_reasoning_length=20, max_reasoning_length=200)
    assert await tm.compute_score([{"role": "assistant", "content": "hi"}]) == 0.0
    assert (
        await tm.compute_score(
            [{"role": "assistant", "content": "hi", "reasoning_content": "short"}]
        )
        == 0.1
    )
    assert await tm.compute_score([], context={"reasoning_content": "x" * 250}) == 0.7
    rich_reasoning = (
        "First, let me analyze the user's refund request. "
        "Wait, let me rethink the policy window — clearly we are confident it qualifies."
    )
    assert await tm.compute_score(
        [], context={"reasoning_content": rich_reasoning}
    ) == pytest.approx(1.0)
    plain_reasoning = (
        "Checking the details step by step without any special cue words at all."
    )
    assert await tm.compute_score(
        [], context={"reasoning_content": plain_reasoning}
    ) == pytest.approx(0.6)

    # MultimodalConsistencyReward
    mm = MultimodalConsistencyReward(min_visual_references=2)
    assert await mm.compute_score([], context={"has_visual_input": False}) == 1.0
    assert await mm.compute_score([], context={"has_visual_input": True}) == 0.0
    assert (
        await mm.compute_score(
            [{"role": "assistant", "content": "The answer is 42."}],
            context={"has_visual_input": True},
        )
        == 0.3
    )
    assert (
        await mm.compute_score(
            [{"role": "assistant", "content": "I can see a blue box."}],
            context={"has_visual_input": True},
        )
        == 0.3
    )
    assert await mm.compute_score(
        [{"role": "assistant", "content": "I can see the image clearly."}],
        context={"has_visual_input": True},
    ) == pytest.approx(0.8)
    assert (
        await mm.compute_score(
            [
                {
                    "role": "assistant",
                    "content": "In the image, the diagram and chart are clearly visible.",
                }
            ],
            context={"has_visual_input": True},
        )
        == 1.0
    )

    # CodeExecutionReward (regression: non-coding tasks get 1.0 even without code blocks!)
    ce = CodeExecutionReward(require_code_blocks=True, require_explanation=True)
    assert await ce.compute_score([], context={"is_coding_task": True}) == 0.0
    assert (
        await ce.compute_score(
            [{"role": "assistant", "content": "Sure, happy to help with your order!"}],
            context={"is_coding_task": False},
        )
        == 1.0
    )
    assert (
        await ce.compute_score(
            [{"role": "assistant", "content": "No code block here"}],
            context={"is_coding_task": True},
        )
        == 0.0
    )
    code_resp = "Here is the code:\n```python\nimport math\ndef solve(x):\n    return x * 2\n```"
    code_score = await ce.compute_score(
        [{"role": "assistant", "content": code_resp}],
        context={"is_coding_task": True},
    )
    assert 0.8 <= code_score <= 1.0
    ce_relaxed = CodeExecutionReward(
        require_code_blocks=False, require_explanation=False
    )
    assert (
        await ce_relaxed.compute_score(
            [{"role": "assistant", "content": "Explanation only"}],
            context={"is_coding_task": True},
        )
        == 1.0
    )

    # LongContextReward
    lc = LongContextReward(
        require_earlier_reference=True, context_retention_threshold=0.7
    )
    assert await lc.compute_score([], context={"conversation_turns": 2}) == 1.0
    assert (
        await lc.compute_score(
            [{"role": "assistant", "content": "ok"}],
            context={"conversation_turns": 6, "earlier_messages": []},
        )
        == 1.0
    )
    assert await lc.compute_score(
        [{"role": "assistant", "content": "Here is a fresh answer."}],
        context={"conversation_turns": 6, "earlier_messages": ["order 99"]},
    ) == pytest.approx(0.7)
    assert (
        await lc.compute_score(
            [
                {
                    "role": "assistant",
                    "content": "As mentioned earlier regarding order 99, refund approved.",
                }
            ],
            context={"conversation_turns": 6, "earlier_messages": ["order 99"]},
        )
        == 1.0
    )

    # Factory builders
    cs_reward = create_kimi_k25_customer_service_reward(
        include_thinking=True,
        include_multimodal=True,
        include_code=True,
        include_long_context=True,
    )
    conv_reward = create_kimi_k25_conversational_reward(
        include_thinking=True,
        include_multimodal=True,
        include_code=True,
        include_long_context=True,
    )
    assert len(cs_reward.components) == 4
    assert len(conv_reward.components) == 4


# ---------------------------------------------------------------------------
# 5. stateset_agents.data.nemotron_vl
# ---------------------------------------------------------------------------


class _FakeVLTokenizer:
    def apply_chat_template(
        self,
        history: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in history]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)


class _FakeVLProcessor:
    image_token = "<image>"

    def __init__(
        self, *, drop_pixels: bool = False, corrupt_prefix: bool = False
    ) -> None:
        self.tokenizer = _FakeVLTokenizer()
        self._drop_pixels = drop_pixels
        self._corrupt_prefix = corrupt_prefix

    def __call__(
        self,
        *,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
        truncation: bool = False,
        images: list[Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        ids = [ord(ch) % 250 + 1 for ch in text]
        if self._corrupt_prefix and not text.endswith("</assistant>"):
            ids = [999] + ids[1:]
        input_ids = torch.tensor([ids], dtype=torch.long)
        attn = torch.ones_like(input_ids)
        out: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attn}
        if not self._drop_pixels and images:
            out["pixel_values"] = [
                torch.zeros((3, img.height, img.width), dtype=torch.float32)
                for img in images
            ]
        return out


def test_nemotron_vl_dataset_validation_and_collator(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    Image.new("RGB", (8, 6), color=(255, 0, 0)).save(img1)
    Image.new("RGB", (12, 10), color=(0, 255, 0)).save(img2)

    ds_path = tmp_path / "vl.jsonl"
    row = {
        "id": "ex1",
        "messages": [
            {"role": "system", "content": "Inspect receipt images."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "a.png"},
                    {"type": "image", "image": "b.png"},
                    {"type": "text", "text": "Total?"},
                ],
            },
            {"role": "assistant", "content": "$42.00"},
        ],
    }
    ds_path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")

    ds = NemotronVLDataset(ds_path)
    assert len(ds) == 1
    item = ds[0]
    assert item["conversation"][1]["content"][0]["image"].mode == "RGB"

    # Collator pads mismatched multi-images, masks only assistant tokens, casts pixels to bf16
    collator = NemotronVLCollator(_FakeVLProcessor(), max_length=256)
    batch = collator([item])
    assert batch["pixel_values"].dtype == torch.bfloat16
    assert tuple(batch["pixel_values"].shape) == (2, 3, 10, 12)
    assert torch.any(batch["labels"] != -100)
    assert (batch["labels"][0, :10] == -100).all()

    # Fail-closed collator guards
    with pytest.raises(ValueError, match="max_length"):
        NemotronVLCollator(_FakeVLProcessor(), max_length=1)
    with pytest.raises(ValueError, match="batch size 1"):
        collator([item, item])
    with pytest.raises(ValueError, match="exceeds max_length"):
        NemotronVLCollator(_FakeVLProcessor(), max_length=5)([item])
    with pytest.raises(ValueError, match="discarded image pixels"):
        NemotronVLCollator(_FakeVLProcessor(drop_pixels=True))([item])
    with pytest.raises(ValueError, match="prefix mismatch"):
        NemotronVLCollator(_FakeVLProcessor(corrupt_prefix=True))([item])
    with pytest.raises(ValueError, match="requires an image"):
        collator(
            [
                {
                    "conversation": [
                        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "ok"}],
                        },
                    ]
                }
            ]
        )

    # Fail-closed dataset validation errors (empty, path traversal, reserved token, bad roles)
    bad_cases: list[str] = [
        "",
        json.dumps({"messages": [], "conversation": []}),
        json.dumps({"extra": 1, "messages": []}),
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "a.png"},
                            {"type": "text", "text": "inject <image> token"},
                        ],
                    },
                    {"role": "assistant", "content": "nope"},
                ]
            }
        ),
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "video", "video": "a.mp4"}],
                    },
                    {"role": "assistant", "content": "nope"},
                ]
            }
        ),
        json.dumps(
            {
                "messages": [
                    {"role": "assistant", "content": "wrong start"},
                ]
            }
        ),
    ]
    for idx, content in enumerate(bad_cases):
        bad_file = tmp_path / f"bad_{idx}.jsonl"
        bad_file.write_text(content + ("\n" if content else ""), encoding="utf-8")
        with pytest.raises(ValueError):
            NemotronVLDataset(bad_file)

    # Path traversal outside image_root is rejected
    outside = tmp_path.parent / "outside_escape.png"
    Image.new("RGB", (4, 4)).save(outside)
    try:
        sub = tmp_path / "sub"
        sub.mkdir()
        esc = sub / "esc.jsonl"
        esc.write_text(
            json.dumps(
                {
                    "conversation": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": "../../outside_escape.png"}
                            ],
                        },
                        {"role": "assistant", "content": "nope"},
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="inside image_root"):
            NemotronVLDataset(esc)
    finally:
        outside.unlink(missing_ok=True)
