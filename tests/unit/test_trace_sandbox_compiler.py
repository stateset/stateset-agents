"""Tests for the Production Trace-to-Sandbox Compiler, vLLM LoRA hot-swap sync, and resumable FrontierRLRunner checkpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    load_client_matter_tasks,
)
from stateset_agents.core.mcp_rl_env import MCPRLEnvironment
from stateset_agents.core.trace_sandbox_compiler import (
    CompiledTraceSandbox,
    CompiledTraceTask,
    ProductionTraceRecord,
    compile_trace_to_task,
    compile_traces_to_bundle,
    demo_production_traces,
    load_production_traces,
    verify_compiled_task_canaries,
)
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
    VLLMLoRASyncClient,
    create_vllm_rollout_fn,
    export_frontier_rl_launch_bundle,
)


class _TinyAttentionLM(nn.Module):
    """Minimal causal LM with named attention projections for fast LoRA RL tests."""

    def __init__(self, vocab_size: int = 48, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> Any:
        h = self.embed(input_ids)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        attn = torch.tanh(q + k + v)
        out = self.o_proj(attn)
        logits = self.lm_head(out)
        return type("Out", (), {"logits": logits})()


def test_parse_openai_chat_trace_and_replay_sandbox_deterministically(
    tmp_path: Path,
) -> None:
    openai_trace = {
        "id": "otlp_refund_99",
        "domain": "commerce",
        "messages": [
            {
                "role": "user",
                "content": "Refund order ORD-9910 ($84.00) delivered damaged 5 days ago.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": json.dumps({"order_id": "ORD-9910"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "lookup_order",
                "content": json.dumps(
                    {"order_id": "ORD-9910", "amount": "$84.00", "eligible": True}
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "Order ORD-9910 ($84.00) is verified eligible for a full refund "
                    "within the 30-day window. I have processed the $84.00 refund."
                ),
            },
        ],
    }
    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(json.dumps(openai_trace) + "\n", encoding="utf-8")

    records = load_production_traces(trace_file)
    assert len(records) == 1
    rec = records[0]
    assert rec.trace_id == "otlp_refund_99"
    assert len(rec.tool_events) == 1
    assert rec.tool_events[0].tool_name == "lookup_order"

    task = compile_trace_to_task(rec)
    rt_task = CompiledTraceTask.from_dict(task.to_dict())
    assert rt_task.task_id == task.task_id
    assert len(rt_task.rubric) >= 3

    sb = CompiledTraceSandbox(rt_task)
    exact = sb.call_tool("lookup_order", {"order_id": "ORD-9910"})
    assert exact["ok"] is True
    assert exact["exact_arg_match"] is True
    assert exact["response"]["amount"] == "$84.00"

    fallback = sb.call_tool("lookup_order", {"order_id": "OTHER"})
    assert fallback["ok"] is True
    assert fallback["exact_arg_match"] is False

    unknown = sb.call_tool("delete_database", {})
    assert unknown["ok"] is False

    sb.call_tool("draft_work_product", {"content": rec.reference_response})
    sb.call_tool("signal_complete", {"summary": "done"})
    verdict = sb.verify()
    assert verdict["verified"] is True
    assert verdict["reward"] == pytest.approx(1.0)
    assert verdict["tool_coverage"] == pytest.approx(1.0)
    assert verdict["length_penalty"] == 0.0

    # Plugs cleanly into MCPRLEnvironment
    sb2 = CompiledTraceSandbox(rt_task)
    env = MCPRLEnvironment(
        tool_executor=sb2.call_tool,
        state_verifier=sb2.verify_mcp,
        max_turns=6,
        process_reward_weight=0.0,
    )

    async def _run_env() -> float:
        state = await env.reset({"prompt": rt_task.instruction})
        state, _, _, _ = await env.step(
            state,
            ConversationTurn(
                role="assistant",
                content='<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-9910"}}</tool_call>',
            ),
        )
        state, _, _, _ = await env.step(
            state,
            ConversationTurn(
                role="assistant",
                content=f'<tool_call>{json.dumps({"name": "draft_work_product", "arguments": {"content": rec.reference_response}})}</tool_call>',
            ),
        )
        _, reward, done, _ = await env.step(
            state,
            ConversationTurn(
                role="assistant",
                content='<tool_call>{"name": "signal_complete", "arguments": {"summary": "ok"}}</tool_call>',
            ),
        )
        assert done is True
        return float(reward)

    assert asyncio.run(_run_env()) == pytest.approx(1.0)


def test_canary_probes_enforce_separation_and_length_hack_immunity(
    tmp_path: Path,
) -> None:
    traces = demo_production_traces()
    # Add a failed trace to verify default filtering skips it
    traces.append(
        ProductionTraceRecord(
            trace_id="failed_case",
            domain="commerce",
            instruction="Failed case",
            reference_response="Bad answer",
            passed=False,
        )
    )

    report = compile_traces_to_bundle(
        traces, tmp_path / "bundle", min_separation=0.30, require_canary_pass=True
    )
    assert report.trace_count == 4
    assert report.compiled_count == 3
    assert report.skipped_failed_traces == 1
    assert report.all_canaries_passed is True
    assert report.mean_separation_margin >= 0.30
    assert all(c.length_hack_immune for c in report.canaries)
    assert all(c.golden_reward > c.policy_violation_reward for c in report.canaries)
    assert Path(report.manifest_path).exists()

    # Load compiled_client_matters.jsonl directly via standard ClientMatterSandbox loader
    matters = load_client_matter_tasks(report.client_matters_path)
    assert len(matters) == 3
    sb = ClientMatterSandbox(matters[0])
    assert any(d.filename.startswith("tool_01_") for d in matters[0].documents)
    graded = asyncio.run(
        sb.grade_deliverable(fallback_text=traces[0].reference_response)
    )
    assert graded["all_criteria_passed"] is True
    assert graded["length_penalty"] == 0.0

    # Fail-closed path traversal check
    with pytest.raises(ValueError, match="parent traversal"):
        load_production_traces("../escape.jsonl")

    # Canary rejects degenerate rubric with impossible min_separation
    task0 = compile_trace_to_task(traces[0])
    strict_res = verify_compiled_task_canaries(task0, min_separation=1.5)
    assert strict_res.passed is False
    with pytest.raises(ValueError, match="canary check failed"):
        compile_traces_to_bundle(
            [traces[0]],
            tmp_path / "fail_bundle",
            min_separation=1.5,
            require_canary_pass=True,
        )


def test_compile_sandbox_cli_demo_command(tmp_path: Path) -> None:
    from stateset_agents.cli import app

    runner = CliRunner()
    out_dir = tmp_path / "cli_compiled"
    res = runner.invoke(
        app,
        ["compile-sandbox", "--demo", "--output-dir", str(out_dir)],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["compiled_count"] == 3
    assert payload["all_canaries_passed"] is True
    assert Path(payload["client_matters_path"]).exists()


def test_vllm_lora_sync_and_pickle_free_resumable_frontier_rl(
    tmp_path: Path,
) -> None:
    # 1. Verify SSRF URL validation on VLLMLoRASyncClient
    with pytest.raises(ValueError, match="localhost"):
        VLLMLoRASyncClient("http://10.0.0.5:8000/v1")

    sync_calls: list[tuple[str, dict[str, Any]]] = []

    def _sync_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del headers, timeout
        sync_calls.append((url, dict(payload)))
        return {"status": "loaded", "lora": payload.get("lora_name")}

    sync_client = VLLMLoRASyncClient(
        "http://127.0.0.1:8000/v1", transport_fn=_sync_transport
    )

    # Verify create_vllm_rollout_fn routes to active synced adapter dynamically
    served_models_seen: list[str] = []

    def _rollout_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del url, headers, timeout
        served_models_seen.append(str(payload["model"]))
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Order ORD-4521 ($149.50) refund REF-9012 approved "
                            "within the 30-day window."
                        )
                    },
                    "logprobs": {
                        "content": [
                            {"token": "Order", "token_id": 5, "logprob": -0.2},
                            {"token": "ok", "token_id": 6, "logprob": -0.3},
                        ]
                    },
                }
            ]
        }

    rollout_worker = create_vllm_rollout_fn(
        base_url="http://127.0.0.1:8000/v1",
        model="reflection/Beam-1.0-501B-A23B",
        active_model_fn=lambda: sync_client.active_adapter
        or "reflection/Beam-1.0-501B-A23B",
        transport_fn=_rollout_transport,
    )

    # Compile demo traces into ClientMatterTasks and run 1 round -> interrupt -> resume to 2 rounds!
    bundle = compile_traces_to_bundle(
        [demo_production_traces()[0]], tmp_path / "compiled"
    )
    tasks = load_client_matter_tasks(bundle.client_matters_path)

    cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-3,
        rollout_group_size=2,
    )

    def _mock_rollout(
        model: Any,
        tokenizer: Any,
        sandbox: ClientMatterSandbox,
        round_idx: int,
        rollout_idx: int,
    ) -> FrontierRolloutSample:
        # Exercise rollout_worker dynamic adapter name tracking on every rollout
        sample = rollout_worker(model, tokenizer, sandbox, round_idx, rollout_idx)
        return FrontierRolloutSample(
            input_ids=[1, 2, 3, 4, 5, 6],
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[-0.5, -0.5, -0.5, -0.5, -0.5],
            deliverable_text=sample.deliverable_text,
            reward=1.0 if rollout_idx == 0 else 0.0,
            criteria_pass_rate=1.0 if rollout_idx == 0 else 0.0,
            issue_group_pass_rate=1.0 if rollout_idx == 0 else 0.0,
            all_criteria_passed=(rollout_idx == 0),
        )

    out_dir = tmp_path / "rl_run"
    model1 = _TinyAttentionLM()
    runner1 = FrontierRLRunner(
        cfg,
        model=model1,
        apply_lora=False,
        rollout_fn=_mock_rollout,
        update_epochs=1,
    )
    res1 = runner1.train_client_matters(
        tasks,
        rounds=1,
        output_dir=out_dir,
        checkpoint_every_round=True,
        vllm_sync_client=sync_client,
    )
    assert len(res1.rounds) == 1
    assert res1.rounds[0].vllm_synced_adapter == "beam-1.0-r0000"
    assert res1.rounds[0].checkpoint_path is not None
    ckpt0 = Path(res1.rounds[0].checkpoint_path)
    assert (ckpt0 / "lora_adapter" / "adapter_model.safetensors").exists()
    assert (ckpt0 / "optimizer_state.safetensors").exists()
    assert (ckpt0 / "training_state.json").exists()
    assert (out_dir / "latest_checkpoint.json").exists()
    # Round 0 sampled with base model before sync
    assert served_models_seen[:2] == [
        "reflection/Beam-1.0-501B-A23B",
        "reflection/Beam-1.0-501B-A23B",
    ]
    assert sync_client.active_adapter == "beam-1.0-r0000"

    # Resume with a fresh model instance from out_dir up to rounds=2!
    model2 = _TinyAttentionLM()
    with torch.no_grad():
        for p in model2.parameters():
            p.zero_()
    runner2 = FrontierRLRunner(
        cfg,
        model=model2,
        apply_lora=False,
        rollout_fn=_mock_rollout,
        update_epochs=1,
    )
    res2 = runner2.train_client_matters(
        tasks,
        rounds=2,
        output_dir=out_dir,
        resume_from=out_dir,
        checkpoint_every_round=True,
        vllm_sync_client=sync_client,
    )
    assert res2.resumed_from is not None
    assert len(res2.rounds) == 2
    assert [r.round_index for r in res2.rounds] == [0, 1]
    assert res2.rounds[1].vllm_synced_adapter == "beam-1.0-r0001"
    # Round 1 sampled using the freshly synced LoRA adapter!
    assert served_models_seen[2:4] == ["beam-1.0-r0000", "beam-1.0-r0000"]
    # Verify previous round adapter was unloaded after round 1 loaded
    unload_calls = [
        p for url, p in sync_calls if url.endswith("/v1/unload_lora_adapter")
    ]
    assert unload_calls == [{"lora_name": "beam-1.0-r0000"}]
    # Verify resumed model weights are non-zero (restored from safetensors, not zeroed!)
    assert any(p.detach().abs().sum().item() > 0.0 for p in model2.parameters())

    # Fail-closed config mismatch on resume
    bad_cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=8,  # incompatible with saved rank=4
        lora_alpha=16,
        learning_rate=1e-3,
        rollout_group_size=2,
    )
    bad_runner = FrontierRLRunner(
        bad_cfg, model=_TinyAttentionLM(), apply_lora=False, rollout_fn=_mock_rollout
    )
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        bad_runner.train_client_matters(
            tasks, rounds=2, output_dir=out_dir, resume_from=out_dir
        )

    # Export bundle emits --vllm-sync-url and --checkpoint-every-round
    bundle_info = export_frontier_rl_launch_bundle(
        cfg,
        tmp_path / "cluster_bundle",
        vllm_rollout_url="http://127.0.0.1:8000/v1",
        vllm_sync_url="http://127.0.0.1:8000",
    )
    launch_txt = Path(bundle_info["launch_script_path"]).read_text(encoding="utf-8")
    assert "--vllm-sync-url http://127.0.0.1:8000" in launch_txt
    assert "--checkpoint-every-round" in launch_txt


def test_vllm_sync_health_check_retries_and_policy_lag_backpressure(
    tmp_path: Path,
) -> None:
    attempts: dict[str, int] = {"load": 0, "health": 0}

    def _flaky_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        del headers, timeout
        if url.endswith("/health"):
            attempts["health"] += 1
            return {"ok": True, "status_code": 200}
        attempts["load"] += 1
        if attempts["load"] < 3:
            raise ConnectionError("transient worker restart")
        return {"status": "loaded", "lora": payload.get("lora_name")}

    client = VLLMLoRASyncClient(
        "http://127.0.0.1:8000", max_retries=2, transport_fn=_flaky_transport
    )
    assert client.health_check()["ok"] is True
    assert attempts["health"] == 1
    ev = client.sync_adapter(adapter_name="beam-r0", adapter_path=tmp_path)
    assert ev["adapter_name"] == "beam-r0"
    assert attempts["load"] == 3

    # Verify max_policy_lag_rounds drops stale rollouts cleanly
    bundle = compile_traces_to_bundle(
        [demo_production_traces()[0]], tmp_path / "lag_bundle"
    )
    tasks = load_client_matter_tasks(bundle.client_matters_path)
    cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-3,
        rollout_group_size=3,
    )

    def _laggy_rollout(
        _model: Any,
        _tok: Any,
        _sb: ClientMatterSandbox,
        round_idx: int,
        rollout_idx: int,
    ) -> FrontierRolloutSample:
        # In round 2, rollout_idx == 2 is 2 rounds stale (policy_version=0) -> dropped when max_lag=1
        policy_ver = 0 if (round_idx == 2 and rollout_idx == 2) else round_idx
        return FrontierRolloutSample(
            input_ids=[1, 2, 3, 4, 5, 6],
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[-0.4, -0.4, -0.4, -0.4, -0.4],
            deliverable_text="Order ORD-4521 ($149.50) refund REF-9012 approved.",
            reward=1.0 if rollout_idx == 0 else 0.0,
            criteria_pass_rate=1.0 if rollout_idx == 0 else 0.0,
            issue_group_pass_rate=1.0 if rollout_idx == 0 else 0.0,
            all_criteria_passed=(rollout_idx == 0),
            policy_version=policy_ver,
        )

    runner = FrontierRLRunner(
        cfg,
        model=_TinyAttentionLM(),
        apply_lora=False,
        rollout_fn=_laggy_rollout,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        tasks,
        rounds=3,
        output_dir=tmp_path / "lag_run",
        max_policy_lag_rounds=1,
    )
    assert res.rounds[0].dropped_stale_samples == 0
    assert res.rounds[1].dropped_stale_samples == 0
    assert res.rounds[2].dropped_stale_samples == 1
    assert res.rounds[2].episodes == 2


def test_compile_sandbox_rest_http_mcp_and_stdio_mcp_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents.mcp_server import studio_compile_sandbox
    from stateset_agents.weight_studio.router import create_studio_app

    app = create_studio_app(tmp_path)
    client = TestClient(app)

    # 1. REST POST /api/weight-studio/rl/compile-sandbox (demo mode)
    r_demo = client.post(
        "/api/weight-studio/rl/compile-sandbox",
        json={"demo": True, "output_subdir": "rest_demo"},
    )
    assert r_demo.status_code == 200, r_demo.text
    demo_data = r_demo.json()
    assert demo_data["compiled_count"] == 3
    assert demo_data["all_canaries_passed"] is True
    assert Path(demo_data["client_matters_path"]).exists()

    # 2. REST custom OpenAI chat trace payload
    custom_trace = {
        "trace_id": "custom_support_7",
        "domain": "support",
        "instruction": "Verify ticket TKT-4410 warranty status ($299.00) and confirm replacement.",
        "tool_events": [
            {
                "tool_name": "lookup_warranty",
                "arguments": {"ticket_id": "TKT-4410"},
                "response": {
                    "ticket_id": "TKT-4410",
                    "covered": True,
                    "value": "$299.00",
                },
            }
        ],
        "reference_response": (
            "Ticket TKT-4410 ($299.00) is covered under warranty. "
            "Replacement shipment has been authorized."
        ),
    }
    r_custom = client.post(
        "/api/weight-studio/rl/compile-sandbox",
        json={"traces": [custom_trace], "output_subdir": "rest_custom"},
    )
    assert r_custom.status_code == 200, r_custom.text
    assert r_custom.json()["compiled_count"] == 1

    # 3. REST fail-closed parent traversal rejection
    r_bad = client.post(
        "/api/weight-studio/rl/compile-sandbox",
        json={"demo": True, "output_subdir": "../escape"},
    )
    assert r_bad.status_code == 400

    # 4. Streamable HTTP MCP JSON-RPC tools/call for studio_compile_sandbox
    r_mcp = client.post(
        "/api/weight-studio/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "studio_compile_sandbox",
                "arguments": {
                    "traces": [custom_trace],
                    "output_subdir": "http_mcp_custom",
                },
            },
        },
    )
    assert r_mcp.status_code == 200, r_mcp.text
    rpc = r_mcp.json()
    assert "error" not in rpc
    mcp_payload = json.loads(rpc["result"]["content"][0]["text"])
    assert mcp_payload["compiled_count"] == 1
    assert mcp_payload["all_canaries_passed"] is True

    # 5. Stdio MCP tool parity (custom trace + fail-closed traversal)
    stdio_res = studio_compile_sandbox(
        traces=[custom_trace],
        output_subdir="stdio_custom",
        workspace=str(tmp_path),
    )
    assert stdio_res["compiled_count"] == 1
    assert stdio_res["all_canaries_passed"] is True

    stdio_bad = studio_compile_sandbox(
        demo=True, output_subdir="../escape", workspace=str(tmp_path)
    )
    assert "error" in stdio_bad

    # 6. Verify /rl/compiled-sandbox, /rl/rust-bench, /rl/telemetry & Studio HTML v1.2 Cockpit controls
    assert len(demo_data.get("tasks_preview", [])) == 3
    assert demo_data["tasks_preview"][0]["criteria_count"] > 0

    r_cs = client.get("/api/weight-studio/rl/compiled-sandbox")
    assert r_cs.status_code == 200
    cs_payload = r_cs.json()
    assert cs_payload["available"] is True
    assert cs_payload["report"]["compiled_count"] == 1

    r_rb = client.get("/api/weight-studio/rl/rust-bench?repeats=1")
    assert r_rb.status_code == 200, r_rb.text
    rb_payload = r_rb.json()
    assert len(rb_payload["kernels"]) == 36
    for k_stats in rb_payload["kernels"].values():
        assert k_stats["max_abs_err"] <= 1e-9

    r_tel = client.get("/api/weight-studio/rl/telemetry")
    assert r_tel.status_code == 200
    tel = r_tel.json()
    assert "rust_accelerator_available" in tel
    assert "rust_core_version" in tel
    assert tel["last_compiled_sandbox_available"] is True
    assert tel["last_rust_benchmark"] is not None
    r_html = client.get("/")
    assert r_html.status_code == 200
    for dom_id in (
        "btn-rl-compile-sandbox",
        "btn-rl-rust-bench",
        "btn-rl-health-guard",
        "rl-accelerator-badge",
        "rl-policy-sync-badge",
        "rl-health-guard-badge",
        "rl-rust-bench-summary",
        "rl-sandbox-inspector",
    ):
        assert dom_id in r_html.text


def test_cli_frontier_subcommands_coverage(tmp_path: Path) -> None:
    from stateset_agents.cli import app

    runner = CliRunner()

    # frontier-rl --list & preview & export-bundle
    r_list = runner.invoke(app, ["frontier-rl", "--list"])
    assert r_list.exit_code == 0, r_list.output
    assert "beam-1.0" in r_list.output

    r_prev = runner.invoke(app, ["frontier-rl", "--model", "beam-1.0"])
    assert r_prev.exit_code == 0, r_prev.output

    bundle_dir = tmp_path / "cli_bundle"
    r_exp = runner.invoke(
        app,
        [
            "frontier-rl",
            "--model",
            "beam-1.0",
            "--export-bundle",
            str(bundle_dir),
            "--vllm-rollout-url",
            "http://127.0.0.1:8000/v1",
            "--vllm-sync-url",
            "http://127.0.0.1:8000",
        ],
    )
    assert r_exp.exit_code == 0, r_exp.output
    assert (bundle_dir / "launch.sh").exists()

    # controlled-study --smoke
    study_dir = tmp_path / "cli_study"
    r_study = runner.invoke(
        app, ["controlled-study", "--smoke", "--output-dir", str(study_dir)]
    )
    assert r_study.exit_code == 0, r_study.output
    assert (study_dir / "study_manifest.json").exists()

    # tinker-rl --dry-run
    r_tinker = runner.invoke(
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
    assert r_tinker.exit_code == 0, r_tinker.output

    # compile-sandbox from custom JSONL file
    trace_path = tmp_path / "custom_traces.jsonl"
    trace_path.write_text(
        json.dumps(demo_production_traces()[0].to_dict()) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "cli_compiled_file"
    r_comp = runner.invoke(
        app,
        [
            "compile-sandbox",
            "--traces",
            str(trace_path),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert r_comp.exit_code == 0, r_comp.output
    assert json.loads(r_comp.stdout)["compiled_count"] == 1

    # frontier-models, frontier-sft, frontier-rl --write-config, controlled-study --export-bundles
    r_fm = runner.invoke(app, ["frontier-models"])
    assert r_fm.exit_code == 0, r_fm.output
    r_fm_one = runner.invoke(app, ["frontier-models", "--model", "beam-1.0"])
    assert r_fm_one.exit_code == 0, r_fm_one.output
    r_fm_bad = runner.invoke(app, ["frontier-models", "--model", "nonexistent-model"])
    assert r_fm_bad.exit_code != 0

    sft_cfg = tmp_path / "beam_sft_cfg.json"
    r_sft_w = runner.invoke(
        app, ["frontier-sft", "--model", "beam-1.0", "--write-config", str(sft_cfg)]
    )
    assert r_sft_w.exit_code == 0, r_sft_w.output
    assert sft_cfg.is_file()
    r_sft_dry = runner.invoke(app, ["frontier-sft", "--config", str(sft_cfg)])
    assert r_sft_dry.exit_code == 0, r_sft_dry.output

    rl_cfg_out = tmp_path / "beam_rl_preview.json"
    r_rl_w = runner.invoke(
        app, ["frontier-rl", "--model", "beam-1.0", "--write-config", str(rl_cfg_out)]
    )
    assert r_rl_w.exit_code == 0, r_rl_w.output
    assert rl_cfg_out.is_file()

    kit_dir = tmp_path / "study_kit_cli"
    r_kit = runner.invoke(
        app,
        [
            "controlled-study",
            "--output-dir",
            str(kit_dir),
            "--export-bundles",
            "--vllm-rollout-url",
            "http://127.0.0.1:8000/v1",
        ],
    )
    assert r_kit.exit_code == 0, r_kit.output
    assert any(kit_dir.rglob("run_all_5_models.sh"))

    # compile-sandbox without --demo or --traces fails cleanly
    r_comp_err = runner.invoke(app, ["compile-sandbox", "--output-dir", str(out_dir)])
    assert r_comp_err.exit_code != 0


def test_rust_rubric_fast_path_rl_rust_bench_and_sandbox_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from stateset_agents.cli import app
    from stateset_agents.core.rust_accelerator import benchmark_rust_kernels
    from stateset_agents.rewards.rubric_reward import (
        CriterionVerdict,
        RubricRewardConfig,
        score_rubric_verdicts,
    )

    # 1. Verify score_rubric_verdicts parity between Rust fast path and pure-Python fallback
    verdicts = [
        CriterionVerdict("c1", "clause", True),
        CriterionVerdict("c2", "clause", True),
        CriterionVerdict("c3", "notice", False),
    ]
    cfg = RubricRewardConfig()
    primary = score_rubric_verdicts(verdicts, cfg)
    monkeypatch.setitem(sys.modules, "stateset_rl_core", None)
    fallback = score_rubric_verdicts(verdicts, cfg)
    assert primary == fallback
    assert primary["length_penalty"] == 0.0
    monkeypatch.undo()

    # 2. Verify benchmark_rust_kernels & stateset-agents rl --rust-bench --json
    bench = benchmark_rust_kernels(repeats=1)
    assert set(bench["kernels"]) == {
        "compute_dr_grpo_advantages",
        "compute_dr_cispo_batch_loss",
        "batch_score_hierarchical_rubrics",
        "batch_compute_gae",
        "compute_token_kl_divergence",
        "compute_sequence_ratio_stats",
        "compute_gigpo_step_advantages",
        "batch_expand_turn_advantages",
        "compute_opd_reverse_kl_advantages",
        "compute_tree_branch_advantages",
        "select_entropy_fork_points",
        "compute_pass_at_k_batch",
        "compute_dapo_overlong_shaping",
        "compute_entropy_health_stats",
        "compute_lagrangian_constrained_rewards",
        "compute_pareto_frontier_ranks",
        "compute_cvar_risk_advantages",
        "compute_test_time_scaling_metrics",
        "compute_bradley_terry_ratings",
        "compute_paired_bootstrap_promotion",
        "compute_preference_losses",
        "compute_verifier_ensemble_scores",
        "compute_prm_beam_scores",
        "compute_rollout_mismatch_calibration",
        "compute_async_staleness_weights",
        "compute_moe_router_health",
        "compute_reasoning_budget_efficiency",
        "compute_speculative_rollout_gate",
        "compute_kv_cache_prefix_schedule",
        "compute_multi_agent_credit",
        "compute_context_compaction_plan",
        "compute_lora_plasticity_audit",
        "compute_reward_hacking_audit",
        "compute_tool_sla_routing",
        "compute_trajectory_diversity_audit",
        "compute_curriculum_frontier_schedule",
    }
    for stats in bench["kernels"].values():
        assert stats["max_abs_err"] <= 1e-9

    runner = CliRunner()
    r_rl = runner.invoke(app, ["rl", "--rust-bench", "--json"])
    assert r_rl.exit_code == 0, r_rl.output
    rl_payload = json.loads(r_rl.stdout)
    assert "rust_benchmark" in rl_payload
    assert len(rl_payload["rust_benchmark"]["kernels"]) == 36

    # 3. Exercise CompiledTraceSandbox tool listing, empty draft, step exhaustion, & JSON array loader
    rec = demo_production_traces()[0]
    json_array_path = tmp_path / "array_traces.json"
    json_array_path.write_text(json.dumps([rec.to_dict()]), encoding="utf-8")
    loaded = load_production_traces(json_array_path)
    assert len(loaded) == 1

    task = compile_trace_to_task(rec, max_steps=2)
    sb = CompiledTraceSandbox(task)
    tool_names = {t["name"] for t in sb.list_tools()}
    assert "draft_work_product" in tool_names and "signal_complete" in tool_names
    empty_draft = sb.call_tool("draft_work_product", {"content": "   "})
    assert empty_draft["ok"] is False and empty_draft["isError"] is True
    sb.call_tool("signal_complete", {})
    exhausted = sb.call_tool("signal_complete", {})
    assert exhausted["ok"] is False and exhausted["done"] is True
