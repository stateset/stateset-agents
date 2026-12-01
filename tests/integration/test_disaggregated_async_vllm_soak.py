"""Live localhost HTTP soak test for disaggregated async FrontierRL + vLLM LoRA hot-swap.

Spins up a real ``ThreadingHTTPServer`` implementing vLLM's ``/health``,
``/v1/chat/completions`` (with per-token ``logprobs``), ``/v1/load_lora_adapter``,
and ``/v1/unload_lora_adapter`` endpoints over loopback TCP sockets, injects a
transient HTTP 503 failure on the first LoRA sync to exercise retries, and
verifies mid-run interrupt + pickle-free safetensors resume + policy-lag
backpressure end-to-end.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterSandbox,
    load_client_matter_tasks,
)
from stateset_agents.core.trace_sandbox_compiler import (
    compile_traces_to_bundle,
    demo_production_traces,
)
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    FrontierRLRunner,
    FrontierRolloutSample,
    VLLMLoRASyncClient,
    create_vllm_rollout_fn,
)


class _TinyAttentionLM(nn.Module):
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


def test_live_http_vllm_lora_hotswap_retry_crash_resume_and_policy_lag(
    tmp_path: Path,
) -> None:
    """Exercise real httpx loopback HTTP against a mock vLLM LoRA server across resume."""
    state: dict[str, Any] = {
        "health_calls": 0,
        "load_attempts": 0,
        "loaded_adapters": [],
        "unloaded_adapters": [],
        "served_models": [],
        "lock": threading.Lock(),
    }

    class _MockVLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                with state["lock"]:
                    state["health_calls"] += 1
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

            if self.path == "/v1/load_lora_adapter":
                with state["lock"]:
                    state["load_attempts"] += 1
                    # Inject a real transient 503 failure on the very first attempt
                    if state["load_attempts"] == 1:
                        self._send_json(503, {"error": "worker temporarily busy"})
                        return
                    lora_path = Path(str(body["lora_path"]))
                    assert (lora_path / "adapter_model.safetensors").is_file()
                    state["loaded_adapters"].append(str(body["lora_name"]))
                self._send_json(
                    200, {"status": "loaded", "lora_name": body["lora_name"]}
                )
                return

            if self.path == "/v1/unload_lora_adapter":
                with state["lock"]:
                    state["unloaded_adapters"].append(str(body["lora_name"]))
                self._send_json(
                    200, {"status": "unloaded", "lora_name": body["lora_name"]}
                )
                return

            if self.path == "/v1/chat/completions":
                with state["lock"]:
                    state["served_models"].append(str(body["model"]))
                self._send_json(
                    200,
                    {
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
                                        {
                                            "token": "Order",
                                            "token_id": 5,
                                            "logprob": -0.25,
                                        },
                                        {
                                            "token": "approved",
                                            "token_id": 6,
                                            "logprob": -0.35,
                                        },
                                    ]
                                },
                            }
                        ]
                    },
                )
                return

            self._send_json(404, {"error": f"unknown path {self.path}"})

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
    except PermissionError:
        pytest.skip("Loopback socket binding disabled in sandbox")

    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_root = f"http://127.0.0.1:{port}"
        sync_client = VLLMLoRASyncClient(
            base_root,
            max_retries=2,
            timeout_seconds=10.0,
            unload_previous=True,
        )
        health = sync_client.health_check()
        assert health["ok"] is True
        assert health["status_code"] == 200
        assert state["health_calls"] == 1

        rollout_worker = create_vllm_rollout_fn(
            base_url=f"{base_root}/v1",
            model="reflection/Beam-1.0-501B-A23B",
            active_model_fn=lambda: sync_client.active_adapter
            or "reflection/Beam-1.0-501B-A23B",
            timeout_seconds=10.0,
        )

        bundle = compile_traces_to_bundle(
            [demo_production_traces()[0]], tmp_path / "soak_tasks"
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

        def _http_rollout(
            model: Any,
            tok: Any,
            sb: ClientMatterSandbox,
            round_idx: int,
            rollout_idx: int,
        ) -> FrontierRolloutSample:
            live = rollout_worker(model, tok, sb, round_idx, rollout_idx)
            # Round 2 rollout 2 simulates an overly stale async worker (policy_version=0)
            policy_ver = 0 if (round_idx == 2 and rollout_idx == 2) else round_idx
            return FrontierRolloutSample(
                input_ids=[1, 2, 3, 4, 5, 6],
                response_mask=[0, 0, 1, 1, 1, 1],
                old_logprobs=[-0.4, -0.4, -0.4, -0.4, -0.4],
                deliverable_text=live.deliverable_text,
                reward=1.0 if rollout_idx == 0 else 0.0,
                criteria_pass_rate=1.0 if rollout_idx == 0 else 0.0,
                issue_group_pass_rate=1.0 if rollout_idx == 0 else 0.0,
                all_criteria_passed=(rollout_idx == 0),
                policy_version=policy_ver,
            )

        run_dir = tmp_path / "live_soak_run"
        # Phase 1: Run round 0 -> triggers transient HTTP 503 retry -> succeeds & writes safetensors checkpoint
        m1 = _TinyAttentionLM()
        r1 = FrontierRLRunner(
            cfg, model=m1, apply_lora=False, rollout_fn=_http_rollout, update_epochs=1
        )
        res1 = r1.train_client_matters(
            tasks,
            rounds=1,
            output_dir=run_dir,
            checkpoint_every_round=True,
            vllm_sync_client=sync_client,
        )
        assert len(res1.rounds) == 1
        assert res1.rounds[0].vllm_synced_adapter == "beam-1.0-r0000"
        assert state["load_attempts"] == 2  # 1st attempt returned 503, 2nd succeeded!
        assert state["loaded_adapters"] == ["beam-1.0-r0000"]

        # Phase 2: Simulate process crash and resume from pickle-free safetensors up to round 3
        m2 = _TinyAttentionLM()
        with torch.no_grad():
            for p in m2.parameters():
                p.zero_()
        r2 = FrontierRLRunner(
            cfg, model=m2, apply_lora=False, rollout_fn=_http_rollout, update_epochs=1
        )
        res2 = r2.train_client_matters(
            tasks,
            rounds=3,
            output_dir=run_dir,
            resume_from=run_dir,
            checkpoint_every_round=True,
            vllm_sync_client=sync_client,
            max_policy_lag_rounds=1,
        )
        assert res2.resumed_from is not None
        assert len(res2.rounds) == 3
        assert [r.vllm_synced_adapter for r in res2.rounds] == [
            "beam-1.0-r0000",
            "beam-1.0-r0001",
            "beam-1.0-r0002",
        ]
        assert res2.rounds[2].dropped_stale_samples == 1
        assert res2.rounds[2].episodes == 2
        # Verify real HTTP rollout routing progressed base -> r0000 -> r0001
        assert state["served_models"][:3] == ["reflection/Beam-1.0-501B-A23B"] * 3
        assert state["served_models"][3:6] == ["beam-1.0-r0000"] * 3
        assert state["served_models"][6:9] == ["beam-1.0-r0001"] * 3
        assert state["unloaded_adapters"] == ["beam-1.0-r0000", "beam-1.0-r0001"]
        assert any(p.detach().abs().sum().item() > 0.0 for p in m2.parameters())
        # Verify Rust v0.3.0 ESS/KL health telemetry is captured on every round
        for rnd in res2.rounds:
            assert 0.0 <= rnd.ess_ratio <= 1.0001
            assert rnd.kl_k3 >= 0.0
            assert rnd.health_action in {
                "CONTINUE",
                "THROTTLE_ROLLOUTS",
                "SYNC_WEIGHTS_NOW",
                "ROLLBACK",
            }
    finally:
        server.shutdown()
        server.server_close()


def test_frontier_rl_rollout_health_guard_skips_poisoned_rollback_step(
    tmp_path: Path,
) -> None:
    """Verify Rust v0.3.0 health guard halts poisoned ROLLBACK updates before backward()."""
    bundle = compile_traces_to_bundle(
        [demo_production_traces()[0]], tmp_path / "guard_tasks"
    )
    tasks = load_client_matter_tasks(bundle.client_matters_path)
    cfg = FrontierRLConfig(
        model="beam-1.0",
        objective="dr_cispo",
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-2,
        rollout_group_size=2,
    )
    model = _TinyAttentionLM()
    before_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    def _poisoned_rollout(
        _model: Any,
        _tok: Any,
        _sb: ClientMatterSandbox,
        round_idx: int,
        rollout_idx: int,
    ) -> FrontierRolloutSample:
        # Extreme stale old_logprobs (-15.0) produce massive importance ratios -> ROLLBACK
        return FrontierRolloutSample(
            input_ids=[1, 2, 3, 4, 5, 6],
            response_mask=[0, 0, 1, 1, 1, 1],
            old_logprobs=[-15.0, -15.0, -15.0, -15.0, -15.0],
            deliverable_text="poisoned",
            reward=1.0 if rollout_idx == 0 else 0.0,
            policy_version=round_idx,
        )

    runner = FrontierRLRunner(
        cfg,
        model=model,
        apply_lora=False,
        rollout_fn=_poisoned_rollout,
        update_epochs=1,
    )
    res = runner.train_client_matters(
        tasks,
        rounds=1,
        output_dir=tmp_path / "guard_out",
        rollout_health_guard=True,
        health_max_kl=0.15,
        health_min_ess_ratio=0.25,
    )
    rnd = res.rounds[0]
    assert rnd.health_action == "ROLLBACK"
    assert rnd.skipped_unhealthy_steps == 1
    assert rnd.optimizer_steps == 0
    assert rnd.trained_tokens == 0
    assert rnd.health_reasons
    # Confirm zero parameter drift: poisoned batch never touched model weights!
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.detach(), before_params[name])
