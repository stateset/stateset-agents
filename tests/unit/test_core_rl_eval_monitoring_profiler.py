"""Deterministic offline unit tests for Rust rollout health guard, MCP parity,
utils.profiler, core.enhanced.{advanced_evaluation,advanced_rl_algorithms}, and
core.advanced_monitoring."""

from __future__ import annotations

import asyncio
import json
import math
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from stateset_agents.core import advanced_monitoring as adv_mon
from stateset_agents.core import rust_accelerator
from stateset_agents.core.enhanced import advanced_evaluation as adv_eval
from stateset_agents.core.trajectory import ConversationTurn
from stateset_agents.utils import profiler as prof_mod

# ---------------------------------------------------------------------------
# 1. Rust v0.3.0 Rollout Health Guard + Studio REST & MCP Parity
# ---------------------------------------------------------------------------


def test_assess_rollout_health_verdicts_and_mcp_parity(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents.mcp_server import (
        studio_assess_rollout_health,
        studio_rust_bench,
    )
    from stateset_agents.weight_studio.router import create_studio_app

    lp_base = np.full((2, 8), -1.0, dtype=np.float64)
    mask = np.ones((2, 8), dtype=np.float64)

    # Healthy on-policy batch -> CONTINUE
    v_ok = rust_accelerator.assess_rollout_health(
        lp_base, lp_base, mask, logp_ref=lp_base, policy_lag=0
    )
    assert v_ok["action"] == "CONTINUE"
    assert v_ok["status"] == "healthy"
    assert v_ok["ess_ratio"] == pytest.approx(1.0, abs=1e-6)

    # Elevated KL -> THROTTLE_ROLLOUTS
    v_kl = rust_accelerator.assess_rollout_health(
        lp_base,
        lp_base,
        mask,
        logp_ref=lp_base + 0.65,  # k3(0.65) ~ 0.265 > 0.15 and < 0.30
        max_kl=0.15,
    )
    assert v_kl["action"] == "THROTTLE_ROLLOUTS"
    assert v_kl["status"] == "warning"

    # High policy lag -> SYNC_WEIGHTS_NOW
    v_lag = rust_accelerator.assess_rollout_health(
        lp_base, lp_base, mask, policy_lag=4, max_policy_lag=2
    )
    assert v_lag["action"] == "SYNC_WEIGHTS_NOW"
    assert v_lag["status"] == "degraded"

    # Critical KL divergence -> ROLLBACK
    v_crit = rust_accelerator.assess_rollout_health(
        lp_base, lp_base, mask, logp_ref=lp_base + 1.5, max_kl=0.15
    )
    assert v_crit["action"] == "ROLLBACK"
    assert v_crit["status"] == "critical"

    # Ratio spike > 50 -> ROLLBACK
    lp_spike = lp_base.copy()
    lp_spike[0, 0] = 4.5  # diff = 5.5 -> exp(5.5) > 200
    v_spike = rust_accelerator.assess_rollout_health(lp_spike, lp_base, mask)
    assert v_spike["action"] == "ROLLBACK"

    # CISPO cap saturation -> SYNC_WEIGHTS_NOW
    lp_cap = lp_base.copy()
    lp_cap[0, :4] = 1.0  # diff=2.0 -> exp(2.0)~7.39 > 5.0 (25% > 15% cap threshold)
    v_cap = rust_accelerator.assess_rollout_health(lp_cap, lp_base, mask)
    assert v_cap["action"] == "SYNC_WEIGHTS_NOW"

    # High clip fraction (without CISPO/ESS trigger) -> THROTTLE_ROLLOUTS
    lp_clip = lp_base + 0.35  # exp(0.35)~1.42 > 1.28 clip_high, all uniform so ESS=1.0
    v_clip = rust_accelerator.assess_rollout_health(lp_clip, lp_base, mask)
    assert v_clip["action"] == "THROTTLE_ROLLOUTS"

    # Empty mask -> CONTINUE with no_active_tokens
    v_empty = rust_accelerator.assess_rollout_health(
        lp_base, lp_base, np.zeros_like(mask)
    )
    assert v_empty["action"] == "CONTINUE"
    assert "no_active_tokens" in v_empty["reasons"]

    # REST + Streamable HTTP MCP + Stdio MCP parity
    app = create_studio_app(tmp_path)
    client = TestClient(app)

    r_health = client.post(
        "/api/weight-studio/rl/rollout-health",
        json={
            "logp_cur": lp_base.tolist(),
            "logp_old": lp_base.tolist(),
            "mask": mask.tolist(),
            "logp_ref": lp_base.tolist(),
            "policy_lag": 0,
        },
    )
    assert r_health.status_code == 200, r_health.text
    assert r_health.json()["action"] == "CONTINUE"

    r_bad = client.post("/api/weight-studio/rl/rollout-health", json={})
    assert r_bad.status_code == 400

    for tool_name, arguments in (
        ("studio_rust_bench", {"repeats": 1}),
        (
            "studio_assess_rollout_health",
            {
                "logp_cur": lp_base.tolist(),
                "logp_old": lp_base.tolist(),
                "policy_lag": 3,
                "max_policy_lag": 2,
            },
        ),
    ):
        r_mcp = client.post(
            "/api/weight-studio/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            },
        )
        assert r_mcp.status_code == 200, r_mcp.text
        res_obj = json.loads(r_mcp.json()["result"]["content"][0]["text"])
        if tool_name == "studio_rust_bench":
            assert len(res_obj["kernels"]) == 26
        else:
            assert res_obj["action"] == "SYNC_WEIGHTS_NOW"

    stdio_bench = studio_rust_bench(repeats=1, workspace=str(tmp_path))
    assert len(stdio_bench["kernels"]) == 26
    stdio_health = studio_assess_rollout_health(
        lp_base.tolist(),
        lp_base.tolist(),
        mask=mask.tolist(),
        policy_lag=3,
        max_policy_lag=2,
        workspace=str(tmp_path),
    )
    assert stdio_health["action"] == "SYNC_WEIGHTS_NOW"


# ---------------------------------------------------------------------------
# 2. stateset_agents.utils.profiler
# ---------------------------------------------------------------------------


def test_profiler_decorators_report_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @prof_mod.profiled
    def _sync_work(x: int) -> int:
        return x * 2

    @prof_mod.profiled_async
    async def _async_work(x: int) -> int:
        return x + 3

    @prof_mod.timed
    def _timed_sync(x: int) -> int:
        return x + 1

    @prof_mod.timed_async
    async def _timed_async(x: int) -> int:
        return x + 5

    @prof_mod.monitored_and_profiled
    def _mon_sync(x: int) -> int:
        return x * 3

    @prof_mod.monitored_and_profiled_async
    async def _mon_async(x: int) -> int:
        return x * 4

    assert _sync_work(4) == 8
    assert asyncio.run(_async_work(4)) == 7
    assert _timed_sync(4) == 5
    assert asyncio.run(_timed_async(4)) == 9
    assert _mon_sync(3) == 9
    assert asyncio.run(_mon_async(3)) == 12

    # PerformanceReport error before start + CPU + mocked CUDA path
    rep_unstarted = prof_mod.PerformanceReport()
    with pytest.raises(ValueError, match="not started"):
        rep_unstarted.generate_report("op")

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: None,
        memory_allocated=lambda: 64 * 1024 * 1024,
        max_memory_allocated=lambda: 128 * 1024 * 1024,
    )
    monkeypatch.setattr(prof_mod, "_torch_cuda", lambda: fake_cuda)
    rep = prof_mod.create_performance_report("rollout")
    out = rep.generate_report("rollout")
    assert out["operation"] == "rollout"
    assert "memory" in out and "gpu_memory" in out
    assert out["gpu_memory"]["peak_mb"] == pytest.approx(128.0)

    # Async helper coroutines
    class _FakeAgent:
        def __init__(self, cfg: Any = None) -> None:
            self.cfg = cfg
            self.initialized = False

        async def initialize(self) -> None:
            self.initialized = True

        async def generate_response(self, messages: list[dict[str, str]]) -> str:
            return f"reply:{len(messages)}"

    class _FakeTrainer:
        async def train_step(self, agent: Any, env: Any) -> dict[str, float]:
            del agent, env
            return {"loss": 0.1}

    gen_res = asyncio.run(
        prof_mod.profile_agent_generation(_FakeAgent, {"m": "x"}, [{"role": "user"}])
    )
    assert gen_res == "reply:1"
    step_res = asyncio.run(
        prof_mod.profile_training_step(_FakeTrainer(), _FakeAgent(), object())
    )
    assert step_res == {"loss": 0.1}
    batch_res = asyncio.run(
        prof_mod.profile_inference_batch(
            _FakeAgent(), [[{"role": "user"}], [{"role": "user"}, {"role": "user"}]]
        )
    )
    assert batch_res == ["reply:1", "reply:2"]


# ---------------------------------------------------------------------------
# 3. stateset_agents.core.enhanced.advanced_evaluation
# ---------------------------------------------------------------------------


def test_advanced_evaluation_suite_comparator_monitor_and_reports(
    tmp_path: Path,
) -> None:
    class _StubAgent:
        def __init__(
            self, name: str, algorithm: str, *, reply: str, fail: bool = False
        ) -> None:
            self.name = name
            self.algorithm = algorithm
            self._reply = reply
            self._fail = fail

        async def generate_response(self, messages: list[dict[str, str]]) -> str:
            del messages
            if self._fail:
                raise RuntimeError("agent crashed")
            return self._reply

    good_agent = _StubAgent(
        "agent_good",
        "gspo",
        reply="Hello! Thank you for asking — Paris is the capital of France and I appreciate your question.",
    )
    weak_agent = _StubAgent("agent_weak", "ppo", reply="ok")
    broken_agent = _StubAgent("agent_err", "dpo", reply="", fail=True)

    evaluator = adv_eval.AdvancedEvaluator()
    # Keep test suite fast by running representative subset (greeting, factual, multi-turn)
    evaluator.test_suite.test_cases = [
        evaluator.test_suite.test_cases[0],
        evaluator.test_suite.test_cases[1],
        evaluator.test_suite.test_cases[8],
    ]

    # Partial config dict must not KeyError (regression check)
    cfg = adv_eval.create_evaluation_config(num_test_runs=1)
    assert cfg["comparative_analysis"] is True
    results = asyncio.run(
        evaluator.comprehensive_evaluation(
            [good_agent, weak_agent, broken_agent],
            environment=object(),  # type: ignore[arg-type]
            evaluation_config={"num_test_runs": 1},
        )
    )
    assert len(results) == 3
    assert results[0].metrics.response_quality >= results[1].metrics.response_quality
    assert results[1].comparative_analysis["ranking"][0]["algorithm"] == "gspo"
    assert any("Improve response quality" in rec for rec in results[1].recommendations)
    assert any("gspo" in rec for rec in results[1].recommendations)

    # Save non-empty and empty reports cleanly
    out_file = tmp_path / "eval_report.json"
    rep = evaluator.generate_evaluation_report(results, str(out_file))
    assert rep["summary"]["best_performing_agent"] == "agent_good"
    assert json.loads(out_file.read_text(encoding="utf-8"))["num_agents_evaluated"] == 3

    empty_file = tmp_path / "empty_report.json"
    empty_rep = evaluator.generate_evaluation_report([], str(empty_file))
    assert empty_rep["summary"]["best_performing_agent"] is None
    assert empty_rep["summary"]["average_response_quality"] == 0.0

    # ComparativeAnalyzer baseline & empty list
    comp = adv_eval.ComparativeAnalyzer()
    comp.add_baseline("base", adv_eval.EvaluationMetrics(response_quality=0.5))
    assert comp.compare_algorithms([]) == {}

    # ContinuousMonitor quick eval + alerts (slow + error)
    mon = adv_eval.ContinuousMonitor(monitoring_interval=1)
    q_ok = asyncio.run(mon._quick_evaluation(good_agent, object()))  # type: ignore[arg-type]
    assert q_ok["error"] is False
    q_err = asyncio.run(mon._quick_evaluation(broken_agent, object()))  # type: ignore[arg-type]
    assert q_err["error"] is True
    alerts = mon._check_alerts(
        {"response_time": 9.5, "error": True, "error_message": "boom"}
    )
    assert len(alerts) == 2
    asyncio.run(mon._handle_alerts(alerts))

    # quick_agent_comparison honors num_tests & handles empty agents cleanly
    cmp_res = asyncio.run(
        adv_eval.quick_agent_comparison(
            [good_agent, weak_agent], object(), num_tests=2  # type: ignore[arg-type]
        )
    )
    assert cmp_res["best_agent"] == "agent_good"
    assert not math.isnan(cmp_res["comparison"][0]["avg_response_time"])
    cmp_empty = asyncio.run(
        adv_eval.quick_agent_comparison([], object(), num_tests=1)  # type: ignore[arg-type]
    )
    assert cmp_empty["best_agent"] is None


# ---------------------------------------------------------------------------
# 4. stateset_agents.core.enhanced.advanced_rl_algorithms
# ---------------------------------------------------------------------------


def test_advanced_rl_algorithms_ppo_dpo_a2c_gspo_and_orchestrator() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from stateset_agents.core.enhanced import advanced_rl_algorithms as rl_mod

    # Helper contracts
    with pytest.raises(RuntimeError, match="tokenizer"):
        rl_mod._require_tokenizer(SimpleNamespace(tokenizer=None))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="model"):
        rl_mod._require_model(SimpleNamespace(model=None))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="Unsupported"):
        rl_mod._extract_step_result((1, 2))
    obs_turn = ConversationTurn(role="user", content="next")
    assert rl_mod._extract_step_result(("s1", obs_turn, 0.5, False))[2] == 0.5
    assert (
        rl_mod._extract_step_result(("s1", 0.75, True, {"observation_turn": obs_turn}))[
            1
        ]
        is obs_turn
    )

    class _TinyTokenizer:
        vocab_size = 16

        def __len__(self) -> int:
            return self.vocab_size

        def __call__(
            self, text: str, return_tensors: str | None = None, **_kw: Any
        ) -> Any:
            ids = [((ord(ch) % (self.vocab_size - 2)) + 1) for ch in (text or "a")[:8]]
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)

                class _Batch(dict):
                    def to(self, device: Any) -> _Batch:
                        return _Batch({k: v.to(device) for k, v in self.items()})

                return _Batch({"input_ids": t})
            return {"input_ids": ids}

        def decode(self, ids: list[int]) -> str:
            return f"tok_{ids[0]}"

    class _TinyLM(nn.Module):
        def __init__(self, vocab_size: int = 16, hidden: int = 768) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 32)
            self.to_hidden = nn.Linear(32, hidden)
            self.lm_head = nn.Linear(32, vocab_size)

        def forward(
            self, input_ids: Any, output_hidden_states: bool = False
        ) -> SimpleNamespace:
            h = self.emb(input_ids)
            logits = self.lm_head(h)
            hidden_states = (self.to_hidden(h),) if output_hidden_states else None
            return SimpleNamespace(logits=logits, hidden_states=hidden_states)

    class _StubEnv:
        def __init__(self, max_turns: int = 2) -> None:
            self.max_turns = max_turns
            self.t = 0

        async def reset(self) -> dict[str, int]:
            self.t = 0
            return {"turn": 0}

        async def step(
            self, state: Any, turn: ConversationTurn
        ) -> tuple[Any, Any, Any, Any]:
            del state, turn
            self.t += 1
            done = self.t >= self.max_turns
            return (
                {"turn": self.t},
                ConversationTurn(role="user", content="ok"),
                1.0,
                done,
            )

    agent = SimpleNamespace(tokenizer=_TinyTokenizer(), model=_TinyLM())

    # ActorCriticNetwork deterministic & stochastic action
    ac = rl_mod.ActorCriticNetwork(input_size=16, hidden_size=8, output_size=4)
    x = torch.zeros(1, 16)
    a_det, _ = ac.get_action(x, deterministic=True)
    a_sto, _ = ac.get_action(x, deterministic=False)
    assert 0 <= a_det < 4 and 0 <= a_sto < 4

    # PPO: empty train_step, 1-step (must NOT produce NaN!), and multi-step
    ppo = rl_mod.create_ppo_trainer(agent, ppo_epochs=1)  # type: ignore[arg-type]
    assert asyncio.run(ppo.train_step())["total_loss"] == 0.0
    traj_1 = asyncio.run(ppo.collect_trajectory(_StubEnv(max_turns=1), max_steps=1))  # type: ignore[arg-type]
    assert traj_1.total_reward == 1.0
    m_ppo_1 = asyncio.run(ppo.train_step())
    assert math.isfinite(m_ppo_1["total_loss"])

    # A2C: empty train_step + 1-step (must NOT produce NaN!) + multi-step
    a2c = rl_mod.create_a2c_trainer(agent, n_steps=2)  # type: ignore[arg-type]
    assert asyncio.run(a2c.train_step()) == {"loss": 0.0}
    asyncio.run(a2c.collect_experience(_StubEnv(max_turns=1), n_steps=1))  # type: ignore[arg-type]
    m_a2c_1 = asyncio.run(a2c.train_step())
    assert math.isfinite(m_a2c_1["total_loss"])

    # DPO train_step
    dpo = rl_mod.create_dpo_trainer(agent, learning_rate=1e-3, max_length=32)  # type: ignore[arg-type]
    m_dpo = asyncio.run(
        dpo.train_step([{"prompt": "hello", "chosen": "yes sure", "rejected": "no"}])
    )
    assert math.isfinite(m_dpo["dpo_loss"]) and m_dpo["dpo_loss"] > 0.0

    # Orchestrator selection & execution across PPO, DPO, A2C, GSPO
    orch = rl_mod.create_advanced_rl_orchestrator(agent)  # type: ignore[arg-type]
    assert orch.select_algorithm("preference_learning", {}) == "dpo"
    assert orch.select_algorithm("general", {"online_learning": True}) == "a2c"
    assert orch.select_algorithm("general", {}) == "ppo"

    asyncio.run(
        orch.train(
            _StubEnv(max_turns=2),  # type: ignore[arg-type]
            {"trajectories": []},
            task_type="general",
            num_episodes=1,
        )
    )
    asyncio.run(
        orch.train(
            _StubEnv(max_turns=1),  # type: ignore[arg-type]
            {
                "preference_pairs": [
                    {"prompt": "hi", "chosen": "good", "rejected": "bad"}
                ]
            },
            task_type="preference_learning",
            num_steps=1,
        )
    )
    asyncio.run(orch._train_a2c(a2c, _StubEnv(max_turns=2), num_episodes=1))  # type: ignore[arg-type]
    gspo_stub = rl_mod.create_gspo_trainer(agent)  # type: ignore[arg-type]
    assert "info" in asyncio.run(gspo_stub.train_step(_StubEnv()))  # type: ignore[arg-type]

    # Deprecated __getattr__ shim
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gcfg_cls = rl_mod.__getattr__("GSPOConfig")
        assert gcfg_cls is not None
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    with pytest.raises(AttributeError):
        rl_mod.__getattr__("NonExistentExportXYZ")


# ---------------------------------------------------------------------------
# 5. stateset_agents.core.advanced_monitoring
# ---------------------------------------------------------------------------


def test_advanced_monitoring_metrics_alerts_tracing_and_decorators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = adv_mon.AdvancedMonitoringService(
        enable_metrics=True, enable_alerts=True, enable_tracing=True
    )
    assert svc.metrics_collector is not None
    assert svc.alert_manager is not None
    assert svc.tracer is not None

    # Record metrics, custom collectors (ok + error), & system metrics
    svc.metrics_collector.add_custom_collector(lambda: {"queue_depth": 7.0})
    svc.metrics_collector.add_custom_collector(
        lambda: (_ for _ in ()).throw(RuntimeError("collector down"))
    )
    asyncio.run(svc.metrics_collector.collect_system_metrics())
    asyncio.run(svc.record_metric("grpo.latency", 10.0, {"env": "test"}))
    asyncio.run(svc.record_metric("grpo.latency", 20.0, {"env": "test"}))
    asyncio.run(svc.record_metric("grpo.latency", 30.0, {"env": "test"}))

    for agg in ("avg", "sum", "min", "max", "count", "median", "p95", "unknown"):
        agg_res = svc.metrics_collector.aggregate_metrics("grpo.latency", agg, 300)
        assert len(agg_res) == 1

    got = svc.metrics_collector.get_metrics(
        name_pattern="grpo.latency",
        time_range=(time.time() - 60.0, time.time() + 60.0),
    )
    assert len(got) == 1 and len(next(iter(got.values()))) == 3

    # Alert condition operators: >=, <=, >, <
    a_ge = adv_mon.Alert(
        id="lat_ge",
        name="Lat GE",
        condition="grpo.latency >= 20",
        severity=adv_mon.AlertSeverity.WARNING,
        threshold=20.0,
        duration=300.0,
    )
    a_le = adv_mon.Alert(
        id="lat_le",
        name="Lat LE",
        condition="grpo.latency <= 20",
        severity=adv_mon.AlertSeverity.INFO,
        threshold=20.0,
        duration=300.0,
    )
    a_gt = adv_mon.Alert(
        id="lat_gt",
        name="Lat GT",
        condition="grpo.latency > 15",
        severity=adv_mon.AlertSeverity.ERROR,
        threshold=15.0,
        duration=300.0,
    )
    a_lt = adv_mon.Alert(
        id="lat_lt",
        name="Lat LT",
        condition="grpo.latency < 25",
        severity=adv_mon.AlertSeverity.CRITICAL,
        threshold=25.0,
        duration=300.0,
    )
    a_bad = adv_mon.Alert(
        id="lat_bad",
        name="No op",
        condition="grpo.latency == 20",
        severity=adv_mon.AlertSeverity.INFO,
        threshold=20.0,
        duration=300.0,
    )
    assert asyncio.run(svc.alert_manager._evaluate_alert_condition(a_ge)) is True
    assert asyncio.run(svc.alert_manager._evaluate_alert_condition(a_le)) is True
    assert asyncio.run(svc.alert_manager._evaluate_alert_condition(a_gt)) is True
    assert asyncio.run(svc.alert_manager._evaluate_alert_condition(a_lt)) is True
    assert asyncio.run(svc.alert_manager._evaluate_alert_condition(a_bad)) is False

    # Request, training, error, tracing, health states (healthy/degraded/unhealthy) & dashboard
    svc.record_request("POST", "/v1/messages", 200, 0.12)
    svc.record_training_iteration("agent", "gspo", {"reward": 0.9, "loss": 0.1})
    svc.record_error("trainer", "ValueError", ValueError("bad"))

    async def _trace_check() -> None:
        async with svc.trace_operation("rollout_step", step=1) as span:
            assert span is not None

    asyncio.run(_trace_check())
    assert svc.get_health_summary()["status"] == "healthy"
    svc.alert_manager.active_alerts[a_ge.id] = a_ge
    assert svc.get_health_summary()["status"] == "degraded"
    svc.alert_manager.active_alerts[a_lt.id] = a_lt
    assert svc.get_health_summary()["status"] == "unhealthy"

    dash = svc.get_metrics_dashboard()
    assert "system" in dash and "grpo" in dash and len(dash["alerts"]) == 2
    assert len(svc.alert_manager.get_active_alerts()) == 2
    assert svc.alert_manager.get_alert_history(limit=10) == []

    # Global service + monitor_operation + sync & async decorators (with & without tracer)
    monkeypatch.setattr(adv_mon, "_monitoring_service", svc)
    assert adv_mon.get_monitoring_service() is svc

    with adv_mon.monitor_operation("unit_op", env="test"):
        pass
    with pytest.raises(ValueError, match="fail"):
        with adv_mon.monitor_operation("unit_fail"):
            raise ValueError("fail")

    @adv_mon.monitor_function("sync_mon")
    def _f_sync(x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x + 1

    @adv_mon.monitor_async_function("async_mon")
    async def _f_async(x: int) -> int:
        if x < 0:
            raise RuntimeError("neg")
        return x * 2

    assert _f_sync(5) == 6
    with pytest.raises(ValueError, match="neg"):
        _f_sync(-1)
    assert asyncio.run(_f_async(5)) == 10
    with pytest.raises(RuntimeError, match="neg"):
        asyncio.run(_f_async(-1))

    # Exercise no-tracer & disabled-metrics branches
    svc_bare = adv_mon.AdvancedMonitoringService(
        enable_metrics=False, enable_alerts=False, enable_tracing=False
    )
    assert svc_bare.get_metrics_dashboard() == {}
    monkeypatch.setattr(adv_mon, "_monitoring_service", svc_bare)
    assert asyncio.run(_f_async(3)) == 6
    with pytest.raises(RuntimeError, match="neg"):
        asyncio.run(_f_async(-1))

    # Mocked Prometheus metrics setup & Counter/Gauge/Histogram/Summary dispatch
    prom_ops: list[tuple[str, float]] = []

    class _FakePromChild:
        def inc(self, val: float = 1.0) -> None:
            prom_ops.append(("inc", val))

        def set(self, val: float) -> None:
            prom_ops.append(("set", val))

        def observe(self, val: float) -> None:
            prom_ops.append(("observe", val))

    class _FakePromMetric:
        def __init__(
            self, name: str, doc: str, labelnames: list[str], registry: Any = None
        ) -> None:
            del name, doc, registry
            self._labelnames = labelnames

        def labels(self, *vals: Any) -> _FakePromChild:
            del vals
            return _FakePromChild()

    monkeypatch.setattr(adv_mon, "PROMETHEUS_AVAILABLE", True)
    monkeypatch.setattr(adv_mon, "CollectorRegistry", lambda: object())
    monkeypatch.setattr(adv_mon, "Counter", _FakePromMetric)
    monkeypatch.setattr(adv_mon, "Gauge", _FakePromMetric)
    monkeypatch.setattr(adv_mon, "Histogram", _FakePromMetric)
    monkeypatch.setattr(adv_mon, "Summary", _FakePromMetric)
    mc_prom = adv_mon.MetricsCollector()
    mc_prom.record_metric(
        "grpo.requests.total", 1.0, {"method": "GET"}, adv_mon.MetricType.COUNTER
    )
    mc_prom.record_metric(
        "grpo.memory.usage", 512.0, {"component": "rl"}, adv_mon.MetricType.GAUGE
    )
    mc_prom.record_metric(
        "grpo.request.duration", 0.2, {"method": "GET"}, adv_mon.MetricType.HISTOGRAM
    )
    mc_prom.record_metric(
        "grpo.request.size", 1024.0, {"method": "GET"}, adv_mon.MetricType.SUMMARY
    )
    assert [op for op, _ in prom_ops] == ["inc", "set", "observe", "observe"]


# ---------------------------------------------------------------------------
# 6. stateset_agents.core.data_processing
# ---------------------------------------------------------------------------


def test_core_data_processing_loader_processor_splits_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stateset_agents.core import data_processing as dp

    loader = dp.DataLoader(
        max_examples=20, validation_split=0.2, stratify_by="task_type"
    )

    # Missing file -> fallback sample conversations
    fallback = loader.load_jsonl(tmp_path / "does_not_exist.jsonl")
    assert len(fallback) == 3

    # Validation edge cases
    assert loader.validate_conversation({"messages": []}) is False
    assert loader.validate_conversation({"messages": ["bad", "bad"]}) is False
    assert (
        loader.validate_conversation(
            {"messages": [{"role": "user"}, {"role": "assistant"}]}
        )
        is False
    )
    assert (
        loader.validate_conversation(
            {
                "messages": [
                    {"role": "tool", "content": "x"},
                    {"role": "assistant", "content": "y"},
                ]
            }
        )
        is False
    )

    # JSONL with blank lines, corrupt JSON, valid multi-turn & system messages
    jsonl = tmp_path / "convs.jsonl"
    convs = []
    prompts = [
        "What is the return window?",
        "Debug this python function error",
        "Write a creative story",
        "Please help me analyze sales",
        "Zzz unmatched tokens",
    ]
    for i in range(15):
        convs.append(
            json.dumps(
                {
                    "source": f"src_{i}",
                    "messages": [
                        {"role": "system", "content": "You are StateSet."},
                        {"role": "user", "content": prompts[i % len(prompts)]},
                        {"role": "assistant", "content": f"Answer {i}"},
                        {"role": "user", "content": "Follow-up question?"},
                        {"role": "assistant", "content": f"Follow-up answer {i}"},
                    ],
                }
            )
        )
    jsonl.write_text("\n" + "{bad json\n" + "\n".join(convs) + "\n", encoding="utf-8")
    loaded = loader.load_jsonl(jsonl)
    assert len(loaded) == 15

    # classify_task_type returns "general" when no keyword matches (bugfix check)
    assert loader.classify_task_type("zzz unmatched tokens", "") == "general"
    assert loader.classify_task_type("Debug this python error", "") == "coding"

    examples = loader.extract_examples(loaded, classify_task=True)
    assert len(examples) == 30
    assert any(ex.conversation_history for ex in examples)

    # Split with sklearn (stratified + non-stratified) and fallback without sklearn
    tr_s, ev_s = loader.split_train_eval(examples, eval_size=0.2, stratify=True)
    assert len(tr_s) + len(ev_s) == 30 and len(ev_s) == 6
    tr_r, ev_r = loader.split_train_eval(examples, eval_size=0.2, stratify=False)
    assert len(tr_r) + len(ev_r) == 30
    assert loader.split_train_eval(examples[:5], eval_size=0.2)[1] == []

    monkeypatch.setattr(dp, "train_test_split", None)
    tr_fb, ev_fb = loader.split_train_eval(examples, eval_size=0.2, stratify=True)
    assert len(tr_fb) + len(ev_fb) == 30
    tr_fb2, ev_fb2 = loader.split_train_eval(examples, eval_size=0.2, stratify=False)
    assert len(tr_fb2) + len(ev_fb2) == 30

    # DataProcessor with plain formatting and custom tokenizer chat template
    proc_plain = dp.DataProcessor()
    grpo_plain = proc_plain.prepare_for_grpo(examples[:2], include_expected=True)
    assert "Assistant:" in grpo_plain[0]["prompt"]
    assert "expected_response" in grpo_plain[0]

    fake_tok = SimpleNamespace(
        apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True: (
            "|".join(f"{m['role']}:{m['content']}" for m in msgs)
        )
    )
    tr_all, ev_all = dp.load_and_prepare_data(
        jsonl, max_examples=12, validation_split=0.25, tokenizer=fake_tok
    )
    assert len(tr_all) + len(ev_all) == 24
    assert "user:" in tr_all[0]["prompt"]
