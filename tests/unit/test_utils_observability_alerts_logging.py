"""Deterministic unit tests for stateset_agents.utils.{alerts,observability,logging,wandb_*}."""

from __future__ import annotations

import asyncio
import csv
import json
import smtplib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests

from stateset_agents.utils import alerts as alerts_mod
from stateset_agents.utils import logging as logging_mod
from stateset_agents.utils import observability as obs_mod

# ---------------------------------------------------------------------------
# stateset_agents.utils.alerts
# ---------------------------------------------------------------------------


class _FakeSMTP:
    sent_messages: list[Any] = []
    fail_on_send: bool = False

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.tls = False
        self.logged_in = False
        self.closed = False

    def starttls(self) -> None:
        self.tls = True

    def login(self, user: str, pwd: str) -> None:
        del user, pwd
        self.logged_in = True

    def send_message(self, msg: Any) -> None:
        if self.fail_on_send:
            raise smtplib.SMTPException("smtp down")
        self.sent_messages.append(msg)

    def quit(self) -> None:
        self.closed = True


class _DummyHandler(alerts_mod.NotificationHandler):
    def __init__(
        self,
        config: alerts_mod.NotificationConfig,
        *,
        succeed: bool = True,
        raise_err: bool = False,
    ) -> None:
        super().__init__(config)
        self.succeed = succeed
        self.raise_err = raise_err
        self.received: list[alerts_mod.Alert] = []

    async def send_notification(self, alert: alerts_mod.Alert) -> bool:
        self.received.append(alert)
        if self.raise_err:
            raise OSError("boom")
        return self.succeed


def test_alert_manager_lifecycle_silence_repeat_resolve_and_defaults() -> None:
    mgr = alerts_mod.AlertManager()
    for rule in alerts_mod.create_default_alert_rules():
        mgr.add_alert_rule(rule)
    assert len(mgr.alert_rules) == 7

    disabled_rule = alerts_mod.AlertRule(
        name="disabled_rule",
        condition=lambda _m: True,
        severity=alerts_mod.AlertSeverity.LOW,
        message="disabled",
        enabled=False,
    )
    broken_rule = alerts_mod.AlertRule(
        name="broken_rule",
        condition=lambda m: m["missing_key"] > 0,
        severity=alerts_mod.AlertSeverity.LOW,
        message="broken",
    )
    mgr.add_alert_rule(disabled_rule)
    mgr.add_alert_rule(broken_rule)
    mgr.remove_alert_rule("disabled_rule")
    mgr.add_alert_rule(disabled_rule)

    h_ok = _DummyHandler(
        alerts_mod.NotificationConfig(
            channel=alerts_mod.NotificationChannel.WEBHOOK,
            config={"url": "http://localhost:9999"},
            severity_filter=[
                alerts_mod.AlertSeverity.MEDIUM,
                alerts_mod.AlertSeverity.HIGH,
                alerts_mod.AlertSeverity.CRITICAL,
            ],
            label_filters={"category": "system"},
        )
    )
    h_fail = _DummyHandler(
        alerts_mod.NotificationConfig(
            channel=alerts_mod.NotificationChannel.SLACK,
            config={},
            enabled=True,
        ),
        succeed=False,
    )
    h_err = _DummyHandler(
        alerts_mod.NotificationConfig(
            channel=alerts_mod.NotificationChannel.EMAIL,
            config={},
            enabled=True,
        ),
        raise_err=True,
    )
    h_off = _DummyHandler(
        alerts_mod.NotificationConfig(
            channel=alerts_mod.NotificationChannel.DISCORD,
            config={},
            enabled=False,
        )
    )
    for h in (h_ok, h_fail, h_err, h_off):
        mgr.add_notification_handler(h)

    # Silence + unsilence + expired silence
    mgr.silence_rule("high_cpu_usage", duration_minutes=30)
    assert mgr.is_rule_silenced("high_cpu_usage") is True
    mgr.unsilence_rule("high_cpu_usage")
    assert mgr.is_rule_silenced("high_cpu_usage") is False
    mgr.silenced_rules["high_cpu_usage"] = datetime.now() - timedelta(minutes=1)
    assert mgr.is_rule_silenced("high_cpu_usage") is False

    # Trigger high_cpu_usage + high_memory_usage + system_overload + app alerts
    hot_metrics = {
        "system_metrics": {
            "cpu_usage": {"current": 98},
            "memory_usage": {"current": 97},
            "disk_usage": {"current": 95},
        },
        "application_metrics": {
            "error_count": 200,
            "average_response_time": 8.0,
            "average_reward_score": 0.1,
        },
    }
    asyncio.run(mgr.evaluate_rules(hot_metrics))
    active = mgr.get_active_alerts()
    assert len(active) == 7
    sample = active[0]
    assert sample.to_dict()["rule_name"] == sample.rule_name
    assert sample.age_minutes() >= 0.0
    assert mgr.get_alert_by_id(sample.id) is sample
    assert mgr.get_alert_by_id("nonexistent") is None
    assert len(mgr.get_alerts_by_severity(alerts_mod.AlertSeverity.CRITICAL)) == 1
    assert len(h_off.received) == 0

    # Repeat notification check
    sample.last_notification_at = datetime.now() - timedelta(minutes=120)
    asyncio.run(mgr.evaluate_rules(hot_metrics))
    assert sample.notification_count >= 2

    # Auto-resolve all alerts
    cool_metrics = {
        "system_metrics": {
            "cpu_usage": {"current": 10},
            "memory_usage": {"current": 20},
            "disk_usage": {"current": 30},
        },
        "application_metrics": {
            "error_count": 0,
            "average_response_time": 0.2,
            "average_reward_score": 0.95,
        },
    }
    asyncio.run(mgr.evaluate_rules(cool_metrics))
    assert mgr.get_active_alerts() == []
    # Resolved alert is still retrievable from history
    assert mgr.get_alert_by_id(sample.id) is not None

    stats = mgr.get_alert_statistics()
    assert stats["total_alerts_ever"] == 7
    assert stats["notifications_sent"] > 0
    assert stats["notifications_failed"] > 0
    exported = mgr.export_alert_config()
    assert len(exported["alert_rules"]) == 9
    assert len(exported["notification_handlers"]) == 4


def test_alert_notification_handlers_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    alert = alerts_mod.Alert(
        id="a1",
        rule_name="high_cpu",
        severity=alerts_mod.AlertSeverity.HIGH,
        message="CPU 95%",
        labels={"component": "trainer", "service": "rl"},
        status=alerts_mod.AlertStatus.FIRING,
    )

    # 1. Email handler (success, missing to_emails, SMTP error)
    _FakeSMTP.sent_messages = []
    _FakeSMTP.fail_on_send = False
    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP)
    email_h = alerts_mod.setup_email_notifications(
        "localhost", 587, "user", "secret", "from@x.com", ["to@x.com"]
    )
    assert asyncio.run(email_h.send_notification(alert)) is True
    assert len(_FakeSMTP.sent_messages) == 1

    _FakeSMTP.fail_on_send = True
    assert asyncio.run(email_h.send_notification(alert)) is False

    email_empty = alerts_mod.setup_email_notifications(
        "localhost", 587, "user", "secret", "from@x.com", []
    )
    assert asyncio.run(email_empty.send_notification(alert)) is False

    # 2. Slack handler (SDK missing, missing credentials, mocked WebClient)
    slack_h = alerts_mod.setup_slack_notifications("xoxb-fake", "#alerts")
    monkeypatch.setattr(alerts_mod, "HAS_SLACK", False)
    assert asyncio.run(slack_h.send_notification(alert)) is False

    class _FakeSlackSDK:
        class WebClient:
            def __init__(self, token: str) -> None:
                self.token = token

            def chat_postMessage(
                self, channel: str, attachments: list[dict[str, Any]]
            ) -> dict[str, Any]:
                assert channel == "#alerts"
                assert len(attachments) == 1
                return {"ok": True}

    monkeypatch.setattr(alerts_mod, "HAS_SLACK", True)
    monkeypatch.setattr(alerts_mod, "slack_sdk", _FakeSlackSDK, raising=False)
    assert asyncio.run(slack_h.send_notification(alert)) is True
    slack_bad = alerts_mod.setup_slack_notifications("", "")
    assert asyncio.run(slack_bad.send_notification(alert)) is False

    # 3. Webhook & PagerDuty handlers via mocked requests.post (HAS_AIOHTTP=False)
    monkeypatch.setattr(alerts_mod, "HAS_AIOHTTP", False)
    posted: list[tuple[str, dict[str, Any]]] = []

    def _fake_post(
        url: str, json: dict[str, Any], headers: dict[str, str], timeout: int
    ) -> Any:
        del headers, timeout
        posted.append((url, json))
        return type("Resp", (), {"status_code": 200})()

    monkeypatch.setattr(requests, "post", _fake_post)
    orig_headers = {"X-Custom": "1"}
    wh = alerts_mod.setup_webhook_notifications("https://hooks.example/a", orig_headers)
    assert asyncio.run(wh.send_notification(alert)) is True
    assert "Content-Type" not in orig_headers  # verify no in-place config mutation

    pd = alerts_mod.setup_pagerduty_notifications("rk-123")
    assert asyncio.run(pd.send_notification(alert)) is True
    assert len(posted) == 2

    assert (
        asyncio.run(alerts_mod.setup_webhook_notifications("").send_notification(alert))
        is False
    )
    assert (
        asyncio.run(
            alerts_mod.setup_pagerduty_notifications("").send_notification(alert)
        )
        is False
    )

    def _fail_post(*_a: Any, **_kw: Any) -> Any:
        raise requests.RequestException("network down")

    monkeypatch.setattr(requests, "post", _fail_post)
    assert asyncio.run(wh.send_notification(alert)) is False
    assert asyncio.run(pd.send_notification(alert)) is False

    # 4. Async aiohttp branch for Webhook & PagerDuty
    class _FakeAioResp:
        status = 202

        async def __aenter__(self) -> _FakeAioResp:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    class _FakeAioSession:
        async def __aenter__(self) -> _FakeAioSession:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
            del headers
            posted.append((url, json))
            return _FakeAioResp()

    fake_aiohttp = type("FakeAiohttp", (), {"ClientSession": _FakeAioSession})()
    monkeypatch.setattr(alerts_mod, "HAS_AIOHTTP", True)
    monkeypatch.setattr(alerts_mod, "aiohttp", fake_aiohttp, raising=False)
    assert asyncio.run(wh.send_notification(alert)) is True
    assert asyncio.run(pd.send_notification(alert)) is True
    assert len(posted) == 4


# ---------------------------------------------------------------------------
# stateset_agents.utils.observability
# ---------------------------------------------------------------------------


def test_observability_tracer_manager_and_decorators() -> None:
    obs = obs_mod.setup_observability(
        service_name="test_svc",
        enable_tracing=True,
        enable_metrics=True,
        enable_logging=True,
        trace_level=obs_mod.TraceLevel.DETAILED,
    )
    assert obs_mod.get_observability() is obs
    assert obs.tracer is not None

    # Nested spans + tags + logs + SpanContext + TraceData
    with obs.trace_api_request("POST", "/v1/messages", user_id="u1") as outer:
        ctx = obs.tracer.get_span_context()
        assert ctx is not None
        assert ctx.to_dict()["trace_id"] == outer.trace_id
        obs.tracer.add_span_tag(outer, "env", "test")
        obs.tracer.add_span_log(outer, "started request", step=1)
        with obs.trace_training_iteration(1, 8) as child:
            assert child.parent_span_id == outer.span_id
            with obs.trace_conversation("conv_1", user_id="u1"):
                with obs.trace_reward_computation("rubric", "conv_1"):
                    pass
    td = obs_mod.TraceData(trace_id=outer.trace_id, spans=[outer, child])
    assert td.to_dict()["duration_ms"] is not None

    # Error path + duplicate finish_span idempotency
    with pytest.raises(ValueError, match="bad"):
        with obs.tracer.trace("failing_op"):
            raise ValueError("bad")
    s_extra = obs.tracer.start_span("extra", parent_context=ctx)
    obs.tracer.finish_span(s_extra)
    obs.tracer.finish_span(s_extra)  # idempotent, active_spans never negative
    assert obs.tracer.metrics.active_spans == 0

    # Sync & async trace_function decorators
    @obs_mod.trace_function("decorated_sync", tags={"k": "v"})
    def _sync_fn(x: int) -> int:
        return x + 1

    @obs_mod.trace_function("decorated_async")
    async def _async_fn(x: int) -> int:
        if x < 0:
            raise RuntimeError("neg")
        return x * 2

    assert _sync_fn(5) == 6
    assert asyncio.run(_async_fn(4)) == 8
    with pytest.raises(RuntimeError, match="neg"):
        asyncio.run(_async_fn(-1))

    # Performance metrics + truncation (>1000) + summary
    for i in range(1005):
        obs.record_performance_metric("api_requests", "chat", float(i % 20))
    assert len(obs.performance_metrics["api_requests"]) == 1000
    assert obs.performance_metrics["api_requests"][0].to_dict()["operation"] == "chat"

    summary = obs.get_observability_summary()
    assert summary["service_name"] == "test_svc"
    assert summary["tracing"]["total_spans"] >= 8
    assert summary["tracing"]["error_spans"] == 2
    assert "api_requests" in summary["performance"]

    # Disabled tracing mode returns noop context managers cleanly
    obs_off = obs_mod.setup_observability(enable_tracing=False, enable_logging=False)
    with obs_off.trace_api_request("GET", "/health") as sp:
        assert sp is None
    with obs_off.trace_training_iteration(1, 4):
        pass
    with obs_off.trace_conversation("c"):
        pass
    with obs_off.trace_reward_computation("r", "c"):
        pass
    assert obs_off.get_trace_statistics() == {"tracing": "disabled"}
    assert _sync_fn(1) == 2
    assert asyncio.run(_async_fn(2)) == 4


# ---------------------------------------------------------------------------
# stateset_agents.utils.logging
# ---------------------------------------------------------------------------


def test_grpo_logger_structured_kwargs_perf_export_and_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise stdlib JSON & plain paths deterministically
    monkeypatch.setattr(logging_mod, "HAS_STRUCTLOG", False)
    log_file = tmp_path / "logs" / "app.log"
    glog = logging_mod.setup_logging(
        log_level="DEBUG",
        log_file=str(log_file),
        enable_json=True,
        enable_metrics=True,
        enable_tracing=False,
    )
    assert logging_mod.get_logger() is glog

    logging_mod.debug("dbg", extra_key="v")
    logging_mod.info("inf", component="trainer")
    logging_mod.warning("warn")
    logging_mod.error("err")
    logging_mod.critical("crit")
    try:
        raise ValueError("oops")
    except ValueError:
        logging_mod.exception("caught")

    glog.log_api_request(
        "POST", "/v1/messages", 200, 12.5, user_id="u1", request_id="r1"
    )
    glog.log_api_request("POST", "/v1/messages", 500, 42.0)
    glog.log_conversation_event(
        "turn", "conv_1", user_id="u1", message_length=55, quality_score=0.9
    )
    glog.log_training_event("step", 3, loss=0.4, reward=0.8)
    glog.log_security_event("failed_login", user_id="u1", ip_address="127.0.0.1")
    glog.log_security_event("token_issued", user_id="u1")

    # performance_log success & failure (previously crashed with TypeError!)
    with glog.performance_log("rollout_batch", batch_size=4) as op_id:
        assert op_id
    with pytest.raises(RuntimeError, match="fail_op"):
        with glog.performance_log("bad_op"):
            raise RuntimeError("fail_op")

    @logging_mod.log_performance("decorated_work", log_args=True, log_result=True)
    def _work(a: int, b: int = 2) -> int:
        return a + b

    assert _work(3, b=4) == 7

    metrics = glog.get_metrics()
    assert metrics["total_logs"] >= 14
    assert metrics["performance_summary"]["total_operations"] == 2
    assert len(metrics["recent_errors"]) >= 4

    # Export JSON + CSV + invalid format error
    json_out = tmp_path / "export.json"
    csv_out = tmp_path / "export.csv"
    glog.export_logs(str(json_out), format="json")
    glog.export_logs(str(csv_out), format="csv")
    assert (
        json.loads(json_out.read_text(encoding="utf-8"))["logger_name"]
        == "grpo_framework"
    )
    with open(csv_out, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["key", "value"] and len(rows) >= 5
    with pytest.raises(ValueError, match="json"):
        glog.export_logs(str(tmp_path / "x.xml"), format="xml")

    # Plain-text non-JSON logger branch
    plain_file = tmp_path / "plain.log"
    plain_log = logging_mod.GRPOLogger(
        "plain_test",
        log_level=logging_mod.LogLevel.INFO,
        log_file=str(plain_file),
        enable_console=False,
        enable_json=False,
    )
    plain_log.info("plain line")
    assert "plain line" in plain_file.read_text(encoding="utf-8")

    # Structlog severity-dispatch & reserved-key stripping branch
    struct_calls: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeBoundLogger:
        def info(self, msg: str, **kwargs: Any) -> None:
            struct_calls.append(("info", msg, kwargs))

        def error(self, msg: str, **kwargs: Any) -> None:
            struct_calls.append(("error", msg, kwargs))

    class _FakeStructlog:
        class stdlib:
            filter_by_level = object()
            add_logger_name = object()
            add_log_level = object()
            BoundLogger = _FakeBoundLogger

            class PositionalArgumentsFormatter:
                pass

            class LoggerFactory:
                pass

        class processors:
            StackInfoRenderer = staticmethod(lambda: object())
            format_exc_info = object()
            UnicodeDecoder = staticmethod(lambda: object())
            JSONRenderer = staticmethod(lambda: object())

            @staticmethod
            def TimeStamper(fmt: str = "iso") -> Any:
                return fmt

        configured_processors: list[Any] = []

        @classmethod
        def configure(cls, **kwargs: Any) -> None:
            cls.configured_processors = list(kwargs.get("processors", []))

        @staticmethod
        def get_logger(name: str) -> _FakeBoundLogger:
            del name
            return _FakeBoundLogger()

    monkeypatch.setattr(logging_mod, "HAS_STRUCTLOG", True)
    monkeypatch.setattr(logging_mod, "structlog", _FakeStructlog, raising=False)
    slog = logging_mod.GRPOLogger(
        "struct_test", enable_console=False, enable_json=True, enable_tracing=False
    )
    slog.error("boom", metadata={"level": "OVERRIDE", "extra_field": 42})
    assert struct_calls[-1][0] == "error"
    assert struct_calls[-1][2]["level"] == "ERROR"
    assert struct_calls[-1][2]["extra_field"] == 42

    # ObservabilityManager structlog trace-context processor branch
    monkeypatch.setattr(obs_mod, "HAS_STRUCTLOG", True)
    monkeypatch.setattr(obs_mod, "structlog", _FakeStructlog, raising=False)
    obs_struct = obs_mod.ObservabilityManager(
        service_name="struct_obs", enable_tracing=True, enable_logging=True
    )
    add_ctx_proc = _FakeStructlog.configured_processors[1]
    assert obs_struct.tracer is not None
    with obs_struct.tracer.trace("ctx_span") as sp:
        enriched = add_ctx_proc(None, None, {"event": "hello"})
        assert enriched["trace_id"] == sp.trace_id
        assert enriched["span_id"] == sp.span_id


# ---------------------------------------------------------------------------
# stateset_agents.utils.wandb_integration & stateset_agents.utils.wandb_logger
# ---------------------------------------------------------------------------


class _FakeAxis:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def plot(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.calls.append("plot")

    def hist(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.calls.append("hist")

    def set_title(self, title: str) -> None:
        self.calls.append(f"title:{title}")

    def set_xlabel(self, label: str) -> None:
        del label

    def set_ylabel(self, label: str) -> None:
        del label

    def set_yscale(self, scale: str) -> None:
        self.calls.append(f"yscale:{scale}")


class _FakeAxesGrid:
    def __init__(self) -> None:
        self.grid = [[_FakeAxis(), _FakeAxis()], [_FakeAxis(), _FakeAxis()]]

    def __getitem__(self, idx: tuple[int, int]) -> _FakeAxis:
        return self.grid[idx[0]][idx[1]]


class _FakePlotLib:
    def __init__(self, *, fail_subplots: bool = False) -> None:
        self.fail_subplots = fail_subplots
        self.closed_figs: list[Any] = []

    def subplots(self, rows: int, cols: int, figsize: tuple[int, int] = (8, 6)) -> Any:
        del rows, cols, figsize
        if self.fail_subplots:
            raise RuntimeError("plot failed")
        return ("fake_fig", _FakeAxesGrid())

    def tight_layout(self) -> None:
        return None

    def close(self, fig: Any) -> None:
        self.closed_figs.append(fig)


class _FakeWandBArtifact:
    def __init__(
        self, name: str, type: str, metadata: dict[str, Any] | None = None
    ) -> None:
        self.name = name
        self.type = type
        self.metadata = metadata or {}
        self.added_files: list[tuple[str, int]] = []

    def add_file(self, path: str) -> None:
        file_size = Path(path).stat().st_size
        self.added_files.append((path, file_size))


class _FakeWandBRun:
    def __init__(self, run_id: str = "run-123", name: str = "test-run") -> None:
        self.id = run_id
        self.name = name
        self.summary: dict[str, Any] = {}
        self.logged: list[tuple[dict[str, Any], int | None]] = []
        self.code_logged: list[str] = []
        self.finished = False
        self.fail_log_code = False

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        self.logged.append((data, step))

    def log_code(self, root: str, include_fn: Any = None) -> None:
        if self.fail_log_code:
            raise RuntimeError("log_code failed")
        assert include_fn is None or include_fn("a.py") is True
        self.code_logged.append(root)

    def finish(self) -> None:
        self.finished = True


class _FakeWandBModule:
    class errors:
        class Error(Exception):
            pass

        class CommError(Exception):
            pass

        class UsageError(Exception):
            pass

    def __init__(self) -> None:
        self.init_calls: list[dict[str, Any]] = []
        self.logged: list[tuple[dict[str, Any], int | None, bool | None]] = []
        self.watched: list[Any] = []
        self.artifacts: list[_FakeWandBArtifact] = []
        self.finished = False
        self.fail_init = False
        self.run: _FakeWandBRun | None = None

    def init(self, **kwargs: Any) -> _FakeWandBRun:
        if self.fail_init:
            raise RuntimeError("init boom")
        self.init_calls.append(kwargs)
        self.run = _FakeWandBRun(name=kwargs.get("name") or "fake-run")
        return self.run

    def watch(self, model: Any, **kwargs: Any) -> None:
        self.watched.append((model, kwargs))

    def log(
        self,
        data: dict[str, Any],
        step: int | None = None,
        commit: bool | None = None,
    ) -> None:
        self.logged.append((data, step, commit))

    def Table(self, columns: list[str], data: list[list[Any]]) -> dict[str, Any]:
        return {"columns": columns, "data": data}

    def Histogram(self, values: list[float]) -> dict[str, Any]:
        return {"histogram": list(values)}

    def Image(self, fig: Any) -> dict[str, Any]:
        return {"image": fig}

    def Artifact(
        self, name: str, type: str, metadata: dict[str, Any] | None = None
    ) -> _FakeWandBArtifact:
        return _FakeWandBArtifact(name=name, type=type, metadata=metadata)

    def log_artifact(self, artifact: _FakeWandBArtifact) -> None:
        self.artifacts.append(artifact)

    def finish(self) -> None:
        self.finished = True


class _FakeScalar:
    def __init__(self, val: float) -> None:
        self._val = val

    def item(self) -> float:
        return self._val


class _FakeTensor:
    def __init__(self, val: float, count: int = 4) -> None:
        self._val = val
        self._count = count

    def detach(self) -> _FakeTensor:
        return self

    def mean(self) -> _FakeScalar:
        return _FakeScalar(self._val)

    def std(self) -> _FakeScalar:
        return _FakeScalar(0.1)

    def norm(self) -> _FakeScalar:
        return _FakeScalar(1.0)


class _FakeParam:
    def __init__(self, val: float, requires_grad: bool = True) -> None:
        self.requires_grad = requires_grad
        self.data = _FakeTensor(val)
        self.grad: _FakeTensor | None = _FakeTensor(0.05) if requires_grad else None

    def numel(self) -> int:
        return 8


class _FakeModel:
    def __init__(self) -> None:
        self._params = [
            ("layer.weight", _FakeParam(0.5, True)),
            ("layer.frozen", _FakeParam(0.1, False)),
        ]

    def parameters(self) -> list[_FakeParam]:
        return [p for _, p in self._params]

    def named_parameters(self) -> list[tuple[str, _FakeParam]]:
        return list(self._params)


def test_wandb_integration_and_monitoring_offline_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stateset_agents.core.reward import RewardResult
    from stateset_agents.core.trajectory import Trajectory
    from stateset_agents.utils import wandb_integration as wb_mod

    # Missing-deps ImportError guard
    monkeypatch.setattr(wb_mod, "WANDB_INSTALLED", False)
    with pytest.raises(ImportError, match="wandb"):
        wb_mod.WandBIntegration(wb_mod.create_wandb_config("proj"))

    fake_wb = _FakeWandBModule()
    fake_plt = _FakePlotLib()
    monkeypatch.setattr(wb_mod, "WANDB_INSTALLED", True)
    monkeypatch.setattr(wb_mod, "MATPLOTLIB_INSTALLED", True)
    monkeypatch.setattr(wb_mod, "SEABORN_INSTALLED", True)
    monkeypatch.setattr(wb_mod, "wandb", fake_wb)
    monkeypatch.setattr(wb_mod, "plt", fake_plt)
    monkeypatch.setattr(wb_mod, "sns", object())
    monkeypatch.setattr(wb_mod, "TORCH_AVAILABLE", True)
    wb_mod._register_wandb_exceptions()
    assert _FakeWandBModule.errors.CommError in wb_mod.WANDB_EXCEPTIONS

    cfg = wb_mod.create_wandb_config(
        "stateset-test",
        name="unit-run",
        tags=["rl"],
        offline_mode=True,
        log_frequency=1,
        plot_frequency=1,
    )
    train_cfg = type("TC", (), {"to_dict": lambda self: {"lr": 1e-4}})()
    integ = wb_mod.WandBIntegration(cfg, training_config=train_cfg)

    # Pre-init no-ops
    integ.log_step({"x": 1.0})
    assert integ.create_summary_report() == {}

    model = _FakeModel()
    integ.initialize(model=model, extra_opt="ok")
    integ.initialize(model=model)  # already initialized -> early return
    assert integ.is_initialized is True
    assert len(fake_wb.watched) == 1
    assert fake_wb.run is not None and len(fake_wb.run.code_logged) == 1

    # Empty trajectories guard does not crash
    integ.log_trajectories([], [], step=1)

    trajs = [
        Trajectory(
            prompt="How do I return an order?",
            response="Provide your order ID.",
            reward=0.9,
            turns=[
                {"role": "user", "content": "How do I return an order?"},
                {"role": "assistant", "content": "Provide your order ID."},
            ],
        )
        for _ in range(3)
    ]
    rewards = [
        RewardResult(
            score=0.5 + 0.02 * i, breakdown={"helpfulness": 0.8, "safety": 1.0}
        )
        for i in range(25)
    ]
    integ.log_trajectories(trajs, rewards[:3], step=1)
    integ.log_reward_analysis(rewards, step=2)
    integ.log_training_metrics(loss=0.45, learning_rate=1e-4, gradient_norm=0.7, step=3)
    integ.log_training_metrics(loss=0.30, learning_rate=8e-5, gradient_norm=0.5, step=4)
    integ.log_model_metrics(model, step=4)
    integ.log_system_metrics(gpu_memory=0.4, cpu_usage=22.5, step=4)
    assert len(fake_plt.closed_figs) >= 3

    # Save artifact (pickle fallback): flushed non-empty AND temp file cleaned up
    integ.save_model_artifact(
        {"weights": [1, 2, 3]}, name="policy-v1", metadata={"step": 4}
    )
    assert len(fake_wb.artifacts) == 1
    saved_path, saved_size = fake_wb.artifacts[0].added_files[0]
    assert saved_size > 0
    assert not Path(saved_path).exists()

    # Plot failure & log_code failure error paths handled gracefully
    fake_plt.fail_subplots = True
    integ._create_trajectory_plots()
    integ._create_reward_plots()
    integ._create_loss_plots()
    fake_wb.run.fail_log_code = True
    integ._log_code()

    # WandBMonitoringService adapter
    svc = wb_mod.WandBMonitoringService(integ)
    asyncio.run(svc.log_metric("latency_ms", 12.3))
    asyncio.run(svc.log_event("checkpoint_saved", {"step": 4}))
    asyncio.run(svc.log_error(ValueError("bad input"), context={"step": 4}))

    summary = integ.create_summary_report()
    assert summary["run_id"] == "run-123"
    assert summary["trajectories_logged"] == 3
    assert summary["rewards_logged"] == 25
    assert summary["losses_logged"] == 2

    integ.finish()
    assert integ.is_initialized is False
    assert fake_wb.finished is True


def test_wandb_logger_full_lifecycle_offline_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from stateset_agents.core.agent_config import AgentConfig
    from stateset_agents.core.trajectory import (
        ConversationTurn,
        MultiTurnTrajectory,
        Trajectory,
        TrajectoryGroup,
    )
    from stateset_agents.utils import wandb_integration as wb_mod
    from stateset_agents.utils import wandb_logger as wl_mod

    fake_wb = _FakeWandBModule()
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wb_mod, "WANDB_INSTALLED", True)
    monkeypatch.setattr(wb_mod, "_load_wandb", lambda: True)
    monkeypatch.setattr(wb_mod, "wandb", fake_wb)

    wlog = wl_mod.init_wandb(project="proj-test", entity="ent", enabled=True)
    assert wlog.enabled is True

    class _CfgObj:
        def __init__(self) -> None:
            self.alpha = 0.2
            self._private = "skip"

    wlog.init_run(
        config={"obj": _CfgObj(), "fn": lambda x: x, "lr": 1e-4},
        name="run-a",
        tags=["unit"],
        notes="smoke",
        group="g1",
    )
    assert wlog.run is not None

    wlog.log_metrics(
        {"loss": np.float32(0.5), "acc": _FakeScalar(0.9), "tag": "ok"},
        step=1,
        prefix="grp",
    )
    wlog.log_agent_config(
        AgentConfig(
            model_name="qwen-test",
            system_prompt="be helpful",
            use_peft=True,
            peft_config={"r": 8, "lora_alpha": 16},
        )
    )

    mt1 = MultiTurnTrajectory(
        turns=[
            ConversationTurn(role="user", content="Hi"),
            ConversationTurn(role="assistant", content="Hello!"),
        ],
        total_reward=0.8,
    )
    mt2 = MultiTurnTrajectory(
        turns=[
            ConversationTurn(role="user", content="Help"),
            ConversationTurn(role="assistant", content="Sure."),
        ],
        total_reward=0.4,
    )
    grp1 = TrajectoryGroup(group_id="g1", trajectories=[mt1, mt2])
    grp2 = type(
        "SimpleGroup",
        (),
        {"trajectories": [Trajectory(prompt="p", response="r", reward=0.6)]},
    )()

    wlog.log_training_step(
        losses={"policy_loss": 0.25},
        learning_rate=1e-4,
        step=2,
        trajectory_groups=[grp1, grp2],
    )
    wlog.log_evaluation(eval_metrics={"score": 0.85}, step=2, trajectories=[mt1, mt2])
    wlog.log_model_checkpoint(
        "/tmp/ckpt-2", step=2, metrics={"val_loss": 0.2}, is_best=True
    )
    wlog.log_conversation_examples([mt1, mt2], step=2, num_examples=1)
    wlog.log_reward_distribution([0.4, 0.8, 0.9], step=2)
    wlog.log_system_metrics()
    wlog.finish_run(summary={"final_score": 0.85})

    assert fake_wb.run is not None
    assert fake_wb.run.finished is True
    assert "training_duration_seconds" in fake_wb.run.summary
    assert fake_wb.run.summary["final_score"] == 0.85

    # Error & disabled branches
    fake_wb.fail_init = True
    wlog_fail = wl_mod.WandBLogger(project="proj-fail", enabled=True)
    wlog_fail.init_run({"lr": 1e-3})
    assert wlog_fail.enabled is False

    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    wlog_nokey = wl_mod.WandBLogger(project="proj-nokey", enabled=True)
    assert wlog_nokey.enabled is False
    wlog_nokey.log_metrics({"x": 1})
    wlog_nokey.finish_run()
