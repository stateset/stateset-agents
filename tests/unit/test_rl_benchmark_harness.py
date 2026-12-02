"""Deterministic unit tests for stateset-agents benchmark-rl harness, CLI, and REST endpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from stateset_agents.evaluation.rl_benchmark import (
    RLBenchmarkConfig,
    run_rl_benchmark,
)


def test_rl_benchmark_module_avoids_eager_torch_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import stateset_agents.evaluation.rl_benchmark; "
            "sys.exit(1 if 'torch' in sys.modules else 0)",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_rl_benchmark_config_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        RLBenchmarkConfig(objectives=())
    with pytest.raises(ValueError, match="Unsupported RL objective"):
        RLBenchmarkConfig(objectives=("not_real",))
    with pytest.raises(ValueError, match="rounds"):
        RLBenchmarkConfig(rounds=0)
    with pytest.raises(ValueError, match="group_size"):
        RLBenchmarkConfig(group_size=1)
    with pytest.raises(ValueError, match="update_epochs"):
        RLBenchmarkConfig(update_epochs=0)
    with pytest.raises(ValueError, match="learning_rate"):
        RLBenchmarkConfig(learning_rate=0.0)


def test_rl_benchmark_determinism_stress_test_and_artifacts(tmp_path: Path) -> None:
    cfg = RLBenchmarkConfig(
        objectives=("dr_cispo", "gspo", "dapo", "grpo"),
        rounds=2,
        group_size=2,
        seed=42,
        include_poisoned_stress_test=True,
        include_rust_kernel_bench=True,
        rust_bench_repeats=1,
    )
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    sc_a = run_rl_benchmark(cfg, output_dir=out_a)
    sc_b = run_rl_benchmark(cfg, output_dir=out_b)

    assert sc_a.config_sha256 == sc_b.config_sha256
    assert sc_a.metrics_sha256 == sc_b.metrics_sha256
    assert len(sc_a.objectives) == 4
    assert sc_a.sandbox_summary["all_canaries_passed"] is True
    assert sc_a.sandbox_summary["length_penalty"] == 0.0

    # Poisoned stale-batch stress test proves guarded=0 drift while unguarded mutates weights
    assert sc_a.poisoned_guard_stress is not None
    assert sc_a.poisoned_guard_stress.weights_protected is True
    assert sc_a.poisoned_guard_stress.guarded_health_action == "ROLLBACK"
    assert sc_a.poisoned_guard_stress.guarded_parameter_l2_delta == 0.0
    assert sc_a.poisoned_guard_stress.unguarded_parameter_l2_delta > 0.0

    # Rust kernel benchmark embedded with all 18 kernels
    assert sc_a.rust_kernel_benchmark is not None
    assert len(sc_a.rust_kernel_benchmark["kernels"]) == 18

    # Written artifacts exist and parse cleanly
    assert sc_a.json_path is not None and Path(sc_a.json_path).is_file()
    assert sc_a.markdown_path is not None and Path(sc_a.markdown_path).is_file()
    loaded = json.loads(Path(sc_a.json_path).read_text(encoding="utf-8"))
    assert loaded["metrics_sha256"] == sc_a.metrics_sha256
    md = Path(sc_a.markdown_path).read_text(encoding="utf-8")
    assert "Head-to-Head RL Objective Stability" in md
    assert "Rust Off-Policy Health Guard Stress Test" in md
    assert "Native Accelerator Micro-Benchmark" in md


def test_benchmark_rl_cli_and_weight_studio_rest_endpoint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from stateset_agents.cli import app as cli_app
    from stateset_agents.core.trace_sandbox_compiler import demo_production_traces
    from stateset_agents.weight_studio.router import create_studio_app

    runner = CliRunner()

    # 1. CLI JSON mode with custom trace file
    trace_file = tmp_path / "custom.jsonl"
    trace_file.write_text(
        json.dumps(demo_production_traces()[0].to_dict()) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "cli_bench"
    r_json = runner.invoke(
        cli_app,
        [
            "benchmark-rl",
            "--objectives",
            "dr_cispo,gspo",
            "--rounds",
            "1",
            "--group-size",
            "2",
            "--traces",
            str(trace_file),
            "--output-dir",
            str(out_dir),
            "--no-rust-bench",
        ],
    )
    assert r_json.exit_code == 0, r_json.output
    data = json.loads(r_json.stdout)
    assert len(data["objectives"]) == 2
    assert data["sandbox_summary"]["compiled_count"] == 1
    assert (out_dir / "scorecard.md").is_file()

    # 2. CLI Markdown mode + fail-closed invalid objective
    r_md = runner.invoke(
        cli_app,
        [
            "benchmark-rl",
            "--objectives",
            "dr_cispo",
            "--rounds",
            "1",
            "--group-size",
            "2",
            "--no-stress-test",
            "--no-rust-bench",
            "--markdown",
        ],
    )
    assert r_md.exit_code == 0, r_md.output
    assert "# StateSet Agents" in r_md.stdout

    r_bad = runner.invoke(
        cli_app,
        ["benchmark-rl", "--objectives", "invalid_obj"],
    )
    assert r_bad.exit_code != 0

    # 3. Weight Studio REST GET/POST /api/weight-studio/rl/benchmark + HTML DOM
    studio_app = create_studio_app(tmp_path)
    client = TestClient(studio_app)

    r_html = client.get("/studio")
    assert r_html.status_code == 200
    for dom_id in (
        "btn-rl-benchmark",
        "rl-benchmark-drawer",
        "rl-benchmark-top",
        "rl-benchmark-scorecard",
    ):
        assert dom_id in r_html.text

    r_get_empty = client.get("/api/weight-studio/rl/benchmark")
    assert r_get_empty.status_code == 200
    assert r_get_empty.json() == {"available": False, "scorecard": None}

    r_rest = client.post(
        "/api/weight-studio/rl/benchmark",
        json={
            "objectives": ["dr_cispo", "grpo"],
            "rounds": 1,
            "group_size": 2,
            "include_rust_kernel_bench": False,
        },
    )
    assert r_rest.status_code == 200, r_rest.text
    rest_payload = r_rest.json()
    assert len(rest_payload["objectives"]) == 2
    assert "markdown" in rest_payload
    assert rest_payload["poisoned_guard_stress"]["weights_protected"] is True

    r_get_cached = client.get("/api/weight-studio/rl/benchmark")
    assert r_get_cached.status_code == 200
    cached = r_get_cached.json()
    assert cached["available"] is True
    assert cached["scorecard"]["metrics_sha256"] == rest_payload["metrics_sha256"]

    r_rest_bad = client.post(
        "/api/weight-studio/rl/benchmark",
        json={"objectives": ["does_not_exist"]},
    )
    assert r_rest_bad.status_code == 400

    # 4. Streamable HTTP MCP tools/call for studio_rl_benchmark
    r_mcp = client.post(
        "/api/weight-studio/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "studio_rl_benchmark",
                "arguments": {
                    "objectives": ["dr_cispo", "gspo"],
                    "rounds": 1,
                    "group_size": 2,
                    "include_rust_kernel_bench": False,
                },
            },
        },
    )
    assert r_mcp.status_code == 200, r_mcp.text
    mcp_body = r_mcp.json()
    assert "result" in mcp_body and not mcp_body["result"].get("isError")
    mcp_sc = json.loads(mcp_body["result"]["content"][0]["text"])
    assert len(mcp_sc["objectives"]) == 2
    assert mcp_sc["poisoned_guard_stress"]["weights_protected"] is True

    # 5. Stdio MCP tool parity (studio_rl_benchmark)
    from stateset_agents import mcp_server

    stdio_sc = mcp_server.studio_rl_benchmark(
        objectives=["dr_cispo", "dapo"],
        rounds=1,
        group_size=2,
        include_rust_kernel_bench=False,
    )
    assert isinstance(stdio_sc, dict)
    assert len(stdio_sc["objectives"]) == 2
    assert stdio_sc["poisoned_guard_stress"]["weights_protected"] is True
