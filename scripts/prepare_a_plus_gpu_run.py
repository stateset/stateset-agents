#!/usr/bin/env python3
"""Prepare reproducible GPU launch bundles & preflight checklist for the A+ gate.

Generates auditable launch plans for flagship open-weight RL runs (e.g.,
``Qwen/Qwen3-8B`` DAPO and ``qwen4-35b-a3b`` Dr. CISPO) and reports local GPU,
Triton/Liger, and cloud-provider credential readiness without fabricating any
measured evidence.

Usage:
    python scripts/prepare_a_plus_gpu_run.py --output-dir outputs/a_plus_gpu_bundle --json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from stateset_agents.rl import (
    RLBlueprintConfig,
    build_cloud_launch_plan,
    liger_fused_linear_ce_available,
    triton_chunked_logprobs_available,
)
from stateset_agents.training.frontier_rl import (
    FrontierRLConfig,
    export_frontier_rl_launch_bundle,
)

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "RUNPOD_API_KEY",
    "RIVER_API_KEY",
    "MODAL_TOKEN_ID",
    "FIREWORKS_API_KEY",
    "HF_TOKEN",
    "WANDB_API_KEY",
)


def build_a_plus_readiness_bundle(
    output_dir: str | Path,
    *,
    cloud: str = "runpod",
    gpus: int = 4,
    gpu_type: str = "H100-80GB",
) -> dict[str, Any]:
    """Generate reproducible flagship + frontier launch bundles and readiness report."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    flagship_plan = build_cloud_launch_plan(
        RLBlueprintConfig(
            name="a-plus-flagship-qwen3-8b-dapo",
            model="Qwen/Qwen3-8B",
            algorithm="dapo",
            cloud=cloud,
            gpus=gpus,
            gpu_type=gpu_type,
            chunked_loss_chunk_size=256,
            dynamic_sampling=True,
            disaggregated_rollouts=True,
            online_hacking_guard=True,
        ),
        workspace_root=out,
    )
    flagship_plan_path = out / "flagship_qwen3_8b_plan.json"
    flagship_plan_path.write_text(
        json.dumps(flagship_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    qwen4_bundle = export_frontier_rl_launch_bundle(
        FrontierRLConfig(
            model="qwen4-35b-a3b",
            objective="dr_cispo",
            lora_rank=64,
            lora_alpha=128,
        ),
        out / "qwen4_35b_a3b_bundle",
        rounds=4,
        update_epochs=2,
    )

    env_status = {
        name: bool(os.environ.get(name, "").strip()) for name in REQUIRED_ENV_VARS
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "output_dir": str(out),
        "local_runtime": {
            "triton_cuda_available": bool(triton_chunked_logprobs_available()),
            "liger_cuda_available": bool(liger_fused_linear_ce_available()),
        },
        "provider_credentials_set": env_status,
        "bundles": {
            "flagship_qwen3_8b": {
                "plan_path": str(flagship_plan_path),
                "plan_sha256_prefix": flagship_plan["plan_sha256_prefix"],
                "vram_estimate": flagship_plan["vram_estimate"],
            },
            "frontier_qwen4_35b_a3b": qwen4_bundle,
        },
        "next_gpu_commands": [
            "make benchmark-flagship-run",
            "make benchmark-distributed-async-run",
            "make benchmark-agent-quality-run",
            "make benchmark-a-plus-gate",
        ],
    }
    (out / "readiness_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/a_plus_gpu_bundle"),
        help="Directory to write reproducible GPU launch bundles.",
    )
    parser.add_argument(
        "--cloud",
        choices=("local", "runpod", "modal", "k8s", "river", "colab"),
        default="runpod",
    )
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--gpu-type", default="H100-80GB")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = build_a_plus_readiness_bundle(
        args.output_dir,
        cloud=args.cloud,
        gpus=args.gpus,
        gpu_type=args.gpu_type,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Prepared A+ GPU readiness bundles in {report['output_dir']}")
        print(f"  Flagship plan: {report['bundles']['flagship_qwen3_8b']['plan_path']}")
        print(
            f"  Qwen4 bundle:  {report['bundles']['frontier_qwen4_35b_a3b']['launch_script_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
