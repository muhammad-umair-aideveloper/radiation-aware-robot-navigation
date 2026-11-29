"""Unified command-line interface for the radiation-aware robot navigation project."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Study metadata registry for CLI listing
STUDY_REGISTRY = [
    {
        "id": "S1",
        "question": "Does radiation weight lambda trade path length for absorbed dose?",
        "runner": "src/sweep_lambda.py",
        "runtime": "3.3h",
    },
    {
        "id": "S2",
        "question": "Do radiation-aware planning gains generalize to 10 procedural layouts?",
        "runner": "src/layout_study.py",
        "runtime": "1.3h",
    },
    {
        "id": "S3",
        "question": "How do prior radiation map perturbations degrade path safety?",
        "runner": "src/map_error_study.py",
        "runtime": "0.4s",
    },
    {
        "id": "S4",
        "question": "Does radiation-aware A* match exact Dijkstra DP optimality?",
        "runner": "src/optimality_gap.py",
        "runtime": "0.7s",
    },
    {
        "id": "S5",
        "question": "Can a map-free DQN agent navigate safely using LiDAR and Geiger sensing?",
        "runner": "src/train_sensor_agent.py",
        "runtime": "4.2h",
    },
    {
        "id": "S6",
        "question": "Do frame-stacking, curricula, or goal pools fix sensor DQN timeouts?",
        "runner": "src/evaluate_sensor.py",
        "runtime": "2.8h",
    },
    {
        "id": "S7",
        "question": "How do measurement pattern density and dwell affect offline field estimators?",
        "runner": "src/estimation_study.py",
        "runtime": "4.5s",
    },
    {
        "id": "S8",
        "question": "How does online measure-estimate-replan compare to offline estimation?",
        "runner": "src/online_study.py",
        "runtime": "14.2m",
    },
    {
        "id": "S9",
        "question": "How do larger sensor patterns and unexplored cell inflation affect regret?",
        "runner": "src/online_study2.py",
        "runtime": "22.5m",
    },
    {
        "id": "S10",
        "question": "Does physics-informed parametric fitting (OMP3) outperform kernel regression?",
        "runner": "src/param_study.py",
        "runtime": "1.7h",
    },
    {
        "id": "S11",
        "question": "How does wall shielding affect parametric fitting and oracle planning?",
        "runner": "src/shield_study.py",
        "runtime": "1.2h",
    },
    {
        "id": "S12",
        "question": "Does an initial exploratory survey tour reduce total navigation dose?",
        "runner": "src/s12_study.py",
        "runtime": "3.8h",
    },
    {
        "id": "S13",
        "question": "Does OMP3 superiority over kernel replicate across 20 fresh layouts?",
        "runner": "src/s13_study.py",
        "runtime": "4.1h",
    },
    {
        "id": "S14",
        "question": "Why does OMP3 lose in specific layouts under online replanning?",
        "runner": "src/s14_diagnostics.py",
        "runtime": "12.3s",
    },
]


def list_studies() -> int:
    """Print table of studies S1 to S14."""
    print("=" * 80)
    print(f"{'Study':<6} {'Runtime':<10} {'Runner Script':<28} {'Scientific Question'}")
    print("-" * 80)
    for study in STUDY_REGISTRY:
        print(
            f"{study['id']:<6} {study['runtime']:<10} {study['runner']:<28} {study['question']}"
        )
    print("=" * 80)
    return 0


def run_demo(fast: bool = True) -> int:
    """Execute the S13 online replanning demo."""
    cmd = [sys.executable, str(ROOT / "src" / "s13_demo.py")]
    if fast:
        cmd.append("--fast")
    res = subprocess.run(cmd)
    return res.returncode


def run_quality_gate() -> int:
    """Execute the repository quality gate checks."""
    ps_script = ROOT / "scripts" / "quality_gate.ps1"
    if sys.platform == "win32":
        cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)]
    else:
        cmd = ["pwsh", "-File", str(ps_script)]
    res = subprocess.run(cmd)
    return res.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radiation-nav",
        description="Radiation-Aware Robot Navigation Research Platform CLI",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Subcommand: list
    subparsers.add_parser("list", help="List all studies S1 to S14 with runners and runtimes")

    # Subcommand: demo
    demo_parser = subparsers.add_parser("demo", help="Run the online replanning interactive demo")
    demo_parser.add_argument(
        "--full", action="store_true", help="Run full demo instead of fast mode"
    )

    # Subcommand: quality-gate
    subparsers.add_parser("quality-gate", help="Run repository quality gate script")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "list":
        return list_studies()
    elif args.subcommand == "demo":
        return run_demo(fast=not args.full)
    elif args.subcommand == "quality-gate":
        return run_quality_gate()
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
