"""Tests for consistency of study registry S1 through S14 across repository artifacts.

Verifies that every study S1 to S14 has:
1. A pre-declared plan section in EXPERIMENTS.md
2. A runner or dedicated script in src/
3. A result or summary file in results/
4. A documentation section in docs/ or TECHNICAL_REPORT.md
5. An entry in TECHNICAL_REPORT.md
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Mapping of S1-S14 studies to their artifacts across the repo
EXPECTED_STUDIES: dict[str, dict[str, str]] = {
    "S1": {
        "experiments_heading": r"## Radiation Weight Sweep Plan",
        "runner": "src/sweep_lambda.py",
        "result": "results/sweep_summary.json",
        "report_heading": r"### S1: Radiation Weight and Classical/RL Benchmark",
    },
    "S2": {
        "experiments_heading": r"## Multi-Layout Generalization Study \(L1\)",
        "runner": "src/layout_study.py",
        "result": "results/layout_study.json",
        "report_heading": r"### S2: Multi-Layout Generalization",
    },
    "S3": {
        "experiments_heading": r"## Map-Error Robustness Study \(L2\)",
        "runner": "src/map_error_study.py",
        "result": "results/map_error_study.json",
        "report_heading": r"### S3: Map-Error Robustness",
    },
    "S4": {
        "experiments_heading": r"validate planner optimality against an exact dynamic programming \(Dijkstra\) solver",
        "runner": "src/optimality_gap.py",
        "result": "results/optimality_gap.json",
        "report_heading": r"### S4: Exact Optimality Gap",
    },
    "S5": {
        "experiments_heading": r"## S5: Sensor-Based Agent Study",
        "runner": "src/train_sensor_agent.py",
        "result": "results/sensor_eval.json",
        "report_heading": r"### S5: Sensor-Based DQN",
    },
    "S6": {
        "experiments_heading": r"## S6: Improving the Sensor Agent",
        "runner": "src/evaluate_sensor.py",
        "result": "results/sensor_s6_final.json",
        "report_heading": r"### S6: Sensor-Agent Improvements",
    },
    "S7": {
        "experiments_heading": r"## S7: measure, estimate, plan",
        "runner": "src/estimation_study.py",
        "result": "results/estimation_summary.json",
        "report_heading": r"### S7: Offline Measure-Estimate-Plan",
    },
    "S8": {
        "experiments_heading": r"## S8: online measure, estimate, replan",
        "runner": "src/online_study.py",
        "result": "results/online_summary.json",
        "report_heading": r"### S8: Online Measure-Estimate-Replan",
    },
    "S9": {
        "experiments_heading": r"## S9: controls, sensor range and unexplored cells",
        "runner": "src/online_study2.py",
        "result": "results/online2_summary.json",
        "report_heading": r"### S9: Sensor Range and Unexplored-Cell Inflation",
    },
    "S10": {
        "experiments_heading": r"## S10: physics-informed field estimator",
        "runner": "src/param_study.py",
        "result": "results/param_summary.json",
        "report_heading": r"### S10: Parametric Field Estimation",
    },
    "S11": {
        "experiments_heading": r"## S11: wall shielding",
        "runner": "src/shield_study.py",
        "result": "results/shield_summary.json",
        "report_heading": r"### S11: Wall Shielding",
    },
    "S12": {
        "experiments_heading": r"## S12: is a survey worth its dose\?",
        "runner": "src/s12_study.py",
        "result": "results/s12_summary.json",
        "report_heading": r"### S12: Survey Dose",
    },
    "S13": {
        "experiments_heading": r"## S13: fresh-layout replication of online estimation",
        "runner": "src/s13_study.py",
        "result": "results/s13_summary.json",
        "report_heading": r"### S13: Fresh-Layout Online Replication",
    },
    "S14": {
        "experiments_heading": r"## S14: exploratory failure analysis of online estimation",
        "runner": "src/s14_diagnostics.py",
        "result": "results/s14_analysis.json",
        "report_heading": r"### S14: Exploratory Failure Analysis of Online Estimation",
    },
}


def test_study_consistency_experiments_plans() -> None:
    experiments_text = (ROOT / "EXPERIMENTS.md").read_text(encoding="utf-8")
    for study_id, meta in EXPECTED_STUDIES.items():
        pattern = meta["experiments_heading"]
        assert re.search(str(pattern), experiments_text), (
            f"Study {study_id} missing pre-declared plan pattern '{pattern}' in EXPERIMENTS.md"
        )


def test_study_consistency_runners() -> None:
    for study_id, meta in EXPECTED_STUDIES.items():
        runner_path = ROOT / str(meta["runner"])
        assert runner_path.is_file(), (
            f"Study {study_id} runner script does not exist: {meta['runner']}"
        )


def test_study_consistency_results() -> None:
    for study_id, meta in EXPECTED_STUDIES.items():
        result_path = ROOT / str(meta["result"])
        assert result_path.exists(), (
            f"Study {study_id} result artifact does not exist: {meta['result']}"
        )


def test_study_consistency_technical_report() -> None:
    report_text = (ROOT / "TECHNICAL_REPORT.md").read_text(encoding="utf-8")
    for study_id, meta in EXPECTED_STUDIES.items():
        pattern = meta["report_heading"]
        assert re.search(str(pattern), report_text), (
            f"Study {study_id} missing technical report heading pattern '{pattern}'"
        )


def test_study_coverage_all_14_studies() -> None:
    assert len(EXPECTED_STUDIES) == 14
    for i in range(1, 15):
        assert f"S{i}" in EXPECTED_STUDIES
