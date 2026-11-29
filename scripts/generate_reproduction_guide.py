"""Generate reproduction guide for studies S1 through S14 from repository artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_PATH = ROOT / "REPRODUCTION.md"

STUDIES = [
    {
        "id": "S1",
        "name": "Radiation Weight Sweep (Classical and Tabular RL)",
        "command": "python src/sweep_lambda.py",
        "expected_files": [
            "results/sweep_astar.json",
            "results/sweep_q/",
            "results/sweep_sarsa/",
            "results/sweep_summary.json",
            "results/sweep_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/sweep_summary.json",
    },
    {
        "id": "S2",
        "name": "Multi-Layout Generalization (L1)",
        "command": "python src/layout_study.py",
        "expected_files": [
            "results/layout_astar.json",
            "results/layout_q/",
            "results/layout_study.json",
            "results/layout_study.md",
        ],
        "long_run": True,
        "runtime_file": "results/layout_study.json",
    },
    {
        "id": "S3",
        "name": "Map-Error Robustness (L2)",
        "command": "python src/map_error_study.py",
        "expected_files": [
            "results/map_error_study.json",
            "results/map_error_study.md",
        ],
        "long_run": False,
        "runtime_file": "results/map_error_study.json",
    },
    {
        "id": "S4",
        "name": "Exact DP Optimality Gap",
        "command": "python src/optimality_gap.py",
        "expected_files": [
            "results/optimality_gap.json",
            "results/optimality_gap.md",
        ],
        "long_run": False,
        "runtime_file": "results/optimality_gap.json",
    },
    {
        "id": "S5",
        "name": "Sensor-Based Agent Benchmark (DQN)",
        "command": "python src/train_sensor_agent.py; python src/evaluate_sensor.py",
        "expected_files": [
            "results/sensor_runs/",
            "results/sensor_eval.json",
            "results/sensor_eval.md",
        ],
        "long_run": True,
        "runtime_file": "results/sensor_eval.json",
    },
    {
        "id": "S6",
        "name": "Improving the Sensor Agent",
        "command": "python src/diagnose_sensor.py; python src/train_sensor_agent.py",
        "expected_files": [
            "results/sensor_diagnosis.json",
            "results/sensor_s6_selection.json",
            "results/sensor_s6_final.json",
        ],
        "long_run": True,
        "runtime_file": "results/sensor_s6_final.json",
    },
    {
        "id": "S7",
        "name": "Offline Measure-Estimate-Plan",
        "command": "python src/estimation_study.py",
        "expected_files": [
            "results/estimation/",
            "results/estimation_summary.json",
            "results/estimation_summary.md",
        ],
        "long_run": False,
        "runtime_file": "results/estimation_summary.json",
    },
    {
        "id": "S8",
        "name": "Online Measure-Estimate-Replan",
        "command": "python src/online_study.py",
        "expected_files": [
            "results/online/",
            "results/online_summary.json",
            "results/online_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/online_summary.json",
    },
    {
        "id": "S9",
        "name": "Controls, Sensor Range, and Unexplored Cells",
        "command": "python src/online_study2.py",
        "expected_files": [
            "results/online2/",
            "results/online2_summary.json",
            "results/online2_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/online2_summary.json",
    },
    {
        "id": "S10",
        "name": "Physics-Informed Field Estimator (OMP3)",
        "command": "python src/param_study.py",
        "expected_files": [
            "results/param/",
            "results/param_summary.json",
            "results/param_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/param_summary.json",
    },
    {
        "id": "S11",
        "name": "Wall Shielding",
        "command": "python src/shield_study.py",
        "expected_files": [
            "results/shield/",
            "results/shield_summary.json",
            "results/shield_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/shield_summary.json",
    },
    {
        "id": "S12",
        "name": "Survey Exploration Study",
        "command": "python src/s12_study.py",
        "expected_files": [
            "results/s12/",
            "results/s12_summary.json",
            "results/s12_summary.md",
        ],
        "long_run": True,
        "runtime_file": "results/s12_summary.json",
    },
    {
        "id": "S13",
        "name": "Fresh-Layout Replication of Online Estimation",
        "command": "python src/s13_study.py",
        "expected_files": [
            "results/s13/",
            "results/s13_summary.json",
            "results/s13_summary.md",
            "results/s13_layouts.json",
        ],
        "long_run": True,
        "runtime_file": "results/s13_summary.json",
    },
    {
        "id": "S14",
        "name": "Exploratory Failure Analysis of Online Estimation",
        "command": "python src/s14_diagnostics.py; python src/s14_analysis.py; python src/plot_s14.py",
        "expected_files": [
            "results/s14/",
            "results/s14_features.json",
            "results/s14_features.md",
            "results/s14_analysis.json",
            "results/s14_analysis.md",
        ],
        "long_run": False,
        "runtime_file": "results/s14_analysis.json",
    },
]


def get_recorded_runtime(path_str: str) -> str:
    path = ROOT / path_str
    if not path.exists():
        return "not recorded"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            sec = data.get("elapsed_seconds")
            if sec is not None:
                return f"{float(sec):.1f}s"
            meta = data.get("metadata", {})
            if isinstance(meta, dict) and "elapsed_seconds" in meta:
                return f"{float(meta['elapsed_seconds']):.1f}s"
    except Exception:
        pass
    return "not recorded"


def generate_reproduction_markdown() -> str:
    lines = [
        "# Study Reproduction Guide",
        "",
        "This guide lists the execution commands, expected output files, and recorded runtimes",
        "for every study from S1 through S14. It also describes how to verify all published results",
        "without re-running long simulation jobs.",
        "",
        "## Verifying Results Without Re-running Long Simulations",
        "",
        "All experimental outputs are committed under `results/`. Reviewers can verify the integrity",
        "and consistency of the published findings in seconds without re-executing long simulations:",
        "",
        "1. **Golden reference test suite** (verifies exact numerical outputs against committed reference baselines):",
        "   ```bash",
        "   pytest tests/test_golden_references.py -q",
        "   ```",
        "2. **Numeric claim audit** (verifies that every documented number matches a result file or allowlist entry):",
        "   ```bash",
        "   python scripts/audit_numbers.py",
        "   ```",
        "3. **Markdown link check** (verifies that all internal documentation links and image targets resolve):",
        "   ```bash",
        "   python scripts/check_links.py",
        "   ```",
        "4. **Fast smoke demo** (runs the fast 5-second smoke test for layout generation and search):",
        "   ```bash",
        "   python src/s13_demo.py --fast",
        "   ```",
        "5. **Complete quality gate** (runs linter, complete test suite, golden tests, number audit, link check, and mypy):",
        "   ```powershell",
        "   powershell -ExecutionPolicy Bypass -File scripts/quality_gate.ps1",
        "   ```",
        "",
        "## Study Reproduction Matrix (S1 to S14)",
        "",
        "| Study | Title | Command | Long Run? | Recorded Runtime | Expected Output Files |",
        "|---|---|---|:---:|:---:|---|",
    ]

    for s in STUDIES:
        rt = get_recorded_runtime(s["runtime_file"])
        long_flag = "Yes" if s["long_run"] else "No"
        expected = "<br>".join(f"`{f}`" for f in s["expected_files"])
        lines.append(
            f"| **{s['id']}** | {s['name']} | `{s['command']}` | {long_flag} | {rt} | {expected} |"
        )

    lines += [
        "",
        "## Reproduction Notes by Study",
        "",
        "- **Long runs**: Studies S1, S2, S5, S6, S8, S9, S10, S11, S12, and S13 involve multi-seed reinforcement learning, online replanning across multiple starts/noise seeds, or fresh-layout replications. Their runner scripts are resumable and will skip already generated result files unless `--force` is specified.",
        "- **Provenance and claims**: See [RESULTS_INDEX.md](RESULTS_INDEX.md) for the full mapping of every file in `results/` to its producer script and command.",
        "- **Protocol pre-declarations**: All experimental configurations, thresholds, and seeds are pre-declared in [EXPERIMENTS.md](EXPERIMENTS.md) before execution.",
        "",
    ]

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    content = generate_reproduction_markdown()
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH.name} (covering {len(STUDIES)} studies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
