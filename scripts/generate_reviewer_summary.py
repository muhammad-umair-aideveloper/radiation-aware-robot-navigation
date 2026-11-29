"""Generate one-page reviewer summary document from validated repository results."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_PATH = ROOT / "REVIEWER_SUMMARY.md"


def load_json(rel_path: str) -> dict:
    path = ROOT / rel_path
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_reviewer_summary() -> str:
    # S1 values
    s1 = load_json("results/sweep_summary.json")
    s1_aware_dose = s1["per_lambda"]["2.5"]["astar_aware"]["mean_dose"]
    s1_short_dose = s1["per_lambda"]["0.0"]["astar_aware"]["mean_dose"]
    s1_diff = s1_aware_dose - s1_short_dose

    # S2 values
    s2 = load_json("results/layout_study.json")
    s2_pooled_diff = s2["pooled"]["mean_dose_diff"]
    s2_boot_lo = s2["pooled"]["ci_95_dose_diff"][0]
    s2_boot_hi = s2["pooled"]["ci_95_dose_diff"][1]

    # S4 values
    s4 = load_json("results/optimality_gap.json")
    s4_aware_gap = s4["methods"]["astar_aware_lam2.5"]["mean_gap_pct"]

    # S12 values
    s12 = load_json("results/s12_summary.json")
    k_d10_b0_dose = s12["configurations"]["kernel_t10"]["rows"]["0"]["mean_true_dose"]
    k_d10_b30_dose = s12["configurations"]["kernel_t10"]["rows"]["30"]["mean_true_dose"]

    # S13 values
    s13 = load_json("results/s13_summary.json")
    s13_kernel_regret = s13["pooled"]["online_kernel_regret_percent"]["mean"]
    s13_omp3_regret = s13["pooled"]["online_omp3_regret_percent"]["mean"]
    s13_omp3_online_wins = s13["paired_counts"]["online_omp3_beats_kernel_layouts"]
    s13_layouts_count = s13["paired_counts"]["layout_count"]

    lines = [
        "# Reviewer Summary: Radiation-Aware Robot Navigation",
        "",
        "> **One-Page Overview**: Core problems, methods, primary numerical findings, negative results, limitations, and verification protocol.",
        "",
        "## Problem and Approach",
        "- **Context**: Navigation in ionizing radiation environments (e.g. accelerator tunnels, decommissioning).",
        "- **Goal**: Minimize cumulative absorbed radiation dose along safe collision-free paths under ALARA principles.",
        "- **Environment**: 8-connected 50x50 grid with structural obstacles, softened inverse-square radiation sources, and ray-casting wall attenuation (reported in arbitrary units, a.u.).",
        "- **Methods**: Classical graph search (A* shortest vs. A* radiation-aware), tabular RL (Q-learning, SARSA), map-free deep RL (DQN with LiDAR + Geiger sensing), and spatial estimators (Kernel regression, IDW, parametric OMP3, shield-aware OMP3S) operating under offline and online replanning regimes.",
        "",
        "## Key Numerical Findings",
        f"1. **Radiation-Aware Planning (S1)**: A* aware (lambda 2.5) reduced mean dose from {s1_short_dose:.2f} to {s1_aware_dose:.2f} a.u. (paired mean difference {s1_diff:.2f} a.u., p < 0.001) at the expense of longer paths.",
        f"2. **Multi-Layout Generalization (S2)**: Across 10 procedural layouts (50 starts each), A* aware consistently lowered dose (pooled paired difference {s2_pooled_diff:.2f} a.u., 95% bootstrap CI [{s2_boot_lo:.2f}, {s2_boot_hi:.2f}]).",
        f"3. **Exact Optimality Gap (S4)**: A* aware matched the exact dynamic programming Dijkstra oracle with {s4_aware_gap:.2f}% optimality gap across 50/50 test starts.",
        f"4. **Online Estimator Comparison (S13)**: In 20 fresh procedural layouts, parametric OMP3 achieved {s13_omp3_regret:.2f}% mean online dose regret versus {s13_kernel_regret:.2f}% for non-parametric kernel regression, outperforming kernel in {s13_omp3_online_wins}/{s13_layouts_count} layouts.",
        "5. **Hypothesis H1 Outcome (S13/S14)**: Confirmatory hypothesis H1 (OMP3 outperforming kernel in >= 80% of layouts) was **not supported** (14/20 = 70.0%).",
        f"6. **Survey Dose Tradeoff (S12)**: Pre-navigation exploratory surveys consistently increased total dose across all tested budget cases (e.g. kernel dwell 10 dose rose from {k_d10_b0_dose:.2f} a.u. at B=0 to {k_d10_b30_dose:.2f} a.u. at B=30).",
        "",
        "## Negative and Null Results",
        "- **Sensor-Based DQN (S5/S6)**: Map-free DQN variants suffered severe timeout rates (96-100%) on held-out evaluation starts, yielding near-zero success despite avoiding collisions.",
        "- **Pre-declared Architectural Interventions (S6)**: Frame stacking, curriculum learning, and goal pooling failed to cross the pre-declared 10% validation success threshold.",
        "- **Survey Utility (S12)**: Fixed-budget survey tours incurred more radiation dose than was saved by the improved field estimate.",
        "",
        "## Limitations",
        "- **Synthetic Grid**: Discrete 2D grid with noise-free movement, known wall geometry, and idealized isotropic radiation attenuation.",
        "- **Estimator Priors**: OMP3 assumes an exact known source count (N=3) and 1/r^2 model form.",
        "- **Dosimetry**: Dose is modeled in arbitrary units (a.u.) and does not represent accredited regulatory dosimetry.",
        "- Full discussion: see [LIMITATIONS.md](LIMITATIONS.md).",
        "",
        "## Verification and Reproduction",
        "- **Fast Verification (< 3 minutes)**:",
        "  ```bash",
        "  pytest tests/test_golden_references.py",
        "  python scripts/audit_numbers.py",
        "  python scripts/check_links.py",
        "  python src/s13_demo.py --fast",
        "  ```",
        "- **Reproduction Guide**: See [REPRODUCTION.md](REPRODUCTION.md) for full reproduction commands across all studies S1 to S14.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    content = build_reviewer_summary()
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    line_count = len(content.splitlines())
    print(f"Generated {OUTPUT_PATH.relative_to(ROOT)} ({line_count} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
