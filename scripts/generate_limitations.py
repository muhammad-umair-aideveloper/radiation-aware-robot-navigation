"""Generate consolidated reviewer limitations document categorized by theme."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_PATH = ROOT / "LIMITATIONS.md"

THEMES = [
    {
        "title": "Model Realism",
        "items": [
            {
                "claim": "Idealized 2D grid motion: movement is noise-free and holonomic on an 8-connected grid, without robot dynamics, kinematic slip, non-holonomic constraints, or corner-cutting errors.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#11-what-parts-of-the-problem-are-physically-simulated-versus-idealized-toy-assumptions"),
                ],
            },
            {
                "claim": "Zero measurement cost: radiation measurements along the robot trajectory incur no time duration, energy expenditure, or exposure dose penalty.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#online-measure-estimate-replan"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
            {
                "claim": "Simplified radiation physics: static radiation intensity follows softened inverse-square point sources without scattering, secondary emissions, or energy spectrum modeling; dose is measured in arbitrary units (a.u.), not millisieverts.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#11-what-parts-of-the-problem-are-physically-simulated-versus-idealized-toy-assumptions"),
                ],
            },
            {
                "claim": "Shielding simplification: wall attenuation models straight-line exponential transmission only without scattering; wall boundaries and the attenuation coefficient are assumed known to the shield-aware estimator.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#wall-shielding"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s11-wall-shielding-fixed-before-running"),
                ],
            },
            {
                "claim": "Known environment geometry: obstacle locations, free-space masks, and navigation goal coordinates are assumed fully known before path planning.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#s13-fresh-layout-replication-of-online-estimation"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
        ],
    },
    {
        "title": "Estimators",
        "items": [
            {
                "claim": "Strong physics assumptions: the parametric estimator OMP3 assumes that the functional inverse-square form, softening parameter, and true source count (K = 3) are known a priori; comparisons with non-parametric estimators (kernel regression, IDW) are therefore not like for like.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#physics-informed-field-estimator"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s10-physics-informed-field-estimator-fixed-before-running"),
                ],
            },
            {
                "claim": "Extrapolation failure of spatial regressors: kernel regression and inverse-distance weighting fit visited trajectories accurately but extrapolate poorly to unvisited grid regions, missing unobserved hotspots.",
                "sources": [
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#7-how-well-do-spatial-field-estimators-extrapolate-beyond-visited-trajectories-s7s10"),
                    ("docs/field_estimation.md", "docs/field_estimation.md#online-measure-estimate-replan"),
                ],
            },
            {
                "claim": "Single estimator configuration: evaluations focus on fixed estimator settings (dwell 1, 3x3 pattern) without joint tuning of bandwidth selection, measurement cadence, or alternate source formulations.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#s14-failure-analysis-of-online-estimation-post-hoc-exploratory"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory"),
                ],
            },
            {
                "claim": "Fixed survey tours: pre-goal survey exploration in S12 uses a fixed coarse-grid waypoint tour that ignores information gain, leading to excess cumulative dose rather than adaptive exploration.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#s12-is-a-survey-worth-its-dose"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s12-is-a-survey-worth-its-dose-fixed-before-running"),
                ],
            },
        ],
    },
    {
        "title": "Layouts and Sample Sizes",
        "items": [
            {
                "claim": "Synthetic procedural layouts: multi-layout studies rely on procedurally generated random rectangle walls and random source placements that do not represent industrial or facility floor plans.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#s13-fresh-layout-replication-of-online-estimation"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
            {
                "claim": "Limited replication scale: S13 and S14 evaluate 20 layouts, which limits statistical power for detecting subtle estimator differences or multi-feature regression effects.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#limitations-1"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory"),
                ],
            },
            {
                "claim": "Fixed start cell sets: single-layout studies (S1 to S12) evaluate 25 or 50 fixed starts; cross-study comparisons between S7 and S9 are not directly comparable due to differing start sets.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#limitations"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
        ],
    },
    {
        "title": "Statistical Analysis",
        "items": [
            {
                "claim": "Resampling uncertainty: two-sided 95% bootstrap intervals quantify empirical resampling variability across evaluated seeds or layouts; they do not represent universal physical confidence guarantees.",
                "sources": [
                    ("GLOSSARY.md", "GLOSSARY.md#bootstrap-interval"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
            {
                "claim": "Post hoc and unadjusted testing: supplementary S13 analyses and S14 feature associations were decided after observing results; six candidate features were tested without multiplicity correction, making resulting p-values descriptive and hypothesis-generating.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#s14-failure-analysis-of-online-estimation-post-hoc-exploratory"),
                    ("docs/design_decisions.md", "docs/design_decisions.md#11-separate-exploratory-s14-analysis-from-s13-verdicts"),
                ],
            },
            {
                "claim": "Correlation does not imply causation: observed sample associations between layout features and online differences cannot establish causal mechanisms without controlled intervention studies.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#limitations-1"),
                    ("EXPERIMENTS.md", "EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory"),
                ],
            },
        ],
    },
    {
        "title": "Sensors",
        "items": [
            {
                "claim": "Idealized Poisson Geiger observations: Geiger sensor readings follow Poisson arrival processes governed strictly by dwell time and true local intensity without detector dead time, background drift, or calibration errors.",
                "sources": [
                    ("docs/field_estimation.md", "docs/field_estimation.md#measure-estimate-plan"),
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#threats-to-validity-and-limitations"),
                ],
            },
            {
                "claim": "Map-free sensor DQN timeout failure: sensor-based DQN agents trained on 16-ray LiDAR and 3x3 Geiger features failed to navigate toward held-out goals (achieving 0% to 1% success), overwhelmingly due to navigation timeouts and revisit loops rather than obstacle collisions.",
                "sources": [
                    ("docs/sensor_agent.md", "docs/sensor_agent.md"),
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#4-why-did-the-sensor-based-dqn-agent-fail-on-held-out-goal-locations-s5s6"),
                ],
            },
            {
                "claim": "Pre-declared sensor improvements null result: structural variants (frame stacking, curriculum learning, combined features, goal pool expansion) failed to cross the pre-declared 10% validation success threshold, providing negative rather than positive deployment evidence.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#negative-and-null-results"),
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#5-did-pre-declared-improvements-frame-stacking-curriculum-goal-pool-help-the-sensor-agent"),
                ],
            },
        ],
    },
    {
        "title": "AI Assistance and Verification",
        "items": [
            {
                "claim": "Human authority and verification: AI coding assistance was used to implement, refactor, and draft documentation; the human author reviews generated diffs, chooses commit boundaries, verifies tests and exact numbers, and decides whether scientific claims are supported.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#verification-and-development-process"),
                    ("docs/reviewer_faq.md", "docs/reviewer_faq.md#14-what-was-the-role-of-ai-coding-assistance-and-what-did-the-human-author-decide-and-verify"),
                ],
            },
            {
                "claim": "Immutable result integrity: no generated result file was edited or deleted manually during analysis consolidation; all tables and figures trace directly to reproducible execution scripts.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#verification-and-development-process"),
                    ("CONTRIBUTING.md", "CONTRIBUTING.md#rules-for-results-and-data-splits"),
                ],
            },
            {
                "claim": "Automated quality gates: code correctness and claim validity are enforced through plain-assert pytest suites, golden reference recomputation, Ruff linting, mypy type checks, number auditing against results/allowlists, and relative link verification.",
                "sources": [
                    ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md#verification-and-development-process"),
                    ("scripts/quality_gate.ps1", "scripts/quality_gate.ps1"),
                ],
            },
        ],
    },
]


def generate_limitations_markdown() -> str:
    lines = [
        "# Consolidated Reviewer Limitations and Threats to Validity",
        "",
        "This document synthesizes the pre-declared limitations, model assumptions, and threats to validity",
        "documented across the project's experimental studies and technical reports.",
        "Every item is linked to its primary source in the repository documentation.",
        "",
        "## Contents",
        "",
    ]

    for theme in THEMES:
        anchor = theme["title"].lower().replace(" ", "-")
        lines.append(f"- [{theme['title']}](#{anchor})")

    lines.append("")

    for theme in THEMES:
        lines.append(f"## {theme['title']}")
        lines.append("")
        for item in theme["items"]:
            src_links = ", ".join(f"[{label}]({target})" for label, target in item["sources"])
            lines.append(f"- {item['claim']} (Sources: {src_links})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    content = generate_limitations_markdown()
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH.name} ({len(THEMES)} themes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
