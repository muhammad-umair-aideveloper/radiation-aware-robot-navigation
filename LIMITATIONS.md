# Consolidated Reviewer Limitations and Threats to Validity

This document synthesizes the pre-declared limitations, model assumptions, and threats to validity
documented across the project's experimental studies and technical reports.
Every item is linked to its primary source in the repository documentation.

## Contents

- [Model Realism](#model-realism)
- [Estimators](#estimators)
- [Layouts and Sample Sizes](#layouts-and-sample-sizes)
- [Statistical Analysis](#statistical-analysis)
- [Sensors](#sensors)
- [AI Assistance and Verification](#ai-assistance-and-verification)

## Model Realism

- Idealized 2D grid motion: movement is noise-free and holonomic on an 8-connected grid, without robot dynamics, kinematic slip, non-holonomic constraints, or corner-cutting errors. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations), [docs/reviewer_faq.md](docs/reviewer_faq.md#11-what-parts-of-the-problem-are-physically-simulated-versus-idealized-toy-assumptions))
- Zero measurement cost: radiation measurements along the robot trajectory incur no time duration, energy expenditure, or exposure dose penalty. (Sources: [docs/field_estimation.md](docs/field_estimation.md#online-measure-estimate-replan), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))
- Simplified radiation physics: static radiation intensity follows softened inverse-square point sources without scattering, secondary emissions, or energy spectrum modeling; dose is measured in arbitrary units (a.u.), not millisieverts. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations), [docs/reviewer_faq.md](docs/reviewer_faq.md#11-what-parts-of-the-problem-are-physically-simulated-versus-idealized-toy-assumptions))
- Shielding simplification: wall attenuation models straight-line exponential transmission only without scattering; wall boundaries and the attenuation coefficient are assumed known to the shield-aware estimator. (Sources: [docs/field_estimation.md](docs/field_estimation.md#wall-shielding), [EXPERIMENTS.md](EXPERIMENTS.md#s11-wall-shielding-fixed-before-running))
- Known environment geometry: obstacle locations, free-space masks, and navigation goal coordinates are assumed fully known before path planning. (Sources: [docs/field_estimation.md](docs/field_estimation.md#s13-fresh-layout-replication-of-online-estimation), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))

## Estimators

- Strong physics assumptions: the parametric estimator OMP3 assumes that the functional inverse-square form, softening parameter, and true source count (K = 3) are known a priori; comparisons with non-parametric estimators (kernel regression, IDW) are therefore not like for like. (Sources: [docs/field_estimation.md](docs/field_estimation.md#physics-informed-field-estimator), [EXPERIMENTS.md](EXPERIMENTS.md#s10-physics-informed-field-estimator-fixed-before-running))
- Extrapolation failure of spatial regressors: kernel regression and inverse-distance weighting fit visited trajectories accurately but extrapolate poorly to unvisited grid regions, missing unobserved hotspots. (Sources: [docs/reviewer_faq.md](docs/reviewer_faq.md#7-how-well-do-spatial-field-estimators-extrapolate-beyond-visited-trajectories-s7s10), [docs/field_estimation.md](docs/field_estimation.md#online-measure-estimate-replan))
- Single estimator configuration: evaluations focus on fixed estimator settings (dwell 1, 3x3 pattern) without joint tuning of bandwidth selection, measurement cadence, or alternate source formulations. (Sources: [docs/field_estimation.md](docs/field_estimation.md#s14-failure-analysis-of-online-estimation-post-hoc-exploratory), [EXPERIMENTS.md](EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory))
- Fixed survey tours: pre-goal survey exploration in S12 uses a fixed coarse-grid waypoint tour that ignores information gain, leading to excess cumulative dose rather than adaptive exploration. (Sources: [docs/field_estimation.md](docs/field_estimation.md#s12-is-a-survey-worth-its-dose), [EXPERIMENTS.md](EXPERIMENTS.md#s12-is-a-survey-worth-its-dose-fixed-before-running))

## Layouts and Sample Sizes

- Synthetic procedural layouts: multi-layout studies rely on procedurally generated random rectangle walls and random source placements that do not represent industrial or facility floor plans. (Sources: [docs/field_estimation.md](docs/field_estimation.md#s13-fresh-layout-replication-of-online-estimation), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))
- Limited replication scale: S13 and S14 evaluate 20 layouts, which limits statistical power for detecting subtle estimator differences or multi-feature regression effects. (Sources: [docs/field_estimation.md](docs/field_estimation.md#limitations-1), [EXPERIMENTS.md](EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory))
- Fixed start cell sets: single-layout studies (S1 to S12) evaluate 25 or 50 fixed starts; cross-study comparisons between S7 and S9 are not directly comparable due to differing start sets. (Sources: [docs/field_estimation.md](docs/field_estimation.md#limitations), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))

## Statistical Analysis

- Resampling uncertainty: two-sided 95% bootstrap intervals quantify empirical resampling variability across evaluated seeds or layouts; they do not represent universal physical confidence guarantees. (Sources: [GLOSSARY.md](GLOSSARY.md#bootstrap-interval), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))
- Post hoc and unadjusted testing: supplementary S13 analyses and S14 feature associations were decided after observing results; six candidate features were tested without multiplicity correction, making resulting p-values descriptive and hypothesis-generating. (Sources: [docs/field_estimation.md](docs/field_estimation.md#s14-failure-analysis-of-online-estimation-post-hoc-exploratory), [docs/design_decisions.md](docs/design_decisions.md#11-separate-exploratory-s14-analysis-from-s13-verdicts))
- Correlation does not imply causation: observed sample associations between layout features and online differences cannot establish causal mechanisms without controlled intervention studies. (Sources: [docs/field_estimation.md](docs/field_estimation.md#limitations-1), [EXPERIMENTS.md](EXPERIMENTS.md#s14-exploratory-failure-analysis-of-online-estimation-post-hoc-exploratory))

## Sensors

- Idealized Poisson Geiger observations: Geiger sensor readings follow Poisson arrival processes governed strictly by dwell time and true local intensity without detector dead time, background drift, or calibration errors. (Sources: [docs/field_estimation.md](docs/field_estimation.md#measure-estimate-plan), [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#threats-to-validity-and-limitations))
- Map-free sensor DQN timeout failure: sensor-based DQN agents trained on 16-ray LiDAR and 3x3 Geiger features failed to navigate toward held-out goals (achieving 0% to 1% success), overwhelmingly due to navigation timeouts and revisit loops rather than obstacle collisions. (Sources: [docs/sensor_agent.md](docs/sensor_agent.md), [docs/reviewer_faq.md](docs/reviewer_faq.md#4-why-did-the-sensor-based-dqn-agent-fail-on-held-out-goal-locations-s5s6))
- Pre-declared sensor improvements null result: structural variants (frame stacking, curriculum learning, combined features, goal pool expansion) failed to cross the pre-declared 10% validation success threshold, providing negative rather than positive deployment evidence. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#negative-and-null-results), [docs/reviewer_faq.md](docs/reviewer_faq.md#5-did-pre-declared-improvements-frame-stacking-curriculum-goal-pool-help-the-sensor-agent))

## AI Assistance and Verification

- Human authority and verification: AI coding assistance was used to implement, refactor, and draft documentation; the human author reviews generated diffs, chooses commit boundaries, verifies tests and exact numbers, and decides whether scientific claims are supported. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#verification-and-development-process), [docs/reviewer_faq.md](docs/reviewer_faq.md#14-what-was-the-role-of-ai-coding-assistance-and-what-did-the-human-author-decide-and-verify))
- Immutable result integrity: no generated result file was edited or deleted manually during analysis consolidation; all tables and figures trace directly to reproducible execution scripts. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#verification-and-development-process), [CONTRIBUTING.md](CONTRIBUTING.md#rules-for-results-and-data-splits))
- Automated quality gates: code correctness and claim validity are enforced through plain-assert pytest suites, golden reference recomputation, Ruff linting, mypy type checks, number auditing against results/allowlists, and relative link verification. (Sources: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#verification-and-development-process), [scripts/quality_gate.ps1](scripts/quality_gate.ps1))
