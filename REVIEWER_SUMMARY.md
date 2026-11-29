# Reviewer Summary: Radiation-Aware Robot Navigation

> **One-Page Overview**: Core problems, methods, primary numerical findings, negative results, limitations, and verification protocol.

## Problem and Approach
- **Context**: Navigation in ionizing radiation environments (e.g. accelerator tunnels, decommissioning).
- **Goal**: Minimize cumulative absorbed radiation dose along safe collision-free paths under ALARA principles.
- **Environment**: 8-connected 50x50 grid with structural obstacles, softened inverse-square radiation sources, and ray-casting wall attenuation (reported in arbitrary units, a.u.).
- **Methods**: Classical graph search (A* shortest vs. A* radiation-aware), tabular RL (Q-learning, SARSA), map-free deep RL (DQN with LiDAR + Geiger sensing), and spatial estimators (Kernel regression, IDW, parametric OMP3, shield-aware OMP3S) operating under offline and online replanning regimes.

## Key Numerical Findings
1. **Radiation-Aware Planning (S1)**: A* aware (lambda 2.5) reduced mean dose from 119.15 to 54.42 a.u. (paired mean difference -64.73 a.u., p < 0.001) at the expense of longer paths.
2. **Multi-Layout Generalization (S2)**: Across 10 procedural layouts (50 starts each), A* aware consistently lowered dose (pooled paired difference -83.63 a.u., 95% bootstrap CI [-94.53, -73.18]).
3. **Exact Optimality Gap (S4)**: A* aware matched the exact dynamic programming Dijkstra oracle with 0.00% optimality gap across 50/50 test starts.
4. **Online Estimator Comparison (S13)**: In 20 fresh procedural layouts, parametric OMP3 achieved 56.87% mean online dose regret versus 81.91% for non-parametric kernel regression, outperforming kernel in 14/20 layouts.
5. **Hypothesis H1 Outcome (S13/S14)**: Confirmatory hypothesis H1 (OMP3 outperforming kernel in >= 80% of layouts) was **not supported** (14/20 = 70.0%).
6. **Survey Dose Tradeoff (S12)**: Pre-navigation exploratory surveys consistently increased total dose across all tested budget cases (e.g. kernel dwell 10 dose rose from 93.66 a.u. at B=0 to 242.58 a.u. at B=30).

## Negative and Null Results
- **Sensor-Based DQN (S5/S6)**: Map-free DQN variants suffered severe timeout rates (96-100%) on held-out evaluation starts, yielding near-zero success despite avoiding collisions.
- **Pre-declared Architectural Interventions (S6)**: Frame stacking, curriculum learning, and goal pooling failed to cross the pre-declared 10% validation success threshold.
- **Survey Utility (S12)**: Fixed-budget survey tours incurred more radiation dose than was saved by the improved field estimate.

## Limitations
- **Synthetic Grid**: Discrete 2D grid with noise-free movement, known wall geometry, and idealized isotropic radiation attenuation.
- **Estimator Priors**: OMP3 assumes an exact known source count (N=3) and 1/r^2 model form.
- **Dosimetry**: Dose is modeled in arbitrary units (a.u.) and does not represent accredited regulatory dosimetry.
- Full discussion: see [LIMITATIONS.md](LIMITATIONS.md).

## Verification and Reproduction
- **Fast Verification (< 3 minutes)**:
  ```bash
  pytest tests/test_golden_references.py
  python scripts/audit_numbers.py
  python scripts/check_links.py
  python src/s13_demo.py --fast
  ```
- **Reproduction Guide**: See [REPRODUCTION.md](REPRODUCTION.md) for full reproduction commands across all studies S1 to S14.
