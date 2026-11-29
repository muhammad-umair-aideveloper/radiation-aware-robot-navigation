# Study Reproduction Guide

This guide lists the execution commands, expected output files, and recorded runtimes
for every study from S1 through S14. It also describes how to verify all published results
without re-running long simulation jobs.

## Verifying Results Without Re-running Long Simulations

All experimental outputs are committed under `results/`. Reviewers can verify the integrity
and consistency of the published findings in seconds without re-executing long simulations:

1. **Golden reference test suite** (verifies exact numerical outputs against committed reference baselines):
   ```bash
   pytest tests/test_golden_references.py -q
   ```
2. **Numeric claim audit** (verifies that every documented number matches a result file or allowlist entry):
   ```bash
   python scripts/audit_numbers.py
   ```
3. **Markdown link check** (verifies that all internal documentation links and image targets resolve):
   ```bash
   python scripts/check_links.py
   ```
4. **Fast smoke demo** (runs the fast 5-second smoke test for layout generation and search):
   ```bash
   python src/s13_demo.py --fast
   ```
5. **Complete quality gate** (runs linter, complete test suite, golden tests, number audit, link check, and mypy):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/quality_gate.ps1
   ```

## Study Reproduction Matrix (S1 to S14)

| Study | Title | Command | Long Run? | Recorded Runtime | Expected Output Files |
|---|---|---|:---:|:---:|---|
| **S1** | Radiation Weight Sweep (Classical and Tabular RL) | `python src/sweep_lambda.py` | Yes | not recorded | `results/sweep_astar.json`<br>`results/sweep_q/`<br>`results/sweep_sarsa/`<br>`results/sweep_summary.json`<br>`results/sweep_summary.md` |
| **S2** | Multi-Layout Generalization (L1) | `python src/layout_study.py` | Yes | not recorded | `results/layout_astar.json`<br>`results/layout_q/`<br>`results/layout_study.json`<br>`results/layout_study.md` |
| **S3** | Map-Error Robustness (L2) | `python src/map_error_study.py` | No | not recorded | `results/map_error_study.json`<br>`results/map_error_study.md` |
| **S4** | Exact DP Optimality Gap | `python src/optimality_gap.py` | No | not recorded | `results/optimality_gap.json`<br>`results/optimality_gap.md` |
| **S5** | Sensor-Based Agent Benchmark (DQN) | `python src/train_sensor_agent.py; python src/evaluate_sensor.py` | Yes | not recorded | `results/sensor_runs/`<br>`results/sensor_eval.json`<br>`results/sensor_eval.md` |
| **S6** | Improving the Sensor Agent | `python src/diagnose_sensor.py; python src/train_sensor_agent.py` | Yes | not recorded | `results/sensor_diagnosis.json`<br>`results/sensor_s6_selection.json`<br>`results/sensor_s6_final.json` |
| **S7** | Offline Measure-Estimate-Plan | `python src/estimation_study.py` | No | not recorded | `results/estimation/`<br>`results/estimation_summary.json`<br>`results/estimation_summary.md` |
| **S8** | Online Measure-Estimate-Replan | `python src/online_study.py` | Yes | not recorded | `results/online/`<br>`results/online_summary.json`<br>`results/online_summary.md` |
| **S9** | Controls, Sensor Range, and Unexplored Cells | `python src/online_study2.py` | Yes | not recorded | `results/online2/`<br>`results/online2_summary.json`<br>`results/online2_summary.md` |
| **S10** | Physics-Informed Field Estimator (OMP3) | `python src/param_study.py` | Yes | not recorded | `results/param/`<br>`results/param_summary.json`<br>`results/param_summary.md` |
| **S11** | Wall Shielding | `python src/shield_study.py` | Yes | not recorded | `results/shield/`<br>`results/shield_summary.json`<br>`results/shield_summary.md` |
| **S12** | Survey Exploration Study | `python src/s12_study.py` | Yes | not recorded | `results/s12/`<br>`results/s12_summary.json`<br>`results/s12_summary.md` |
| **S13** | Fresh-Layout Replication of Online Estimation | `python src/s13_study.py` | Yes | not recorded | `results/s13/`<br>`results/s13_summary.json`<br>`results/s13_summary.md`<br>`results/s13_layouts.json` |
| **S14** | Exploratory Failure Analysis of Online Estimation | `python src/s14_diagnostics.py; python src/s14_analysis.py; python src/plot_s14.py` | No | not recorded | `results/s14/`<br>`results/s14_features.json`<br>`results/s14_features.md`<br>`results/s14_analysis.json`<br>`results/s14_analysis.md` |

## Reproduction Notes by Study

- **Long runs**: Studies S1, S2, S5, S6, S8, S9, S10, S11, S12, and S13 involve multi-seed reinforcement learning, online replanning across multiple starts/noise seeds, or fresh-layout replications. Their runner scripts are resumable and will skip already generated result files unless `--force` is specified.
- **Provenance and claims**: See [RESULTS_INDEX.md](RESULTS_INDEX.md) for the full mapping of every file in `results/` to its producer script and command.
- **Protocol pre-declarations**: All experimental configurations, thresholds, and seeds are pre-declared in [EXPERIMENTS.md](EXPERIMENTS.md) before execution.
