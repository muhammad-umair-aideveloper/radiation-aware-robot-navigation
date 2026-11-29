# Contributor Guide

This repository follows strict standards for scientific reproducibility, code quality, and verifiable documentation.

## Commit Conventions

- Use Conventional Commit types: `feat`, `fix`, `docs`, `test`, `build`, `ci`, `chore`, `refactor`.
- Subject line: imperative mood, lowercase type, at most 72 characters, describing what changed and where.
- Body: 1 to 3 lines explaining why the change was made and what was verified.
- Atomic commits: commit implementation code together with its unit tests and generated artifacts.
- Exact staging: stage files by exact relative path (`git add <file>`); never use `git add .` or `git add -A`.
- History preservation: never rebase, squash, amend, or force-push published history.

## Pre-commit Hooks and Quality Gate

Install and run local git pre-commit hooks (offline, no network required):

```bash
pip install -r requirements-dev.txt
pre-commit install
pre-commit run --all-files
```

The automated quality gate enforces linting, unit tests, golden reference checks, number audit, link validation, and static type checking:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/quality_gate.ps1
```

Individual checks can be run manually:
- Linter: `ruff check .`
- Tests: `pytest -q`
- Golden references: `pytest -q tests/test_golden_references.py`
- Numeric claim audit: `python scripts/audit_numbers.py`
- Documentation link check: `python scripts/check_links.py`
- Type checker: `mypy`

## Adding a New Study

Follow the pre-declared protocol sequence whenever adding a new experimental study:

1. **Pre-declared protocol first**: Document objectives, hypotheses, threshold criteria, layout/noise seeds, configurations, and evaluation start sets in `EXPERIMENTS.md` before writing study execution code.
2. **Fidelity and baseline controls**: Write pre-study controls (e.g. true-field replication, zero-field checks) to verify simulation determinism before collecting study data.
3. **Resumable runner**: Author `src/sXX_study.py` to write per-layout or per-episode JSON files under `results/`. Skip finished configurations on resume.
4. **Summary and statistics**: Implement `src/sXX_summary.py` to aggregate results, compute bootstrap confidence intervals (10,000 resamples, fixed seeds), and output structured JSON and Markdown tables.
5. **Figures**: Create publication-quality plots in `src/plot_sXX.py` adhering to the dark theme (`plt.style.use("dark_background")`, 180 DPI).
6. **Documentation**: Add a dedicated study section in `docs/` or `TECHNICAL_REPORT.md` referencing exact generated numbers and figures.
7. **Index regeneration**: Update `src/results_index.py`, `scripts/generate_technical_report.py`, and `scripts/generate_changelog.py`.

## Rules for Results and Data Splits

- **Immutable results**: Never edit or delete generated files in `results/` manually. Regenerate them only through their dedicated runner and summary scripts.
- **Evaluation splits**: Maintain strict isolation between training and evaluation sets. Held-out test pairs or goals must remain unseen until final testing.
- **Units and formatting**: Simulated radiation dose is reported in arbitrary units (`a.u.`), never in millisieverts (`mSv`).
- **Audit compliance**: Every documented numerical claim must trace directly to a result file or documented constant in `config/number_allowlist.json`.

## Post Hoc and Exploratory Analyses

- Any analysis designed or executed after viewing results must be explicitly labeled as `post hoc` or `exploratory`.
- Explanations for observed outcomes must be formatted as `Hypothesis:` rather than definitive conclusions.
- Exploratory findings are strictly descriptive and hypothesis-generating; they cannot overturn or retroactively modify pre-declared confirmatory hypothesis verdicts.
