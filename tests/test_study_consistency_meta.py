"""Meta-tests for the study registry consistency test suite."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import tests.test_study_consistency as tsc

REAL_ROOT = Path(__file__).resolve().parents[1]


def _setup_temp_repo(tmp_path: Path) -> Path:
    shutil.copy2(REAL_ROOT / "EXPERIMENTS.md", tmp_path / "EXPERIMENTS.md")
    shutil.copy2(REAL_ROOT / "TECHNICAL_REPORT.md", tmp_path / "TECHNICAL_REPORT.md")
    for meta in tsc.EXPECTED_STUDIES.values():
        runner = tmp_path / meta["runner"]
        runner.parent.mkdir(parents=True, exist_ok=True)
        runner.write_text("# stub\n", encoding="utf-8")

        result = tmp_path / meta["result"]
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("{}\n", encoding="utf-8")
    return tmp_path


def test_consistency_passes_on_unmodified_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    monkeypatch.setattr(tsc, "ROOT", repo)
    tsc.test_study_consistency_experiments_plans()
    tsc.test_study_consistency_runners()
    tsc.test_study_consistency_results()
    tsc.test_study_consistency_technical_report()


def test_consistency_fails_when_plan_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    monkeypatch.setattr(tsc, "ROOT", repo)
    exp = repo / "EXPERIMENTS.md"
    text = exp.read_text(encoding="utf-8").replace("## S5: Sensor-Based Agent Study", "## Removed")
    exp.write_text(text, encoding="utf-8")
    with pytest.raises(AssertionError):
        tsc.test_study_consistency_experiments_plans()


def test_consistency_fails_when_runner_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    monkeypatch.setattr(tsc, "ROOT", repo)
    (repo / tsc.EXPECTED_STUDIES["S1"]["runner"]).unlink()
    with pytest.raises(AssertionError):
        tsc.test_study_consistency_runners()


def test_consistency_fails_when_result_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    monkeypatch.setattr(tsc, "ROOT", repo)
    (repo / tsc.EXPECTED_STUDIES["S1"]["result"]).unlink()
    with pytest.raises(AssertionError):
        tsc.test_study_consistency_results()


def test_consistency_fails_when_technical_report_entry_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    monkeypatch.setattr(tsc, "ROOT", repo)
    rep = repo / "TECHNICAL_REPORT.md"
    text = rep.read_text(encoding="utf-8").replace("### S1: Radiation Weight and Classical/RL Benchmark", "### Removed")
    rep.write_text(text, encoding="utf-8")
    with pytest.raises(AssertionError):
        tsc.test_study_consistency_technical_report()
