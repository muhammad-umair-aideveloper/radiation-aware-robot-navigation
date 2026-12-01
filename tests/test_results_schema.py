"""Schema and structural integrity tests for committed JSON and Markdown result files."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# S5/S6 sensor DQN files have NaN for mean_dose/mean_steps on 0-success runs
ALLOW_NAN_FILES = {
    "results/sensor_eval.json",
    "results/sensor_s6_final.json",
    "results/sensor_s6_selection.json",
}


def _committed_result_files(suffix: str) -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files", f"results/*{suffix}", f"results/**/*{suffix}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line:
            p = ROOT / line
            if p.is_file():
                paths.append(p)
    return sorted(set(paths))


def _assert_finite_json(obj: object, path: Path) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} in {path}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite_json(v, path)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite_json(v, path)


def test_all_committed_json_results_parse_and_are_finite() -> None:
    json_files = _committed_result_files(".json")
    assert len(json_files) > 0, "Expected committed JSON result files"
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT).as_posix()
        if rel not in ALLOW_NAN_FILES:
            _assert_finite_json(data, path)


def test_per_config_json_files_have_required_summary_keys() -> None:
    dir_required_keys = {
        "online": {"estimator", "pattern", "dwell", "seeds", "per_seed", "online"},
        "online2": {"estimator", "pattern", "dwell", "beta", "noise_free", "seeds", "per_seed", "online"},
        "param": {"estimator", "dwell", "kind", "seeds", "per_seed"},
        "shield": {"estimator", "dwell", "mu", "n", "seeds", "per_seed", "summary"},
    }
    for subdir, required_keys in dir_required_keys.items():
        folder = RESULTS_DIR / subdir
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.json"))
        assert len(files) > 0, f"Expected JSON files in {folder}"
        for path in files:
            if path.name.startswith("references"):
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            missing = required_keys - set(data.keys())
            assert not missing, f"{path.relative_to(ROOT)} missing keys: {sorted(missing)}"


def test_all_committed_markdown_tables_have_consistent_columns() -> None:
    md_files = _committed_result_files(".md")
    assert len(md_files) > 0, "Expected committed Markdown result files"
    for path in md_files:
        lines = path.read_text(encoding="utf-8").splitlines()
        in_table = False
        expected_cols = 0
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                assert "||" not in stripped, (
                    f"{path.relative_to(ROOT)}:{idx} has joined table cells '||'"
                )
                cols = len(stripped.split("|")) - 2
                if not in_table:
                    in_table = True
                    expected_cols = cols
                else:
                    assert cols == expected_cols, (
                        f"{path.relative_to(ROOT)}:{idx} has {cols} columns, expected {expected_cols}"
                    )
            else:
                in_table = False
                expected_cols = 0
