"""Ratchet test for API docstrings and reference generator."""

from __future__ import annotations

import json

from scripts.generate_api_reference import (
    BASELINE_PATH,
    OUTPUT_PATH,
    collect_api_data,
    generate_markdown,
)


def test_api_reference_generation():
    modules_data, undocumented = collect_api_data()
    assert len(modules_data) >= 15
    md = generate_markdown(modules_data, len(undocumented))
    assert "# API Reference" in md
    assert "src.environment" in md
    assert "RadiationEnv" in md


def test_docstring_ratchet():
    """Ratchet test: undocumented public functions/classes must not exceed committed baseline."""
    assert BASELINE_PATH.exists(), f"Baseline file missing: {BASELINE_PATH}"
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    max_allowed = baseline["max_undocumented_count"]

    _, undocumented = collect_api_data()
    assert len(undocumented) <= max_allowed, (
        f"Found {len(undocumented)} undocumented public functions/classes, "
        f"exceeding committed baseline of {max_allowed}: {undocumented}"
    )


def test_api_reference_file_exists():
    assert OUTPUT_PATH.exists()
    content = OUTPUT_PATH.read_text(encoding="utf-8")
    assert len(content) > 500
