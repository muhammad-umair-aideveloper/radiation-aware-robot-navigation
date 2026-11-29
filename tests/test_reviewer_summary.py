"""Unit tests for reviewer summary generation script and output file."""

from __future__ import annotations

from scripts.generate_reviewer_summary import OUTPUT_PATH, ROOT, build_reviewer_summary


def test_build_reviewer_summary_content() -> None:
    content = build_reviewer_summary()
    assert "# Reviewer Summary: Radiation-Aware Robot Navigation" in content
    assert "S1" in content
    assert "S2" in content
    assert "S4" in content
    assert "S12" in content
    assert "S13" in content
    assert "LIMITATIONS.md" in content
    assert "REPRODUCTION.md" in content
    assert "Negative and Null Results" in content


def test_reviewer_summary_file_exists() -> None:
    assert OUTPUT_PATH.is_file(), f"{OUTPUT_PATH} must exist"
    content = OUTPUT_PATH.read_text(encoding="utf-8")
    assert len(content.splitlines()) >= 30
    assert (ROOT / "LIMITATIONS.md").exists()
