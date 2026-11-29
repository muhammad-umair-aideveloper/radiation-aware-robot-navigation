"""Unit tests for the reproduction guide generator."""

from __future__ import annotations

from scripts.generate_reproduction_guide import OUTPUT_PATH, STUDIES, generate_reproduction_markdown


def test_generate_reproduction_markdown():
    content = generate_reproduction_markdown()
    assert "# Study Reproduction Guide" in content
    assert "## Study Reproduction Matrix (S1 to S14)" in content
    assert len(STUDIES) == 14
    for s in STUDIES:
        assert f"**{s['id']}**" in content
        assert s["name"] in content
        assert s["command"] in content


def test_reproduction_file_exists():
    assert OUTPUT_PATH.exists()
    text = OUTPUT_PATH.read_text(encoding="utf-8")
    assert len(text) > 1000
    assert "S1" in text
    assert "S14" in text
    assert "Golden reference test suite" in text
