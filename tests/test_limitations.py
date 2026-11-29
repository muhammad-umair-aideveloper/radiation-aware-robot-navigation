"""Unit tests for the consolidated limitations generator."""

from __future__ import annotations

from scripts.generate_limitations import OUTPUT_PATH, THEMES, generate_limitations_markdown


def test_generate_limitations_markdown():
    content = generate_limitations_markdown()
    assert "# Consolidated Reviewer Limitations" in content
    for theme in THEMES:
        assert f"## {theme['title']}" in content
        for item in theme["items"]:
            assert item["claim"] in content


def test_limitations_file_exists():
    assert OUTPUT_PATH.exists()
    text = OUTPUT_PATH.read_text(encoding="utf-8")
    assert len(text) > 1000
    assert "Model Realism" in text
    assert "AI Assistance and Verification" in text
