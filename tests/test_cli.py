"""Unit tests for unified CLI entry point."""

from __future__ import annotations

import pytest

from src.cli import STUDY_REGISTRY, main


def test_cli_list_studies(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["list"])
    assert code == 0
    captured = capsys.readouterr().out
    assert "S1" in captured
    assert "S14" in captured
    for i in range(1, 15):
        assert f"S{i}" in captured
    assert len(STUDY_REGISTRY) == 14


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr().out
    assert "radiation-nav" in captured
    assert "list" in captured
    assert "demo" in captured


def test_cli_invalid_command() -> None:
    with pytest.raises(SystemExit):
        main(["invalid-command-xyz"])
