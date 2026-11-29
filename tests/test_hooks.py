"""Unit tests for custom pre-commit hook scripts."""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripts.hooks.check_eof import check_and_fix_file as check_eof
from scripts.hooks.check_large_files import main as check_large_files_main
from scripts.hooks.check_trailing_whitespace import check_and_fix_file as check_whitespace


def test_check_large_files_within_limit():
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"a" * 1024)
        path = tf.name
    try:
        assert check_large_files_main(["--max-kb", "10", path]) == 0
    finally:
        Path(path).unlink(missing_ok=True)


def test_check_large_files_exceeds_limit():
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"a" * 2048)
        path = tf.name
    try:
        assert check_large_files_main(["--max-kb", "1", path]) == 1
    finally:
        Path(path).unlink(missing_ok=True)


def test_check_whitespace_detects_and_fixes():
    with tempfile.NamedTemporaryFile(delete=False, mode="wb") as tf:
        tf.write(b"hello   \nworld\t\n")
        path = tf.name
    try:
        # Check and fix
        assert check_whitespace(path, fix=True) is True
        # Second check should find no trailing whitespace
        assert check_whitespace(path, fix=False) is False
        with open(path, "rb") as f:
            assert f.read() == b"hello\nworld\n"
    finally:
        Path(path).unlink(missing_ok=True)


def test_check_eof_detects_and_fixes():
    with tempfile.NamedTemporaryFile(delete=False, mode="wb") as tf:
        tf.write(b"hello world")
        path = tf.name
    try:
        assert check_eof(path, fix=True) is True
        assert check_eof(path, fix=False) is False
        with open(path, "rb") as f:
            assert f.read() == b"hello world\n"
    finally:
        Path(path).unlink(missing_ok=True)
