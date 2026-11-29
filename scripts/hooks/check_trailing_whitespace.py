"""Check and fix trailing whitespace in text files."""

from __future__ import annotations

import argparse
import sys


def check_and_fix_file(filename: str, fix: bool = True) -> bool:
    try:
        with open(filename, "rb") as f:
            content = f.read()
    except OSError:
        return False

    lines = content.split(b"\n")
    modified = False
    new_lines = []
    for line in lines:
        stripped = line.rstrip(b"\r")
        r_stripped = stripped.rstrip(b" \t")
        if r_stripped != stripped:
            modified = True
            line = r_stripped + (b"\r" if line.endswith(b"\r") else b"")
        new_lines.append(line)

    if modified and fix:
        with open(filename, "wb") as f:
            f.write(b"\n".join(new_lines))

    return modified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-fix", action="store_true", help="Do not fix files, only report")
    parser.add_argument("filenames", nargs="*", help="Files to check")
    args = parser.parse_args(argv)

    failed = False
    for filename in args.filenames:
        if check_and_fix_file(filename, fix=not args.no_fix):
            print(f"Fixing trailing whitespace: {filename}")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
