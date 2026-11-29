"""Check and fix end-of-file newline in text files."""

from __future__ import annotations

import argparse
import sys


def check_and_fix_file(filename: str, fix: bool = True) -> bool:
    try:
        with open(filename, "rb") as f:
            content = f.read()
    except OSError:
        return False

    if not content:
        return False

    if content.endswith(b"\n"):
        return False

    if fix:
        with open(filename, "wb") as f:
            f.write(content + b"\n")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-fix", action="store_true", help="Do not fix files, only report")
    parser.add_argument("filenames", nargs="*", help="Files to check")
    args = parser.parse_args(argv)

    failed = False
    for filename in args.filenames:
        if check_and_fix_file(filename, fix=not args.no_fix):
            print(f"Fixing end of file: {filename}")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
