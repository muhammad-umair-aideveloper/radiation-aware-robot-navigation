"""Check that no added files exceed the maximum allowed size."""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-kb", type=int, default=10240, help="Max file size in KB (default: 10240 = 10MB)")
    parser.add_argument("filenames", nargs="*", help="Filenames to check")
    args = parser.parse_args(argv)

    max_bytes = args.max_kb * 1024
    too_large = []
    for filename in args.filenames:
        if not os.path.isfile(filename):
            continue
        try:
            size = os.path.getsize(filename)
            if size > max_bytes:
                too_large.append((filename, size))
        except OSError as err:
            print(f"Error checking {filename}: {err}", file=sys.stderr)
            return 1

    if too_large:
        for filename, size in too_large:
            print(f"{filename}: size {size} bytes exceeds limit of {max_bytes} bytes ({args.max_kb} KB)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
