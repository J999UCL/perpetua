#!/usr/bin/env python3
"""Reproduce or verify the frozen Python 3.11/Linux runtime lock."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "runtime" / "python-requirements.in"
LOCK = ROOT / "runtime" / "python-requirements.lock"
BUILD_CONSTRAINTS = ROOT / "runtime" / "build-constraints.txt"
UV_VERSION = "0.9.27"
COMPILE_COMMAND = (
    "scripts/update_python_requirements_lock.py --write"
)


def _command(output: Path) -> list[str]:
    return [
        "uv",
        "pip",
        "compile",
        str(INPUT.relative_to(ROOT)),
        "--output-file",
        str(output),
        "--python-version",
        "3.11",
        "--python-platform",
        "x86_64-manylinux_2_28",
        "--torch-backend",
        "cu121",
        "--generate-hashes",
        "--custom-compile-command",
        COMPILE_COMMAND,
        "--build-constraints",
        str(BUILD_CONSTRAINTS.relative_to(ROOT)),
        "--upgrade",
    ]


def _require_uv() -> None:
    completed = subprocess.run(
        ["uv", "--version"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    expected = f"uv {UV_VERSION}"
    version_fields = completed.stdout.strip().split()
    if (
        completed.returncode
        or len(version_fields) < 2
        or version_fields[:2] != ["uv", UV_VERSION]
    ):
        actual = completed.stdout.strip() or completed.stderr.strip() or "unavailable"
        raise RuntimeError(f"lock generation requires {expected}; found {actual}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace the checked-in lock instead of only verifying it",
    )
    args = parser.parse_args()
    _require_uv()

    if args.write:
        completed = subprocess.run(_command(LOCK), cwd=ROOT, check=False)
        return completed.returncode

    with tempfile.TemporaryDirectory(prefix="perpetua-python-lock-") as temporary:
        candidate = Path(temporary) / LOCK.name
        completed = subprocess.run(
            _command(candidate), cwd=ROOT, check=False, capture_output=True, text=True
        )
        if completed.returncode:
            sys.stderr.write(completed.stderr)
            return completed.returncode
        if candidate.read_bytes() != LOCK.read_bytes():
            print(
                "runtime/python-requirements.lock is stale; run "
                "scripts/update_python_requirements_lock.py --write",
                file=sys.stderr,
            )
            return 1
    print("runtime/python-requirements.lock is reproducible")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
