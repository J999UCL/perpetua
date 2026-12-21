#!/usr/bin/env python3
"""Prepare the container-local Infinigen development source overlay."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from perpetua.dev_source_overlay import prepare_overlay


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _, _, native_count = prepare_overlay(args.output)
    print(f"Prepared Infinigen dev overlay with {native_count} native artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
