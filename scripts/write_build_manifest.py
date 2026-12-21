#!/usr/bin/env python3
"""Write the dependency/native runtime contract embedded in a Perpetua image."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if SOURCE.is_dir():
    sys.path.insert(0, str(SOURCE))

from perpetua_runtime_support.manifest import validate_build_manifest  # noqa: E402

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _sha256(value: str) -> str:
    normalized = value.strip().lower()
    if SHA256_PATTERN.fullmatch(normalized) is None:
        raise argparse.ArgumentTypeError(
            "digests must be bare lowercase 64-character SHA-256 values"
        )
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime-spec-sha256", required=True, type=_sha256)
    parser.add_argument("--runtime-support-sha256", required=True, type=_sha256)
    parser.add_argument("--python-lock-sha256", required=True, type=_sha256)
    parser.add_argument("--infinigen-native-sha256", required=True, type=_sha256)
    parser.add_argument("--kimodo-input-sha256", required=True, type=_sha256)
    parser.add_argument("--python-version", required=True)
    parser.add_argument("--blender-version", required=True)
    parser.add_argument("--blender-python-version", required=True)
    parser.add_argument("--cuda-version", required=True)
    parser.add_argument("--torch-version", required=True)
    parser.add_argument("--warp-version", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    document = {
        "schema_version": 2,
        "runtime_spec_sha256": args.runtime_spec_sha256,
        "inputs": {
            "runtime_support_sha256": args.runtime_support_sha256,
            "python_lock_sha256": args.python_lock_sha256,
            "infinigen_native_sha256": args.infinigen_native_sha256,
            "kimodo_input_sha256": args.kimodo_input_sha256,
        },
        "runtime": {
            "python": args.python_version,
            "blender": args.blender_version,
            "blender_python": args.blender_python_version,
            "cuda": args.cuda_version,
            "pytorch": args.torch_version,
            "warp": args.warp_version,
        },
    }
    validate_build_manifest(document)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)


if __name__ == "__main__":
    main()
