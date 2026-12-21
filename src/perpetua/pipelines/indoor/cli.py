"""Command line for the config-driven indoor pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import load_indoor_manifest_config
from .pipeline import run_indoor_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perpetua indoor run",
        description="Run an indoor manifest in the deployed runtime.",
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--runtime-profile", default="deployed")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="disable the live Rich pipeline dashboard",
    )
    return parser


def script_arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(script_arguments(argv))
    try:
        run_root = arguments.run_root.expanduser().resolve()
        run_root.mkdir(parents=True, exist_ok=True)
        manifest = arguments.manifest.expanduser().resolve(strict=True)
        (run_root / "launch_manifest.json").write_text(
            json.dumps(
                {
                    "manifest": str(manifest),
                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    "overrides": list(arguments.overrides),
                    "runtime_profile": arguments.runtime_profile,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        result = run_indoor_pipeline(
            load_indoor_manifest_config(
                manifest,
                run_root=run_root,
                overrides=tuple(arguments.overrides),
                runtime_profile=arguments.runtime_profile,
            ),
            dashboard=not arguments.no_dashboard,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "run_root": str(result.run_root),
                "stage_outputs": {
                    name: str(path)
                    for name, path in sorted(result.stage_outputs.items())
                },
                "package": (
                    None if result.package is None else str(result.package.root)
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main", "script_arguments"]
