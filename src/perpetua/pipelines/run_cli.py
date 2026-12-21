"""Public command line for a complete composed pipeline manifest."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .run import run_manifest


def _arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="perpetua run",
        description="Run one composed indoor scene through tracking.",
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--runtime-profile", default="deployed")
    parser.add_argument("--manifest-config-base", type=Path)
    parser.add_argument(
        "--resolved-seed-source",
        choices=("random", "explicit"),
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--record-progress", action="store_true")
    parser.add_argument("--no-dashboard", action="store_true")
    arguments = parser.parse_args(_arguments(argv))
    try:
        options = dict(
            run_root=arguments.run_root,
            overrides=tuple(arguments.overrides),
            runtime_profile=arguments.runtime_profile,
            dashboard=not arguments.no_dashboard,
            resume_checkpoint=arguments.resume_checkpoint,
        )
        if arguments.manifest_config_base is not None:
            options["manifest_config_base"] = arguments.manifest_config_base
        if arguments.resolved_seed_source is not None:
            options["resolved_seed_source"] = arguments.resolved_seed_source
        if arguments.record_progress:
            options["record_progress"] = True
        result = run_manifest(arguments.manifest, **options)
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
                "scene_package": (
                    None
                    if result.scene_package is None
                    else str(result.scene_package.root)
                ),
                "render_root": None if result.render_root is None else str(result.render_root),
                "tracking_root": None if result.tracking_root is None else str(result.tracking_root),
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = ["main"]
