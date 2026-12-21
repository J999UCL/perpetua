"""Repository-owned command router for the complete data-generation workflow."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

COMMAND_MODULES = {
    "batch": "perpetua.pipelines.batch_cli",
    "classify-bedlam-wardrobe": "perpetua.pipelines.shared.wardrobe_classifier_cli",
    "run": "perpetua.pipelines.run_cli",
    "render": "perpetua.pipelines.shared.render.cli",
    "track": "perpetua.pipelines.shared.tracking.cli",
    "package": "perpetua.pipelines.shared.package",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perpetua",
        description=(
            "Generate validated indoor scenes, render them, and package "
            "point tracks."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=tuple(COMMAND_MODULES),
        help="pipeline operation to run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one source-owned command without importing unrelated pipelines."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not arguments or arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    namespace = parser.parse_args(arguments[:1])
    assert namespace.command is not None
    module = importlib.import_module(COMMAND_MODULES[namespace.command])
    return int(module.main(arguments[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["COMMAND_MODULES", "main"]
