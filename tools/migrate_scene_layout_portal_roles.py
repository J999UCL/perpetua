#!/usr/bin/env python3
"""Add explicit physical portal roles to pre-role scene layout sidecars."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from perpetua.contracts.scene_layout import (
    classify_portal_connection,
    load_scene_layout,
)


def migrate(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    for portal in document["portals"]:
        if "connection_kind" in portal:
            continue
        portal["connection_kind"] = classify_portal_connection(
            portal["id"],
            portal["connector_type"],
        )
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    load_scene_layout(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_layout", nargs="+", type=Path)
    arguments = parser.parse_args()
    for path in arguments.scene_layout:
        migrate(path)


if __name__ == "__main__":
    main()
