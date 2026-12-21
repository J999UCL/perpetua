"""Strict loaders for shared rendering and tracking configuration."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


def load_stage_config(
    path: Path,
    section: str,
    allowed: set[str],
    *,
    overrides: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load one shared post-processing config with exactly one TOML table."""

    document = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {section}:
        raise ValueError(f"{section} config must contain only [{section}]")
    table = document[section]
    if not isinstance(table, dict):
        raise ValueError(f"[{section}] must be a table")
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValueError(f"unknown {section} setting(s): {', '.join(unknown)}")
    result = dict(table)
    prefix = f"{section}."
    for override in overrides:
        if not override.startswith(prefix) or "=" not in override:
            continue
        key, value_text = override[len(prefix) :].split("=", 1)
        if key not in result:
            raise ValueError(f"override path does not exist: {section}.{key!r}")
        try:
            result[key] = tomllib.loads(f"value = {value_text}")["value"]
        except tomllib.TOMLDecodeError as error:
            raise ValueError(
                f"invalid TOML override value for {section}.{key!r}"
            ) from error
    return result


__all__ = ["load_stage_config"]
