#!/usr/bin/env python3
"""Fail unless mounted Infinigen Python and installed native modules coexist."""

from __future__ import annotations

import importlib
import os
from pathlib import Path


def _environment_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is required")
    return Path(value).resolve(strict=True)


def _require_source_module(module, overlay: Path, source: Path) -> None:
    unresolved = Path(module.__file__).absolute()
    resolved = unresolved.resolve(strict=True)
    if not unresolved.is_relative_to(overlay) or not resolved.is_relative_to(source):
        raise RuntimeError(
            f"mounted Python resolved outside the dev overlay/source: {unresolved} -> {resolved}"
        )


def main() -> int:
    overlay = _environment_path("PERPETUA_INFINIGEN_DEV_OVERLAY")
    source = _environment_path("PERPETUA_INFINIGEN_DEV_SOURCE")
    installed = _environment_path("PERPETUA_INFINIGEN_INSTALLED_ROOT")

    infinigen = importlib.import_module("infinigen")
    infinigen2 = importlib.import_module("infinigen2")
    infinigen_examples = importlib.import_module("infinigen_examples")
    marching_cubes = importlib.import_module("infinigen.terrain.marching_cubes")
    ctype_util = importlib.import_module("infinigen.terrain.utils.ctype_util")
    for module in (infinigen, infinigen2, infinigen_examples, ctype_util):
        _require_source_module(module, overlay, source)

    native_origin = Path(marching_cubes.__file__).resolve(strict=True)
    if not native_origin.is_relative_to(installed):
        raise RuntimeError(f"marching-cubes extension is not image-built: {native_origin}")
    fast_noise = overlay / "infinigen/terrain/lib/cpu/utils/FastNoiseLite.so"
    if not fast_noise.is_symlink() or not fast_noise.resolve(strict=True).is_relative_to(
        installed
    ):
        raise RuntimeError(f"terrain native library is not image-built: {fast_noise}")
    ctype_util.load_cdll("terrain/lib/cpu/utils/FastNoiseLite.so")

    print(
        "Perpetua Infinigen dev overlay verified: mounted Python with installed native extensions"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
