"""Prepare the writable runtime files required by live source mounts."""

from __future__ import annotations

import os

from .identity import (
    DEFAULT_INFINIGEN_ROOT,
    INFINIGEN_SOURCE_ROOT_ENV,
    runtime_identity_path,
    write_runtime_identity,
)
from .overlay import prepare_infinigen_overlay

NATIVE_ROOT_ENV = "PERPETUA_INFINIGEN_NATIVE_ROOT"
DEFAULT_NATIVE_ROOT = "/opt/perpetua-native/infinigen"


def main() -> int:
    write_runtime_identity()
    prepare_infinigen_overlay(
        os.environ.get(INFINIGEN_SOURCE_ROOT_ENV, DEFAULT_INFINIGEN_ROOT),
        os.environ.get(NATIVE_ROOT_ENV, DEFAULT_NATIVE_ROOT),
        runtime_identity_path().parent / "infinigen-overlay",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
