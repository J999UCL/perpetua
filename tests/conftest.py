"""Shared test-only environment setup."""

import os
from pathlib import Path


def pytest_configure() -> None:
    fixture_root = Path(__file__).parent / "fixtures" / "bedlam"
    os.environ.setdefault("PERPETUA_BEDLAM_TEXTURE_ROOT", str(fixture_root))
