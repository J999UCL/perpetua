"""Build a development source tree with image-built Infinigen native files."""

from __future__ import annotations

import os
from pathlib import Path

_SOURCE_ENV = "PERPETUA_INFINIGEN_DEV_SOURCE"
_INSTALLED_ENV = "PERPETUA_INFINIGEN_INSTALLED_ROOT"
_TOP_LEVEL_PACKAGES = frozenset({"infinigen", "infinigen2", "infinigen_examples"})
_NATIVE_SUFFIXES = frozenset({".o", ".so"})
_NATIVE_EXECUTABLES = frozenset({"infinigen/datagen/customgt/build/customgt"})


def _roots_from_environment() -> tuple[Path, Path]:
    source_value = os.environ.get(_SOURCE_ENV)
    installed_value = os.environ.get(_INSTALLED_ENV)
    if not source_value or not installed_value:
        raise RuntimeError(f"{_SOURCE_ENV} and {_INSTALLED_ENV} must both be set")

    source_root = Path(source_value).resolve(strict=True)
    installed_root = Path(installed_value).resolve(strict=True)
    for package in _TOP_LEVEL_PACKAGES:
        if not (source_root / package).is_dir():
            raise RuntimeError(f"mounted Infinigen source is missing package {package}")
        if not (installed_root / package).is_dir():
            raise RuntimeError(f"installed Infinigen runtime is missing package {package}")
    return source_root, installed_root


def _link_source_tree(source_root: Path, destination: Path) -> None:
    for directory, names, filenames in os.walk(source_root):
        names[:] = sorted(name for name in names if name != "__pycache__")
        source_directory = Path(directory)
        relative_directory = source_directory.relative_to(source_root)
        target_directory = destination / relative_directory
        target_directory.mkdir(parents=True, exist_ok=True)
        for filename in sorted(filenames):
            source = source_directory / filename
            if source.suffix in _NATIVE_SUFFIXES or filename.endswith(".pyc"):
                continue
            (target_directory / filename).symlink_to(source)


def _link_installed_native(installed_root: Path, destination: Path) -> int:
    linked = 0
    for package in sorted(_TOP_LEVEL_PACKAGES):
        package_root = installed_root / package
        for source in sorted(path for path in package_root.rglob("*") if path.is_file()):
            relative = source.relative_to(installed_root)
            if (
                source.suffix not in _NATIVE_SUFFIXES
                and relative.as_posix() not in _NATIVE_EXECUTABLES
            ):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(source)
            linked += 1
    if linked == 0:
        raise RuntimeError("installed Infinigen runtime contains no native artifacts")
    return linked


def prepare_overlay(destination: Path) -> tuple[Path, Path, int]:
    """Create a symlink tree of mounted Python plus installed native artifacts."""

    source_root, installed_root = _roots_from_environment()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise RuntimeError(f"Infinigen dev overlay is not empty: {destination}")
    destination.chmod(0o755)
    _link_source_tree(source_root, destination)
    native_count = _link_installed_native(installed_root, destination)
    return source_root, installed_root, native_count
