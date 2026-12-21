"""Build and activate a live Infinigen tree with image-owned native artifacts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .errors import RuntimeContractError

TOP_LEVEL_PACKAGES = frozenset({"infinigen", "infinigen2", "infinigen_examples"})
NATIVE_SUFFIXES = frozenset({".o", ".so"})
NATIVE_EXECUTABLES = frozenset({"infinigen/datagen/customgt/build/customgt"})


def _validate_roots(source_root: Path, native_root: Path) -> None:
    for package in TOP_LEVEL_PACKAGES:
        if not (source_root / package).is_dir():
            raise RuntimeContractError(
                f"mounted Infinigen source is missing package {package}: {source_root}"
            )
        if not (native_root / package).is_dir():
            raise RuntimeContractError(
                f"image native root is missing package {package}: {native_root}"
            )


def _link_source_tree(source_root: Path, destination: Path) -> None:
    for directory, names, filenames in os.walk(source_root):
        names[:] = sorted(name for name in names if name != "__pycache__")
        source_directory = Path(directory)
        relative_directory = source_directory.relative_to(source_root)
        target_directory = destination / relative_directory
        target_directory.mkdir(parents=True, exist_ok=True)
        for filename in sorted(filenames):
            source = source_directory / filename
            if source.suffix in NATIVE_SUFFIXES or filename.endswith(".pyc"):
                continue
            (target_directory / filename).symlink_to(source)


def _link_gin_package(source_root: Path, destination: Path) -> None:
    for directory, names, filenames in os.walk(source_root):
        names.sort()
        source_directory = Path(directory)
        target_directory = destination / source_directory.relative_to(source_root)
        target_directory.mkdir(parents=True, exist_ok=True)
        (target_directory / "__init__.py").touch()
        for filename in sorted(filenames):
            source = source_directory / filename
            target = target_directory / filename
            if target.exists() or target.is_symlink():
                continue
            target.symlink_to(source)


def _link_native_tree(native_root: Path, destination: Path) -> int:
    linked = 0
    for package in sorted(TOP_LEVEL_PACKAGES):
        package_root = native_root / package
        for source in sorted(path for path in package_root.rglob("*") if path.is_file()):
            relative = source.relative_to(native_root)
            if (
                source.suffix not in NATIVE_SUFFIXES
                and relative.as_posix() not in NATIVE_EXECUTABLES
            ):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(source)
            linked += 1
    if linked == 0:
        raise RuntimeContractError(
            f"image native root contains no Infinigen native artifacts: {native_root}"
        )
    return linked


def prepare_infinigen_overlay(
    source_repository: str | Path,
    native_root: str | Path,
    destination: str | Path,
) -> int:
    """Create a fresh symlink overlay and return its native artifact count."""

    source = Path(source_repository).expanduser().resolve(strict=True) / "src"
    native = Path(native_root).expanduser().resolve(strict=True)
    target = Path(destination).expanduser().resolve()
    _validate_roots(source, native)
    target.mkdir(parents=True, exist_ok=False)
    target.chmod(0o755)
    _link_source_tree(source, target)
    config_root = source / "infinigen_examples" / "configs_nature"
    if not config_root.is_dir():
        raise RuntimeContractError(
            f"mounted Infinigen source is missing nature configs: {config_root}"
        )
    _link_gin_package(config_root, target / "configs_nature")
    return _link_native_tree(native, target)


def live_python_paths() -> tuple[Path, Path]:
    """Resolve the preflight-created live pipeline and Infinigen Python roots."""

    pipeline_root = Path(
        os.environ.get("PERPETUA_PIPELINE_SOURCE_ROOT", "/workspace/perpetua")
    ).expanduser().resolve(strict=True)
    identity_path = Path(
        os.environ.get("PERPETUA_RUNTIME_IDENTITY", "/run/perpetua/runtime-identity.json")
    ).expanduser().resolve(strict=True)
    overlay = identity_path.parent / "infinigen-overlay"
    overlay = overlay.resolve(strict=True)
    pipeline_python = (pipeline_root / "src").resolve(strict=True)
    return pipeline_python, overlay


def activate_live_python_paths() -> tuple[Path, Path]:
    """Prepend live roots to this process and to child-process PYTHONPATH."""

    pipeline_python, overlay = live_python_paths()
    paths = (str(pipeline_python), str(overlay))
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    existing = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
    os.environ["PYTHONPATH"] = os.pathsep.join([*paths, *[item for item in existing if item not in paths]])
    return pipeline_python, overlay


__all__ = [
    "activate_live_python_paths",
    "live_python_paths",
    "prepare_infinigen_overlay",
]
