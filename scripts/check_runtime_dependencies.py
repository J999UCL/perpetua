#!/usr/bin/env python3
"""Check the runtime dependency graph with one audited bpy metadata exception."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import platform
import subprocess
import sys
from email.parser import Parser
from typing import Sequence


class RuntimeDependencyError(RuntimeError):
    """The installed runtime is inconsistent with its locked environment."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpy-version", required=True)
    parser.add_argument("--python-abi", required=True)
    parser.add_argument("--target-platform", required=True)
    parser.add_argument("--known-bpy-wheel-tag", required=True)
    return parser


def _verify_target(*, python_abi: str, target_platform: str) -> None:
    actual_abi = f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.implementation.name != "cpython" or actual_abi != python_abi:
        raise RuntimeDependencyError(
            f"expected CPython {python_abi}; found {sys.implementation.name} {actual_abi}"
        )

    try:
        target_system, target_architecture = target_platform.split("/", maxsplit=1)
    except ValueError as error:
        raise RuntimeDependencyError(
            f"invalid target platform {target_platform!r}"
        ) from error
    architecture_aliases = {"amd64": "x86_64", "arm64": "aarch64"}
    expected_machine = architecture_aliases.get(target_architecture, target_architecture)
    actual_system = platform.system().lower()
    actual_machine = architecture_aliases.get(platform.machine(), platform.machine())
    if (actual_system, actual_machine) != (target_system, expected_machine):
        raise RuntimeDependencyError(
            "target platform mismatch: "
            f"expected {target_platform}; found {actual_system}/{actual_machine}"
        )


def _verify_bpy(expected_version: str) -> importlib.metadata.Distribution:
    try:
        installed = importlib.metadata.distribution("bpy")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeDependencyError("bpy is not installed") from error
    if installed.version != expected_version:
        raise RuntimeDependencyError(
            f"expected bpy {expected_version}; found {installed.version}"
        )

    try:
        bpy = importlib.import_module("bpy")
        app_version = tuple(bpy.app.version[:3])
        expected_app_version = tuple(int(part) for part in expected_version.split("."))
    except (AttributeError, ImportError, TypeError, ValueError) as error:
        raise RuntimeDependencyError(f"could not import locked bpy: {error}") from error
    if app_version != expected_app_version:
        raise RuntimeDependencyError(
            f"expected bpy.app.version {expected_app_version}; found {app_version}"
        )
    return installed


def _wheel_tags(distribution: importlib.metadata.Distribution) -> tuple[str, ...]:
    wheel = distribution.read_text("WHEEL")
    if wheel is None:
        raise RuntimeDependencyError("bpy has no installed WHEEL metadata")
    return tuple(Parser().parsestr(wheel).get_all("Tag", []))


def check_runtime_dependencies(
    *,
    bpy_version: str,
    python_abi: str,
    target_platform: str,
    known_bpy_wheel_tag: str,
) -> None:
    """Validate all requirements, narrowly auditing Blender's stale wheel tag."""

    _verify_target(python_abi=python_abi, target_platform=target_platform)
    bpy_distribution = _verify_bpy(bpy_version)
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode == 0:
        if completed.stderr or completed.stdout.strip() != "No broken requirements found.":
            raise RuntimeDependencyError(
                "pip check returned unexpected success output: "
                f"stdout={completed.stdout!r}, stderr={completed.stderr!r}"
            )
        print(completed.stdout, end="")
        return

    expected_output = f"bpy {bpy_version} is not supported on this platform\n"
    if completed.stdout != expected_output or completed.stderr:
        raise RuntimeDependencyError(
            "pip check failed outside the audited bpy exception: "
            f"stdout={completed.stdout!r}, stderr={completed.stderr!r}"
        )
    tags = _wheel_tags(bpy_distribution)
    if tags != (known_bpy_wheel_tag,):
        raise RuntimeDependencyError(
            "bpy WHEEL metadata no longer matches the audited defect: "
            f"expected {(known_bpy_wheel_tag,)!r}; found {tags!r}"
        )
    print(
        "Dependency graph valid; accepted audited bpy "
        f"{bpy_version} WHEEL metadata tag {known_bpy_wheel_tag}."
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        check_runtime_dependencies(
            bpy_version=args.bpy_version,
            python_abi=args.python_abi,
            target_platform=args.target_platform,
            known_bpy_wheel_tag=args.known_bpy_wheel_tag,
        )
    except RuntimeDependencyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
