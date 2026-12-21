#!/usr/bin/env python3
"""Partition one fully hashed pip lock into deterministic install layers."""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

PARTITION_FILENAMES = {
    "a-m": "python-requirements-a-m.lock",
    "nvidia": "python-requirements-nvidia.lock",
    "n-s": "python-requirements-n-s.lock",
    "torch": "python-requirements-torch.lock",
    "t-z": "python-requirements-t-z.lock",
}

_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==")
_SHA256 = re.compile(r"--hash=sha256:[0-9a-f]{64}(?:\s*\\)?$")


class PartitionError(RuntimeError):
    """The canonical lock cannot be partitioned without losing integrity."""


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _partition_name(package: str) -> str:
    if package.startswith("nvidia-"):
        return "nvidia"
    if package in {"torch", "triton"}:
        return "torch"
    initial = package[0]
    if "a" <= initial <= "m":
        return "a-m"
    if "n" <= initial <= "s":
        return "n-s"
    if "t" <= initial <= "z":
        return "t-z"
    raise PartitionError(f"unsupported locked package name: {package!r}")


def partition_hashed_requirements(lock_text: str) -> dict[str, str]:
    """Return disjoint hashed requirement files derived from ``lock_text``."""

    blocks: list[tuple[str, list[str]]] = []
    current_name: str | None = None
    current_lines: list[str] = []

    def finish_block() -> None:
        nonlocal current_name, current_lines
        if current_name is None:
            return
        if not any(_SHA256.search(line) for line in current_lines):
            raise PartitionError(f"locked requirement has no SHA-256 hash: {current_name}")
        blocks.append((current_name, current_lines))
        current_name = None
        current_lines = []

    for line in lock_text.splitlines(keepends=True):
        match = _REQUIREMENT.match(line)
        if match is not None:
            finish_block()
            current_name = _canonical_name(match.group(1))
            current_lines = [line]
            continue
        if current_name is None:
            if line.strip() and not line.lstrip().startswith("#"):
                raise PartitionError(f"unexpected content before first requirement: {line!r}")
            continue
        if line.strip() and not (
            line.lstrip().startswith("#") or _SHA256.search(line)
        ):
            raise PartitionError(
                f"unexpected content in locked requirement {current_name}: {line!r}"
            )
        current_lines.append(line)
    finish_block()

    if not blocks:
        raise PartitionError("hashed requirements lock contains no packages")
    names = [name for name, _lines in blocks]
    if len(names) != len(set(names)):
        raise PartitionError("hashed requirements lock contains duplicate package names")

    grouped: dict[str, list[str]] = {name: [] for name in PARTITION_FILENAMES}
    for package, lines in blocks:
        grouped[_partition_name(package)].extend(lines)
    empty = sorted(name for name, lines in grouped.items() if not lines)
    if empty:
        raise PartitionError(f"hashed requirements partitions are empty: {', '.join(empty)}")

    header = (
        "# Generated from runtime/python-requirements.lock at image build time.\n"
        "# Every package remains version-pinned and hash-checked.\n"
    )
    return {name: header + "".join(grouped[name]) for name in PARTITION_FILENAMES}


def write_partitions(lock: Path, output_dir: Path) -> Mapping[str, Path]:
    partitions = partition_hashed_requirements(lock.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, filename in PARTITION_FILENAMES.items():
        destination = output_dir / filename
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_dir, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(partitions[name])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        written[name] = destination
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    write_partitions(args.lock, args.output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, PartitionError) as error:
        raise SystemExit(f"error: {error}") from error
