#!/usr/bin/env python3
"""Run the repository's supported test profiles."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Result:
    name: str
    status: str
    seconds: float = 0.0


PREFLIGHTS = (
    (
        "Blender/bpy",
        """
import bpy
if tuple(bpy.app.version[:2]) != (4, 2):
    raise RuntimeError(f"expected Blender 4.2, found {bpy.app.version_string}")
print(f"Blender {bpy.app.version_string}")
""",
    ),
    (
        "PyTorch CUDA",
        """
import torch
if torch.__version__.split("+", 1)[0] != "2.5.1":
    raise RuntimeError(f"expected PyTorch 2.5.1, found {torch.__version__}")
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch CUDA is unavailable")
device = torch.cuda.current_device()
torch.empty(1, device=f"cuda:{device}")
torch.cuda.synchronize(device)
print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name(device)}")
""",
    ),
    (
        "Warp CUDA",
        """
import warp as wp
if wp.__version__ != "1.15.0":
    raise RuntimeError(f"expected Warp 1.15.0, found {wp.__version__}")
wp.init()
device = wp.get_device("cuda:0")
if not device.is_cuda:
    raise RuntimeError(f"Warp device is not CUDA: {device}")
wp.zeros(1, dtype=wp.float32, device=device)
wp.synchronize_device(device)
print(f"Warp {wp.__version__} on {device}")
""",
    ),
)


def run_command(name: str, command: Sequence[str]) -> Result:
    print(f"\n== {name} ==", flush=True)
    started = time.monotonic()
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return Result(
        name=name,
        status="PASS" if completed.returncode == 0 else "FAIL",
        seconds=time.monotonic() - started,
    )


def run_pytest(name: str, path: str) -> Result:
    return run_command(
        name,
        (sys.executable, "-m", "pytest", "-ra", path),
    )


def print_summary(results: Sequence[Result]) -> None:
    print("\nTest summary")
    for result in results:
        duration = f" ({result.seconds:.1f}s)" if result.status != "NOT RUN" else ""
        print(f"  {result.name:<18} {result.status}{duration}")


def run_profile(profile: str) -> int:
    if profile == "cpu":
        result = run_pytest("cpu", "tests/cpu")
        print_summary((result,))
        return 0 if result.status == "PASS" else 1

    cpu = run_pytest("cpu", "tests/cpu")
    results: list[Result] = [cpu]
    if cpu.status == "FAIL":
        results.extend(
            Result(name=tier, status="NOT RUN")
            for tier in ("native", "gpu")
        )
        print_summary(results)
        return 1

    for name, probe in PREFLIGHTS:
        result = run_command(
            f"preflight: {name}",
            (sys.executable, "-c", probe),
        )
        results.append(result)
        if result.status == "FAIL":
            results.extend(
                Result(name=tier, status="NOT RUN")
                for tier in ("native", "gpu")
            )
            print_summary(results)
            return 1

    for index, (name, path) in enumerate(
        (
            ("native", "tests/native"),
            ("gpu", "tests/gpu"),
        )
    ):
        result = run_pytest(name, path)
        results.append(result)
        if result.status == "FAIL":
            results.extend(
                Result(name=tier, status="NOT RUN")
                for tier, _ in (
                    ("native", "tests/native"),
                    ("gpu", "tests/gpu"),
                )[index + 1 :]
            )
            print_summary(results)
            return 1

    print_summary(results)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cpu", "cpu-gpu"))
    arguments = parser.parse_args(argv)
    return run_profile(arguments.profile)


if __name__ == "__main__":
    raise SystemExit(main())
