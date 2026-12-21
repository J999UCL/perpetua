#!/usr/bin/env python3
"""Generate the five canonical Infinigen layout navigation PNGs."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOM_TYPES = ("LivingRoom", "Bedroom", "Bathroom", "DiningRoom", "Kitchen")
PNG_NAMES = {
    "LivingRoom": "living_room.png",
    "Bedroom": "bedroom.png",
    "Bathroom": "bathroom.png",
    "DiningRoom": "dining_room.png",
    "Kitchen": "kitchen.png",
}


def _preset_seed(suite_seed: int, room_type: str) -> int:
    payload = f"{suite_seed}:{room_type}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run-adam", action="store_true")
    parser.add_argument("--adam-device", default="cpu")
    parser.add_argument(
        "--route-config",
        type=Path,
        default=Path("configs/defaults/indoor/route/adam-4actors.toml"),
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        raise ValueError("workers must be positive")

    blender = arguments.blender.resolve(strict=True)
    output = arguments.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    route_config = arguments.route_config.resolve(strict=True)
    worker = Path(__file__).with_name(
        "blender_visualize_indoor_layout_navigation.py"
    )

    def run(room_type: str) -> None:
        room_output = output / room_type.lower()
        png = output / PNG_NAMES[room_type]
        adam_png = output / f"{png.stem}_adam.png"
        log = output / f"{room_type.lower()}.log"
        command = [
            str(blender),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-use-system-env",
            "--python",
            str(worker),
            "--",
            "--output-dir",
            str(room_output),
            "--output-png",
            str(png),
            "--seed",
            str(_preset_seed(arguments.seed, room_type)),
            "--frames",
            str(arguments.frames),
            "--room-type",
            room_type,
            "--route-config",
            str(route_config),
        ]
        if arguments.run_adam:
            command.extend(
                (
                    "--run-adam",
                    "--adam-output-png",
                    str(adam_png),
                    "--adam-device",
                    arguments.adam_device,
                )
            )
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if not png.is_file() or png.stat().st_size == 0:
            raise RuntimeError(f"layout preview did not produce {png}")
        if arguments.run_adam and (
            not adam_png.is_file() or adam_png.stat().st_size == 0
        ):
            raise RuntimeError(f"Adam preview did not produce {adam_png}")

    with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        tuple(executor.map(run, ROOM_TYPES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
