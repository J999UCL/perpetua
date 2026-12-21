"""Generate native Infinigen indoor environments with bounded parallelism."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

EVENT_PREFIX = "PERPETUA_ENV_PROGRESS "
ROOM_TYPES = ("LivingRoom", "Bedroom", "Kitchen", "DiningRoom", "Bathroom")


def _scene_specs(
    *,
    count: int,
    seed_start: int,
    room_types: tuple[str, ...],
    output_root: Path,
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "scene_index": index,
            "seed": seed_start + index - 1,
            "room_type": (
                None if not room_types else room_types[(index - 1) % len(room_types)]
            ),
            "output": str(output_root / f"scene_{index:02d}"),
        }
        for index in range(1, count + 1)
    )


def _write_json(path: Path, document: dict[str, object]) -> None:
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _event(line: str) -> dict[str, object] | None:
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        value = json.loads(line.removeprefix(EVENT_PREFIX))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Queue environment-only Infinigen indoor scene generation."
    )
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--seed-start", required=True, type=int)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--room-type",
        choices=ROOM_TYPES,
        action="append",
        default=[],
        help="Repeat to cycle scenes evenly through multiple room presets.",
    )
    parser.add_argument("--room-area-m2", type=float)
    parser.add_argument("--use-stock-doors", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Maximum number of independent Blender scene generators to run at once.",
    )
    parser.add_argument(
        "--max-attempts-per-scene",
        type=int,
        default=5,
        help="Maximum deterministic seed attempts for each requested scene.",
    )
    arguments = parser.parse_args()

    if arguments.count < 1:
        raise ValueError("count must be positive")
    if arguments.workers < 1:
        raise ValueError("workers must be positive")
    if arguments.max_attempts_per_scene < 1:
        raise ValueError("max-attempts-per-scene must be positive")
    if arguments.room_area_m2 is not None and not arguments.room_type:
        raise ValueError("room-area-m2 requires room-type")
    blender = arguments.blender.resolve(strict=True)
    root = arguments.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    status_path = root / "progress.json"
    runner = Path(__file__).with_name("blender_generate_indoor_environment.py")
    specs = _scene_specs(
        count=arguments.count,
        seed_start=arguments.seed_start,
        room_types=tuple(arguments.room_type),
        output_root=root,
    )
    _write_json(
        root / "suite_manifest.json",
        {
            "schema_version": 1,
            "scene_count": arguments.count,
            "room_types": list(arguments.room_type),
            "room_area_m2": arguments.room_area_m2,
            "use_stock_doors": arguments.use_stock_doors,
            "scenes": list(specs),
        },
    )

    progress_lock = threading.Lock()
    scene_statuses: dict[int, dict[str, object]] = {
        int(spec["scene_index"]): {
            "status": "pending",
            **spec,
            "attempt": 0,
            "max_attempts": arguments.max_attempts_per_scene,
            "failed_attempts": [],
            "scene_percent": 0.0,
        }
        for spec in specs
    }

    def write_progress() -> None:
        states = list(scene_statuses.values())
        failed = any(state["status"] == "failed" for state in states)
        complete = sum(state["status"] == "completed" for state in states)
        running = sum(state["status"] == "running" for state in states)
        _write_json(
            status_path,
            {
                "status": (
                    "failed"
                    if failed
                    else "completed" if complete == arguments.count else "running"
                ),
                "scene_count": arguments.count,
                "workers": arguments.workers,
                "completed_scenes": complete,
                "running_scenes": running,
                "scenes": states,
            },
        )

    def update_scene(index: int, **changes: object) -> None:
        with progress_lock:
            scene_statuses[index].update(changes)
            write_progress()

    def run_scene(index: int) -> int:
        output = root / f"scene_{index:02d}"
        room_type = scene_statuses[index]["room_type"]
        logs = root / "logs"
        failed_root = root / "failed_attempts"
        logs.mkdir(exist_ok=True)
        failed_root.mkdir(exist_ok=True)

        for attempt in range(1, arguments.max_attempts_per_scene + 1):
            seed = arguments.seed_start + (attempt - 1) * arguments.count + index - 1
            log_path = logs / (
                f"scene_{index:02d}_attempt_{attempt:02d}_seed_{seed}.log"
            )
            update_scene(
                index,
                status="running",
                seed=seed,
                attempt=attempt,
                scene_percent=0.0,
                log=str(log_path),
            )
            print(
                f"scene {index}/{arguments.count} | attempt "
                f"{attempt}/{arguments.max_attempts_per_scene} | 0.0% | "
                f"starting | seed={seed}",
                flush=True,
            )

            command = [
                str(blender),
                "--background",
                "--python-exit-code",
                "1",
                "--python-use-system-env",
                "--python",
                str(runner),
                "--",
                "--output-dir",
                str(output),
                "--seed",
                str(seed),
            ]
            if room_type is not None:
                command.extend(("--room-type", str(room_type)))
            if arguments.room_area_m2 is not None:
                command.extend(("--room-area-m2", str(arguments.room_area_m2)))
            if arguments.use_stock_doors:
                command.append("--use-stock-doors")

            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    event = _event(line.rstrip("\n"))
                    if event is None:
                        continue
                    update_scene(index, **event)
                    stage = str(event.get("stage", event["event"]))
                    percent = float(event.get("scene_percent", 0.0))
                    print(
                        f"scene {index}/{arguments.count} | attempt "
                        f"{attempt}/{arguments.max_attempts_per_scene} | "
                        f"{percent:5.1f}% | {stage}",
                        flush=True,
                    )
                return_code = process.wait()

            if return_code == 0:
                update_scene(
                    index,
                    status="completed",
                    scene_percent=100.0,
                    exit_code=0,
                )
                print(
                    f"scene {index}/{arguments.count} | attempt {attempt} | "
                    "100.0% | scene completed",
                    flush=True,
                )
                return 0

            failed_output = failed_root / (
                f"scene_{index:02d}_attempt_{attempt:02d}_seed_{seed}"
            )
            if output.exists():
                if failed_output.exists():
                    shutil.rmtree(failed_output)
                shutil.move(str(output), failed_output)
            with progress_lock:
                failures = list(scene_statuses[index]["failed_attempts"])
            failures.append(
                {
                    "attempt": attempt,
                    "seed": seed,
                    "exit_code": return_code,
                    "log": str(log_path),
                    "output": str(failed_output),
                }
            )
            update_scene(index, failed_attempts=failures, exit_code=return_code)
            print(
                f"scene {index}/{arguments.count} | attempt {attempt} failed | "
                f"seed={seed} | see {log_path}",
                flush=True,
            )

        update_scene(index, status="failed")
        print(
            f"scene {index}/{arguments.count} | failed after "
            f"{arguments.max_attempts_per_scene} attempts",
            flush=True,
        )
        return 1

    with progress_lock:
        write_progress()

    next_index = 1
    failed = False
    futures: dict[Future[int], int] = {}
    with ThreadPoolExecutor(max_workers=min(arguments.workers, arguments.count)) as executor:
        while next_index <= arguments.count and len(futures) < arguments.workers:
            futures[executor.submit(run_scene, next_index)] = next_index
            next_index += 1

        while futures:
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                index = futures.pop(future)
                return_code = future.result()
                failed = failed or return_code != 0
                if not failed and next_index <= arguments.count:
                    futures[executor.submit(run_scene, next_index)] = next_index
                    next_index += 1
            # Once a scene fails, let already running scenes finish but do not launch more.

    if failed:
        return 1
    print(f"queue completed | {arguments.count}/{arguments.count} scenes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
