"""Run one native Infinigen indoor environment and emit coarse-stage progress."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from infinigen.core.util.pipeline import RandomStageExecutor

from perpetua.pipelines.indoor.environment import (
    generate_indoor_environment,
)
from perpetua.pipelines.indoor.types import IndoorPipelineConfig

COARSE_STAGE_COUNT = 26


def _arguments(argv: Sequence[str] | None = None) -> list[str]:
    values = list(sys.argv[1:] if argv is None else argv)
    return values[values.index("--") + 1 :] if "--" in values else values


def _emit(**event: object) -> None:
    print("PERPETUA_ENV_PROGRESS " + json.dumps(event, sort_keys=True), flush=True)


def _install_stage_progress() -> None:
    original = RandomStageExecutor.run_stage
    completed = 0

    def run_stage(self, name, *args, **kwargs):
        nonlocal completed
        _emit(
            event="stage_started",
            stage=name,
            stage_index=completed + 1,
            stage_count=COARSE_STAGE_COUNT,
            scene_percent=round(100.0 * completed / COARSE_STAGE_COUNT, 1),
        )
        result = original(self, name, *args, **kwargs)
        completed += 1
        _emit(
            event="stage_completed",
            stage=name,
            stage_index=completed,
            stage_count=COARSE_STAGE_COUNT,
            scene_percent=round(100.0 * completed / COARSE_STAGE_COUNT, 1),
        )
        return result

    RandomStageExecutor.run_stage = run_stage


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--room-type",
        choices=("LivingRoom", "Bedroom", "Kitchen", "DiningRoom", "Bathroom"),
    )
    parser.add_argument("--room-area-m2", type=float)
    parser.add_argument("--use-stock-doors", action="store_true")
    arguments = parser.parse_args(_arguments(argv))

    _install_stage_progress()
    _emit(event="scene_started", scene_percent=0.0)
    generate_indoor_environment(
        arguments.output_dir,
        IndoorPipelineConfig(
            seed=arguments.seed,
            room_type=arguments.room_type,
            room_area_m2=arguments.room_area_m2,
            use_stock_doors=arguments.use_stock_doors,
        ),
    )
    _emit(event="scene_completed", scene_percent=100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
