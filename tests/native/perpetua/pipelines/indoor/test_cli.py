from pathlib import Path

from perpetua.pipelines.indoor.cli import build_parser
from perpetua.pipelines.indoor.environment import (
    generate_indoor_environment,
)
from perpetua.pipelines.indoor.types import IndoorPipelineConfig


def _required(tmp_path):
    return [
        "--output-dir",
        str(tmp_path / "package"),
        "--work-dir",
        str(tmp_path / "work"),
        "--blender",
        str(tmp_path / "blender"),
        "--kimodo-python",
        str(tmp_path / "kimodo"),
        "--smplx-addon-zip",
        str(tmp_path / "smplx.zip"),
        "--seed",
        "11",
    ]


def test_indoor_cli_exposes_no_infinigen_generation_tuning(tmp_path):
    arguments = build_parser().parse_args(_required(tmp_path))

    assert not hasattr(arguments, "area_scale")
    assert not hasattr(arguments, "configs")
    assert not hasattr(arguments, "overrides")


def test_native_environment_installs_indoor_hook(monkeypatch, tmp_path):
    from infinigen.core import execute_tasks, init

    observed = {}

    def fake_apply_scene_seed(seed):
        observed["seed"] = seed
        return 17

    monkeypatch.setattr(init, "apply_scene_seed", fake_apply_scene_seed)
    monkeypatch.setattr(
        init,
        "apply_gin_configs",
        lambda **kwargs: observed.update(kwargs),
    )

    def fake_execute_tasks(**kwargs):
        observed.update(kwargs)
        for name in (
            "scene.blend",
            "MaskTag.json",
            "solve_state.json",
            "scene_layout.json",
        ):
            (Path(kwargs["output_folder"]) / name).write_text("{}")

    monkeypatch.setattr(execute_tasks, "main", fake_execute_tasks)
    generate_indoor_environment(
        tmp_path,
        IndoorPipelineConfig(seed=11),
    )

    hooks = observed["compose_scene_func"].keywords["generation_hooks"]
    assert hooks.__class__.__name__ == "IndoorPipelineHooks"
    assert observed["overrides"] == [
        "populate_doors.all_closed=True",
        "compose_indoors.lights_off_chance=0.0",
        "RoomConstants.door_params.door_size=('uniform', 2.3, 2.5)",
        "populate_doors.door_chance=1.0",
    ]
