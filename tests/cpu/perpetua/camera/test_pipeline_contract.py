from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from perpetua.pipelines.indoor.camera import pipeline as camera_pipeline
from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
    SingleRoomSDFAdamConfig,
)
from perpetua.pipelines.indoor.camera.pipeline import (
    PIPELINE_SCHEMA_VERSION,
    CameraPipelineConfig,
    CameraPipelineDependencies,
    prepare_camera_scene,
)
from perpetua.pipelines.indoor.camera.types import (
    CameraPlan,
    CameraPlanningError,
    CameraTrajectory,
    TriangleMesh,
)


@dataclass(frozen=True)
class _Extracted:
    mesh: TriangleMesh
    obstacle_mesh: TriangleMesh | None


def _mesh() -> TriangleMesh:
    return TriangleMesh(
        vertices=np.array(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        ),
        faces=np.array(((0, 1, 2),), dtype=np.int32),
    )


def _plan() -> CameraPlan:
    frames = np.arange(1, 61, dtype=np.int32)
    targets = np.column_stack((np.zeros(60), np.zeros(60), np.ones(60)))
    trajectories = tuple(
        CameraTrajectory(
            view_index=view,
            frames=frames,
            positions=targets + np.array((3.0 + view, -3.0, 0.5)),
            aim_targets=targets,
            rolls=np.zeros(len(frames)),
            lens_mm=50.0,
        )
        for view in range(4)
    )
    return CameraPlan(
        trajectories,
        diagnostics={
            "optimizer": "single_room_sdf_adam",
            "representation": "absolute_world_xyz_yaw_pitch_roll",
            "hard_valid": True,
        },
    )


def _input_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    input_dir = tmp_path / "actor"
    output_dir = tmp_path / "camera"
    input_dir.mkdir()
    (input_dir / "scene.blend").write_bytes(b"actor-scene")
    (input_dir / "actor_recipe.json").write_text("{}", encoding="utf-8")
    (input_dir / "actor_validation.json").write_text("{}", encoding="utf-8")
    metadata = tmp_path / "MaskTag.json"
    metadata.write_text("{}", encoding="utf-8")
    return input_dir, output_dir, metadata


def _dependencies(
    calls: list[str],
    output_dir: Path,
    *,
    error: Exception | None = None,
    evaluator: object | None = None,
    write_sdf: bool = False,
) -> CameraPipelineDependencies:
    extracted = _Extracted(_mesh(), None)

    def stage(name: str, value: object = None):
        def invoke(*_args):
            calls.append(name)
            return value

        return invoke

    def optimize(*args):
        calls.append("optimize")
        if write_sdf:
            args[-1].sdf_path.write_bytes(b"partial-sdf")
        if error is not None:
            raise error
        return _plan()

    def save(output_scene):
        calls.append("save")
        output_scene.parent.mkdir(parents=True, exist_ok=True)
        output_scene.write_bytes(b"camera-scene")

    return CameraPipelineDependencies(
        open_scene=stage("open"),
        load_inputs=stage("load", object()),
        extract_scene=stage("extract", extracted),
        build_geometry_backend=stage(
            "build", object() if evaluator is None else evaluator
        ),
        optimize=optimize,
        create_cameras=stage("create", tuple(object() for _ in range(4))),
        save_scene=save,
    )


class _ClosableEvaluator:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _config(metadata: Path, *, overwrite: bool = False) -> CameraPipelineConfig:
    navigation_cache = metadata.parent / "navigation_cache.npz"
    route_plan = metadata.parent / "adam_route_plan.json"
    navigation_cache.touch()
    route_plan.touch()
    return CameraPipelineConfig(
        planner=CameraPlannerConfig(),
        semantic_metadata_path=metadata,
        single_room_sdf_adam=SingleRoomSDFAdamConfig(),
        navigation_cache_path=navigation_cache,
        route_plan_path=route_plan,
        overwrite_output=overwrite,
    )


def test_success_writes_world_space_recipe_and_intermediate_validation(
    tmp_path: Path,
) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    calls: list[str] = []

    result = prepare_camera_scene(
        input_dir,
        output_dir,
        _config(metadata),
        dependencies=_dependencies(calls, output_dir),
    )

    assert calls == [
        "open",
        "load",
        "extract",
        "build",
        "optimize",
        "create",
        "save",
    ]
    assert result.saved is True
    assert {path.name for path in output_dir.iterdir()} == {
        "scene.blend",
        "camera_recipe.json",
        "camera_validation.json",
    }
    recipe = json.loads(result.recipe_path.read_text(encoding="utf-8"))
    assert recipe["schema_version"] == PIPELINE_SCHEMA_VERSION
    assert (
        recipe["optimizer"]["representation"]
        == "absolute_world_xyz_yaw_pitch_roll"
    )
    assert (
        recipe["optimizer"]["orientation_interpolation"]
        == "world_yaw_pitch_spline"
    )
    assert len(recipe["cameras"]) == 4
    assert all("aim_targets" in camera for camera in recipe["cameras"])
    validation = json.loads(result.validation_path.read_text(encoding="utf-8"))
    assert validation["valid"] is True
    assert validation["checks"]["world_space"] is True
    assert validation["recipe"]["sha256"] == hashlib.sha256(
        result.recipe_path.read_bytes()
    ).hexdigest()


def test_camera_pipeline_hashes_inputs_once(tmp_path: Path, monkeypatch) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    calls = 0
    input_hashes = camera_pipeline._input_hashes

    def counted_input_hashes(run):
        nonlocal calls
        calls += 1
        return input_hashes(run)

    monkeypatch.setattr(camera_pipeline, "_input_hashes", counted_input_hashes)

    prepare_camera_scene(
        input_dir,
        output_dir,
        _config(metadata),
        dependencies=_dependencies([], output_dir, write_sdf=True),
    )

    assert calls == 1


def test_camera_pipeline_releases_optimizer_after_planning(tmp_path: Path) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    evaluator = _ClosableEvaluator()

    prepare_camera_scene(
        input_dir,
        output_dir,
        _config(metadata),
        dependencies=_dependencies([], output_dir, evaluator=evaluator),
    )

    assert evaluator.closed is True


def test_optimizer_failure_leaves_no_partial_output(tmp_path: Path) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    error = CameraPlanningError("optimizer exhausted")
    error.diagnostics = {"segment": 0}

    with pytest.raises(CameraPlanningError, match="optimizer exhausted"):
        prepare_camera_scene(
            input_dir,
            output_dir,
            _config(metadata),
            dependencies=_dependencies([], output_dir, error=error, write_sdf=True),
        )

    assert not output_dir.exists()
    failure = json.loads(
        (tmp_path / "camera_failure.json").read_text(encoding="utf-8")
    )
    assert failure["stage"] == "optimization"
    assert failure["diagnostics"] == {"segment": 0}
    assert not list(tmp_path.glob(".camera.camera-attempt-*"))


def test_existing_artifact_requires_explicit_overwrite(tmp_path: Path) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    output_dir.mkdir()
    recipe = output_dir / "camera_recipe.json"
    recipe.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="camera output already exists"):
        prepare_camera_scene(
            input_dir,
            output_dir,
            _config(metadata),
            dependencies=_dependencies([], output_dir),
        )

    assert recipe.read_bytes() == b"existing"


def test_retry_removes_stale_attempt_after_sdf_write(tmp_path: Path) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)
    stale = tmp_path / ".camera.camera-attempt-preempted"
    stale.mkdir()
    (stale / "single_room_camera_sdf.npz").write_bytes(b"partial")

    result = prepare_camera_scene(
        input_dir,
        output_dir,
        _config(metadata),
        dependencies=_dependencies([], output_dir, write_sdf=True),
    )

    assert result.output_scene == output_dir / "scene.blend"
    assert not stale.exists()
    assert not (output_dir / "single_room_camera_sdf.npz").exists()


def test_camera_recipe_records_promoted_paths(tmp_path: Path) -> None:
    input_dir, output_dir, metadata = _input_tree(tmp_path)

    result = prepare_camera_scene(
        input_dir,
        output_dir,
        _config(metadata),
        dependencies=_dependencies([], output_dir),
    )

    recipe = json.loads(result.recipe_path.read_text(encoding="utf-8"))
    validation = json.loads(result.validation_path.read_text(encoding="utf-8"))
    assert recipe["output"]["scene"] == str(output_dir / "scene.blend")
    assert validation["output"]["scene"] == str(output_dir / "scene.blend")
    assert validation["recipe"]["path"] == str(output_dir / "camera_recipe.json")


def test_camera_config_requires_sdf_adam_and_both_seed_artifacts(
    tmp_path: Path,
) -> None:
    metadata = tmp_path / "MaskTag.json"
    navigation_cache = tmp_path / "navigation_cache.npz"
    route_plan = tmp_path / "adam_route_plan.json"
    for path in (metadata, navigation_cache, route_plan):
        path.touch()
    complete = {
        "planner": CameraPlannerConfig(),
        "semantic_metadata_path": metadata,
        "single_room_sdf_adam": SingleRoomSDFAdamConfig(),
        "navigation_cache_path": navigation_cache,
        "route_plan_path": route_plan,
    }

    for missing in (
        "single_room_sdf_adam",
        "navigation_cache_path",
        "route_plan_path",
    ):
        values = dict(complete)
        values[missing] = None
        with pytest.raises(ValueError, match=missing):
            CameraPipelineConfig(**values)

    assert CameraPipelineConfig(**complete).single_room_sdf_adam is complete[
        "single_room_sdf_adam"
    ]
