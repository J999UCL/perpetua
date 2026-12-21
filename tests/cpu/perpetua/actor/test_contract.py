# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json

import pytest

from perpetua.pipelines.shared.contracts.actor_scene import (
    ActorNavigationRoute,
    ActorPortalCrossing,
    load_actor_scene_metadata,
)

UPSTREAM_COMMIT = "1aece8c124d73d255ceff5086d983b844c9f4e94"


def _write_contract(tmp_path, recipe_change=None, validation_change=None):
    scene_path = tmp_path / "scene.blend"
    scene_path.write_bytes(b"accepted Kimodo actor scene")
    scene_sha256 = hashlib.sha256(scene_path.read_bytes()).hexdigest()
    output = {
        "saved": True,
        "scene": str(scene_path),
        "sha256": scene_sha256,
    }
    recipe = {
        "schema_version": 3,
        "generator": {
            "provider": "NVIDIA",
            "model_id": "nvidia/Kimodo-SMPLX-RP-v1",
            "upstream_commit": UPSTREAM_COMMIT,
        },
        "source": {
            "scene": str(tmp_path / "source.blend"),
            "sha256": "a" * 64,
            "preserved": True,
        },
        "output": output,
        "timeline": {
            "start_frame": 1,
            "end_frame": 120,
            "frame_count": 120,
            "fps": 30,
        },
        "actor": {
            "armature": "SMPLX-neutral",
            "mesh_objects": ["SMPLX-mesh-neutral", "SMPLX-eyes"],
            "camera_target": {
                "source_object": "SMPLX-neutral",
                "source_bone": "pelvis",
                "coordinate_space": "WORLD",
                "sample": "BONE_HEAD",
            },
        },
        "navigation": {
            "route": {
                "route_mode": "local",
                "rooms": ["living_room"],
                "route_world": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                "waypoint_frames": [0, 60, 119],
                "waypoint_world": [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                ],
                "portals": [],
            }
        },
    }
    if recipe_change is not None:
        recipe_change(recipe)

    recipe_path = tmp_path / "actor_recipe.json"
    recipe_path.write_text(json.dumps(recipe, sort_keys=True), encoding="utf-8")
    validation = {
        "schema_version": 3,
        "valid": True,
        "output": dict(recipe["output"]),
        "recipe": {
            "path": str(recipe_path),
            "sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        },
    }
    if validation_change is not None:
        validation_change(validation)
    validation_path = tmp_path / "actor_validation.json"
    validation_path.write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")
    return recipe_path, validation_path, scene_path


def test_load_actor_scene_metadata_accepts_schema_v3_kimodo_contract(tmp_path):
    recipe_path, validation_path, scene_path = _write_contract(tmp_path)

    metadata = load_actor_scene_metadata(recipe_path, validation_path, scene_path)

    assert (metadata.start_frame, metadata.end_frame, metadata.frame_count) == (
        1,
        120,
        120,
    )
    assert metadata.fps == 30.0
    assert metadata.armature_name == "SMPLX-neutral"
    assert metadata.mesh_object_names == (
        "SMPLX-mesh-neutral",
        "SMPLX-eyes",
    )
    assert metadata.camera_target_source_object == "SMPLX-neutral"
    assert metadata.camera_target_source_bone == "pelvis"
    assert metadata.camera_target_coordinate_space == "WORLD"
    assert metadata.camera_target_sample == "BONE_HEAD"
    assert metadata.navigation_route == ActorNavigationRoute(
        route_mode="local",
        rooms=("living_room",),
        route_world=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        waypoint_frames=(0, 60, 119),
        waypoint_world=(
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
        ),
        portal_crossings=(),
    )


def test_actor_contract_records_render_only_occluders(tmp_path):
    recipe_path, validation_path, scene_path = _write_contract(
        tmp_path,
        recipe_change=lambda recipe: recipe["actor"].__setitem__(
            "render_only_objects", ["PPT_HAIR_actor_00"]
        ),
    )

    metadata = load_actor_scene_metadata(recipe_path, validation_path, scene_path)

    assert getattr(metadata, "render_only_object_names", ()) == (
        "PPT_HAIR_actor_00",
    )


def test_load_actor_scene_metadata_parses_cross_room_route(tmp_path):
    def cross_room(recipe):
        recipe["navigation"]["route"] = {
            "route_mode": "cross_room",
            "rooms": ["living_room", "kitchen"],
            "route_world": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            "waypoint_frames": [0, 44, 52, 119],
            "waypoint_world": [
                [0.0, 0.0, 0.0],
                [1.8, 0.0, 0.0],
                [2.2, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ],
            "portals": [
                {
                    "id": "door_living_room_kitchen",
                    "type": "door",
                    "source_room": "living_room",
                    "destination_room": "kitchen",
                    "gate_nodes": [[0, 8, 7], [0, 8, 9]],
                    "distance_interval_metres": [1.8, 2.2],
                    "crossing_frames": [44, 52],
                }
            ],
        }

    recipe_path, validation_path, scene_path = _write_contract(
        tmp_path, recipe_change=cross_room
    )

    route = load_actor_scene_metadata(
        recipe_path, validation_path, scene_path
    ).navigation_route

    assert route.route_mode == "cross_room"
    assert route.rooms == ("living_room", "kitchen")
    assert route.portal_crossings == (
        ActorPortalCrossing(
            portal_id="door_living_room_kitchen",
            portal_type="door",
            source_room_id="living_room",
            destination_room_id="kitchen",
            gate_nodes=((0, 8, 7), (0, 8, 9)),
            distance_interval_metres=(1.8, 2.2),
            crossing_frames=(44, 52),
        ),
    )


@pytest.mark.parametrize(
    ("route_change", "message"),
    [
        (
            lambda route: route.update(portals=[{"id": "door"}]),
            "local routes must not claim portal crossings",
        ),
        (
            lambda route: route.update(
                route_mode="cross_room", rooms=["living_room"], portals=[]
            ),
            "must contain portal crossings",
        ),
        (
            lambda route: route.update(
                route_mode="cross_room",
                rooms=["living_room", "kitchen"],
                portals=[
                    {
                        "id": "door",
                        "type": "door",
                        "source_room": "living_room",
                        "destination_room": "kitchen",
                        "gate_nodes": [[0, 1, 2], [0, 1, 3]],
                        "distance_interval_metres": [1.0, 1.5],
                        "crossing_frames": [50, 120],
                    }
                ],
            ),
            "zero-based actor indices",
        ),
        (
            lambda route: route.update(
                route_mode="cross_room",
                rooms=["living_room", "kitchen"],
                portals=[
                    {
                        "id": "door",
                        "type": "door",
                        "source_room": "living_room",
                        "destination_room": "kitchen",
                        "gate_nodes": [[0, 1, 2], [0, 1, 3]],
                        "distance_interval_metres": [3.5, 4.5],
                        "crossing_frames": [50, 60],
                    }
                ],
            ),
            "outside the recorded room route",
        ),
        (
            lambda route: route.update(
                route_mode="cross_room",
                rooms=["living_room", "kitchen"],
                portals=[
                    {
                        "id": "door",
                        "type": "door",
                        "source_room": "bedroom",
                        "destination_room": "kitchen",
                        "gate_nodes": [[0, 1, 2], [0, 1, 3]],
                        "distance_interval_metres": [1.0, 1.5],
                        "crossing_frames": [50, 60],
                    }
                ],
            ),
            "outside the recorded room route",
        ),
        (
            lambda route: route.update(
                route_mode="cross_room",
                rooms=["living_room", "kitchen"],
                portals=[
                    {
                        "id": "door",
                        "type": "door",
                        "source_room": "living_room",
                        "destination_room": "kitchen",
                        "gate_nodes": [[0, 1, 2], [0, 1, 3]],
                        "distance_interval_metres": [1.0, 1.5],
                        "crossing_frames": [51, 50],
                    }
                ],
            ),
            "zero-based actor indices",
        ),
    ],
)
def test_load_actor_scene_metadata_rejects_invalid_navigation_route(
    tmp_path, route_change, message
):
    def change(recipe):
        route_change(recipe["navigation"]["route"])

    recipe_path, validation_path, scene_path = _write_contract(
        tmp_path, recipe_change=change
    )

    with pytest.raises(ValueError, match=message):
        load_actor_scene_metadata(recipe_path, validation_path, scene_path)


@pytest.mark.parametrize(
    ("recipe_change", "validation_change", "message"),
    [
        (lambda recipe: recipe.update(schema_version=2), None, "schema version 3"),
        (
            lambda recipe: recipe["generator"].update(provider="Other"),
            None,
            "provider",
        ),
        (
            lambda recipe: recipe["generator"].update(model_id="Mixamo"),
            None,
            "model_id",
        ),
        (
            lambda recipe: recipe["timeline"].update(frame_count=119),
            None,
            "frame_count",
        ),
        (
            lambda recipe: recipe["actor"].update(
                mesh_objects=["SMPLX-mesh-neutral", "SMPLX-mesh-neutral"]
            ),
            None,
            "duplicates",
        ),
        (
            lambda recipe: recipe["actor"]["camera_target"].update(
                source_object="OtherArmature"
            ),
            None,
            "source_object",
        ),
        (
            lambda recipe: recipe["actor"]["camera_target"].update(sample="ORIGIN"),
            None,
            "BONE_HEAD",
        ),
    ],
)
def test_load_actor_scene_metadata_rejects_invalid_contract(
    tmp_path, recipe_change, validation_change, message
):
    recipe_path, validation_path, scene_path = _write_contract(
        tmp_path, recipe_change, validation_change
    )

    with pytest.raises(ValueError, match=message):
        load_actor_scene_metadata(recipe_path, validation_path, scene_path)


def test_load_actor_scene_metadata_treats_validation_as_diagnostics(tmp_path):
    recipe_path, validation_path, scene_path = _write_contract(
        tmp_path,
        validation_change=lambda validation: validation.update(valid=False),
    )

    metadata = load_actor_scene_metadata(
        recipe_path, validation_path, scene_path
    )

    assert metadata.validation["valid"] is False
