# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest

from perpetua.pipelines.shared.contracts.actor_scene import (
    ActorNavigationRoute,
    load_actor_scene_metadata,
    load_multi_actor_scene_metadata,
)

UPSTREAM_COMMIT = "1aece8c124d73d255ceff5086d983b844c9f4e94"

GENERATOR = {
    "provider": "NVIDIA",
    "model_id": "nvidia/Kimodo-SMPLX-RP-v1",
    "upstream_commit": UPSTREAM_COMMIT,
}
TIMELINE = {"start_frame": 1, "end_frame": 120, "frame_count": 120, "fps": 30}


def _actor_object(index: int) -> dict:
    return {
        "armature": f"SMPLX-actor-{index:02d}",
        "mesh_objects": [f"SMPLX-mesh-{index:02d}"],
        "camera_target": {
            "source_object": f"SMPLX-actor-{index:02d}",
            "source_bone": "pelvis",
            "coordinate_space": "WORLD",
            "sample": "BONE_HEAD",
        },
        "index": index,
        "collection": f"PPT_ACTORS_actor_{index:02d}",
    }


def _navigation_object(index: int) -> dict:
    return {
        "route": {
            "route_mode": "local",
            "rooms": ["living_room"],
            "route_world": [[float(index), 0.0, 0.0], [float(index) + 2.0, 0.0, 0.0]],
            "waypoint_frames": [0, 60, 119],
            "waypoint_world": [
                [float(index), 0.0, 0.0],
                [float(index) + 1.0, 0.0, 0.0],
                [float(index) + 2.0, 0.0, 0.0],
            ],
            "portals": [],
        }
    }


def _write_multi_actor_contract(tmp_path, actor_count=2, *, recipe_change=None, validation_change=None):
    records = [
        {
            "actor": _actor_object(index),
            "motion": {"seed": index},
            "appearance": {"variant": index},
            "navigation": _navigation_object(index),
        }
        for index in range(actor_count)
    ]
    recipe = {
        "schema_version": 3,
        "generator": dict(GENERATOR),
        "timeline": dict(TIMELINE),
        "actors": records,
    }
    if recipe_change is not None:
        recipe_change(recipe)
    recipe_path = tmp_path / "actor_recipe.json"
    recipe_path.write_text(json.dumps(recipe, sort_keys=True), encoding="utf-8")

    validation = {
        "schema_version": 3,
        "valid": True,
        "actor_count": actor_count,
    }
    if validation_change is not None:
        validation_change(validation)
    validation_path = tmp_path / "actor_validation.json"
    validation_path.write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")

    scene_path = tmp_path / "scene.blend"
    scene_path.write_bytes(b"accepted Kimodo multi-actor scene")
    return recipe_path, validation_path, scene_path


def test_load_multi_actor_scene_metadata_parses_every_actor(tmp_path):
    recipe_path, validation_path, scene_path = _write_multi_actor_contract(tmp_path, actor_count=3)

    metadata = load_multi_actor_scene_metadata(recipe_path, validation_path, scene_path)

    assert len(metadata.actors) == 3
    assert metadata.start_frame == 1
    assert metadata.end_frame == 120
    assert metadata.frame_count == 120
    assert metadata.fps == 30.0
    for index, actor in enumerate(metadata.actors):
        assert actor.armature_name == f"SMPLX-actor-{index:02d}"
        assert actor.mesh_object_names == (f"SMPLX-mesh-{index:02d}",)
        assert actor.start_frame == 1
        assert actor.end_frame == 120
        assert actor.fps == 30.0
        assert actor.navigation_route == ActorNavigationRoute(
            route_mode="local",
            rooms=("living_room",),
            route_world=((float(index), 0.0, 0.0), (float(index) + 2.0, 0.0, 0.0)),
            waypoint_frames=(0, 60, 119),
            waypoint_world=(
                (float(index), 0.0, 0.0),
                (float(index) + 1.0, 0.0, 0.0),
                (float(index) + 2.0, 0.0, 0.0),
            ),
            portal_crossings=(),
        )


def test_load_multi_actor_scene_metadata_matches_per_actor_single_actor_reader(tmp_path):
    """A multi-actor recipe's per-actor fields must parse identically to that
    same actor's data run through the single-actor reader."""

    multi_recipe_path, multi_validation_path, scene_path = _write_multi_actor_contract(
        tmp_path, actor_count=1
    )
    multi_metadata = load_multi_actor_scene_metadata(
        multi_recipe_path, multi_validation_path, scene_path
    )

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single_recipe = {
        "schema_version": 3,
        "generator": dict(GENERATOR),
        "timeline": dict(TIMELINE),
        "actor": _actor_object(0),
        "navigation": _navigation_object(0),
    }
    single_recipe_path = single_dir / "actor_recipe.json"
    single_recipe_path.write_text(json.dumps(single_recipe, sort_keys=True), encoding="utf-8")
    single_validation = {"schema_version": 3, "valid": True}
    single_validation_path = single_dir / "actor_validation.json"
    single_validation_path.write_text(
        json.dumps(single_validation, sort_keys=True), encoding="utf-8"
    )
    single_metadata = load_actor_scene_metadata(
        single_recipe_path, single_validation_path, scene_path
    )

    only_actor = multi_metadata.actors[0]
    assert only_actor.armature_name == single_metadata.armature_name
    assert only_actor.mesh_object_names == single_metadata.mesh_object_names
    assert only_actor.navigation_route == single_metadata.navigation_route
    assert only_actor.start_frame == single_metadata.start_frame
    assert only_actor.fps == single_metadata.fps


def test_load_multi_actor_scene_metadata_ignores_diagnostic_actor_count(tmp_path):
    recipe_path, validation_path, scene_path = _write_multi_actor_contract(
        tmp_path,
        actor_count=2,
        validation_change=lambda validation: validation.__setitem__("actor_count", 3),
    )
    metadata = load_multi_actor_scene_metadata(
        recipe_path, validation_path, scene_path
    )
    assert len(metadata.actors) == 2


def test_load_multi_actor_scene_metadata_treats_validation_as_diagnostics(tmp_path):
    recipe_path, validation_path, scene_path = _write_multi_actor_contract(
        tmp_path,
        actor_count=2,
        validation_change=lambda validation: validation.__setitem__("valid", False),
    )
    metadata = load_multi_actor_scene_metadata(
        recipe_path, validation_path, scene_path
    )
    assert metadata.actors[0].validation["valid"] is False


def test_load_multi_actor_scene_metadata_rejects_empty_actors_list(tmp_path):
    recipe_path, validation_path, scene_path = _write_multi_actor_contract(
        tmp_path,
        actor_count=1,
        recipe_change=lambda recipe: recipe.__setitem__("actors", []),
        validation_change=lambda validation: validation.__setitem__("actor_count", 0),
    )
    with pytest.raises(ValueError):
        load_multi_actor_scene_metadata(recipe_path, validation_path, scene_path)
