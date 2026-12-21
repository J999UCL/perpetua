# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json

import bpy
import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.scene import (
    UnsupportedGeometryWarning,
    attach_rendered_points,
    classify_attachment_kind,
    evaluate_descriptors,
    evaluate_world_mesh,
    load_actor_mesh_names,
    open_scene,
    sample_actor_descriptors,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    PointCategory,
)


def _mesh_object(name, vertices, faces):
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _write_actor_contract(tmp_path, mesh_names, *, schema_version=3):
    scene = tmp_path / "scene.blend"
    assert bpy.ops.wm.save_as_mainfile(filepath=str(scene)) == {"FINISHED"}
    scene_sha256 = hashlib.sha256(scene.read_bytes()).hexdigest()
    output = {"saved": True, "scene": str(scene), "sha256": scene_sha256}
    recipe_document = {
        "schema_version": schema_version,
        "generator": {
            "provider": "NVIDIA",
            "model_id": "nvidia/Kimodo-SMPLX-RP-v1",
            "upstream_commit": "1aece8c124d73d255ceff5086d983b844c9f4e94",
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
            "mesh_objects": list(mesh_names),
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
                "waypoint_world": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                "portals": [],
            }
        },
    }
    recipe = tmp_path / "actor_recipe.json"
    recipe.write_text(json.dumps(recipe_document), encoding="utf-8")
    validation = tmp_path / "actor_validation.json"
    validation.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "valid": True,
                "output": output,
                "recipe": {
                    "path": str(recipe),
                    "sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )
    return recipe


def test_load_actor_mesh_names_resolves_schema_v3_meshes(tmp_path):
    _mesh_object("Body", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    _mesh_object("Clothes", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    recipe = _write_actor_contract(tmp_path, ("Body", "Clothes"))

    assert load_actor_mesh_names(recipe) == ("Body", "Clothes")


def test_load_actor_mesh_names_rejects_legacy_schema(tmp_path):
    _mesh_object("Body", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    recipe = _write_actor_contract(tmp_path, ("Body",), schema_version=2)

    with pytest.raises(ValueError, match="schema version 3"):
        load_actor_mesh_names(recipe)


def test_load_actor_mesh_names_requires_declared_mesh_in_scene(tmp_path):
    recipe = _write_actor_contract(tmp_path, ("MissingMesh",))

    with pytest.raises(ValueError, match="missing actor mesh object 'MissingMesh'"):
        load_actor_mesh_names(recipe)


def test_load_actor_mesh_names_rejects_declared_non_mesh(tmp_path):
    obj = bpy.data.objects.new("NotMesh", None)
    bpy.context.scene.collection.objects.link(obj)
    recipe = _write_actor_contract(tmp_path, ("NotMesh",))

    with pytest.raises(ValueError, match="actor object 'NotMesh' is not a mesh"):
        load_actor_mesh_names(recipe)


@pytest.mark.parametrize(
    (
        "is_actor",
        "transform_animated",
        "deforming",
        "topology_changes",
        "expected",
    ),
    [
        (False, False, False, False, DescriptorKind.WORLD),
        (False, True, False, False, DescriptorKind.OBJECT_LOCAL),
        (False, False, True, False, DescriptorKind.BARYCENTRIC),
        (True, True, True, False, DescriptorKind.BARYCENTRIC),
        (False, True, True, True, None),
    ],
)
def test_classify_attachment_kind_is_strict(
    is_actor,
    transform_animated,
    deforming,
    topology_changes,
    expected,
):
    assert (
        classify_attachment_kind(
            is_actor=is_actor,
            transform_animated=transform_animated,
            deforming=deforming,
            topology_changes=topology_changes,
        )
        == expected
    )


def test_evaluate_world_mesh_clears_temporary_mesh_on_failure():
    class BrokenMesh:
        def calc_loop_triangles(self):
            raise RuntimeError("broken tessellation")

    class Evaluated:
        def __init__(self):
            self.cleared = False

        def to_mesh(self, **_kwargs):
            return BrokenMesh()

        def to_mesh_clear(self):
            self.cleared = True

    class Object:
        type = "MESH"
        name = "Broken"

        def __init__(self, evaluated):
            self.evaluated = evaluated

        def evaluated_get(self, _depsgraph):
            return self.evaluated

    evaluated = Evaluated()
    with pytest.raises(RuntimeError, match="broken tessellation"):
        evaluate_world_mesh(Object(evaluated), object())
    assert evaluated.cleared


def test_open_scene_reopens_blend_without_ui(tmp_path):
    _mesh_object("Saved", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    path = tmp_path / "scene.blend"
    assert bpy.ops.wm.save_as_mainfile(filepath=str(path)) == {"FINISHED"}

    bpy.data.objects.remove(bpy.data.objects["Saved"], do_unlink=True)
    open_scene(path)

    assert bpy.data.objects.get("Saved") is not None


def test_evaluate_world_mesh_returns_world_vertices_and_loop_triangles():
    obj = _mesh_object(
        "Triangle",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    obj.location = (2, 3, 4)
    bpy.context.view_layer.update()

    vertices, triangles = evaluate_world_mesh(obj)

    assert np.allclose(
        vertices,
        [[2, 3, 4], [3, 3, 4], [2, 4, 4]],
    )
    assert np.array_equal(triangles, [[0, 1, 2]])


def test_sample_actor_descriptors_area_weights_all_actor_objects():
    _mesh_object(
        "Small",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    _mesh_object(
        "Large",
        [(10, 0, 0), (14, 0, 0), (10, 4, 0)],
        [(0, 1, 2)],
    )

    table = sample_actor_descriptors(("Small", "Large"), 7, 4_000, 9)

    assert len(table) == 4_000
    assert np.all(table.kinds == DescriptorKind.BARYCENTRIC)
    assert np.all(table.categories == PointCategory.ACTOR)
    assert np.mean(table.object_names == "Large") == pytest.approx(16 / 17, abs=0.02)
    assert np.allclose(table.barycentric.sum(axis=1), 1.0)
    assert np.array_equal(np.unique(table.face_indices), [0])
    assert np.array_equal(np.unique(table.triangle_vertices, axis=0), [[0, 1, 2]])


def test_attach_and_evaluate_all_supported_kinds_before_source_frame():
    static = _mesh_object(
        "Static",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    rigid = _mesh_object(
        "Rigid",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    actor = _mesh_object(
        "Actor",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    rigid.location = (0, 0, 0)
    rigid.keyframe_insert("location", frame=1)
    rigid.location = (2, 0, 0)
    rigid.keyframe_insert("location", frame=10)
    bpy.context.scene.frame_start = 1

    table = attach_rendered_points(
        np.array([[0.2, 0.3, 0.0], [2.2, 0.3, 0.0], [0.2, 0.3, 0.0]]),
        (static.name, rigid.name, actor.name),
        2,
        10,
        np.array([[4, 5], [6, 7], [8, 9]]),
        (actor.name,),
        reference_frame=1,
    )

    assert table.kinds.tolist() == [
        DescriptorKind.WORLD,
        DescriptorKind.OBJECT_LOCAL,
        DescriptorKind.BARYCENTRIC,
    ]
    assert table.categories.tolist() == [
        PointCategory.SCENE,
        PointCategory.DYNAMIC_OBJECT,
        PointCategory.ACTOR,
    ]
    assert table.source_frames.tolist() == [10, 10, 10]

    positions, expected_names = evaluate_descriptors(table, 1)

    assert np.allclose(positions, [[0.2, 0.3, 0.0]] * 3)
    assert expected_names.tolist() == ["Static", "Rigid", "Actor"]


def test_attach_static_point_does_not_require_valid_barycentric_triangle():
    static = _mesh_object(
        "StaticDegenerate",
        [(0, 0, 0), (0, 0, 0), (0, 0, 0)],
        [(0, 1, 2)],
    )

    table = attach_rendered_points(
        [[0, 0, 0]],
        [static.name],
        0,
        1,
        [[1, 2]],
        (),
        reference_frame=1,
    )

    assert table.kinds.tolist() == [DescriptorKind.WORLD]
    assert np.array_equal(table.barycentric, [[0, 0, 0]])


def test_attach_excludes_and_reports_time_dependent_topology():
    supported = _mesh_object(
        "Supported",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    changing = _mesh_object(
        "Changing",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    changing.modifiers.new("Animated build", "BUILD")

    with pytest.warns(UnsupportedGeometryWarning, match="time-dependent topology"):
        table = attach_rendered_points(
            [[0.2, 0.2, 0.0], [0.2, 0.2, 0.0]],
            (supported.name, changing.name),
            0,
            1,
            [[1, 2], [3, 4]],
            (),
            reference_frame=1,
        )

    assert len(table) == 1
    assert table.object_names.tolist() == ["Supported"]
    assert table.kinds.tolist() == [DescriptorKind.WORLD]


def test_attach_uses_evaluated_surface_for_any_modified_mesh():
    modified = _mesh_object(
        "Modified",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    modified.modifiers.new("Static smoothing", "SMOOTH")

    table = attach_rendered_points(
        [[0.2, 0.2, 0.0]],
        [modified.name],
        0,
        1,
        [[1, 2]],
        (),
        reference_frame=1,
    )

    assert table.kinds.tolist() == [DescriptorKind.BARYCENTRIC]
    assert table.categories.tolist() == [PointCategory.DYNAMIC_OBJECT]


def test_evaluate_descriptors_invalidates_changed_barycentric_face_topology():
    actor = _mesh_object(
        "Actor",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    table = attach_rendered_points(
        [[0.2, 0.3, 0.0]],
        [actor.name],
        0,
        1,
        [[10, 20]],
        [actor.name],
        reference_frame=1,
    )
    actor.data.clear_geometry()
    actor.data.from_pydata(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [],
        [(0, 2, 1)],
    )
    actor.data.update()

    positions, names = evaluate_descriptors(table, 1)
    assert np.isnan(positions).all()
    assert names.tolist() == [actor.name]


def test_missing_descriptor_object_invalidates_only_its_tracks():
    static = _mesh_object(
        "StaticSurvivor", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
    )
    actor = _mesh_object(
        "MissingActor", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
    )
    missing_name = actor.name
    table = attach_rendered_points(
        [[0.2, 0.3, 0.0], [0.3, 0.2, 0.0]], [static.name, missing_name],
        0, 1, [[10, 20], [20, 10]], [missing_name], reference_frame=1,
    )
    bpy.data.objects.remove(actor, do_unlink=True)

    positions, names = evaluate_descriptors(table, 1)

    np.testing.assert_allclose(positions[0], [0.2, 0.3, 0.0])
    assert np.isnan(positions[1]).all()
    assert names.tolist() == [static.name, missing_name]
