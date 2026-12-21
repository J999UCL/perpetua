from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perpetua.pipelines.indoor.camera import blender_scene as camera_scene
from perpetua.pipelines.indoor.camera import scene_inputs
from perpetua.pipelines.indoor.camera.blender_scene import (
    _actor_framing_target,
    _blender_frame_rate,
    _evaluated_bone_head_world,
    _is_watertight_faces,
    _retained_room_shell_meshes,
    _watertight_face_components,
    extract_camera_scene,
)
from perpetua.pipelines.indoor.camera.config import CameraPlannerConfig
from perpetua.pipelines.indoor.camera.scene_inputs import (
    load_camera_scene_inputs,
)
from perpetua.pipelines.indoor.camera.types import TriangleMesh
from perpetua.pipelines.indoor.layout_contract import (
    LayoutPolygon,
    LayoutRoom,
    SceneLayout,
)
from perpetua.pipelines.shared.contracts.actor_scene import (
    ActorNavigationRoute,
    ActorSceneMetadata,
    load_actor_scene_metadata,
)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(30.0, (30, 1.0)), (29.97, (30, pytest.approx(30.0 / 29.97)))],
)
def test_blender_frame_rate_uses_integer_fps_and_fractional_base(requested, expected):
    assert _blender_frame_rate(requested) == expected


def test_actor_framing_target_uses_stable_root_xy_and_body_center_z():
    root_target = np.array([7.601332, 5.851332, 1.858400])
    lower = np.array([7.318355, 5.560290, 0.101332])
    upper = np.array([7.847277, 6.111193, 1.851332])

    target = _actor_framing_target(root_target, lower, upper)

    assert np.allclose(target, [7.601332, 5.851332, 0.976332])


def _write_actor_contract(tmp_path):
    recipe = tmp_path / "actor_recipe.json"
    validation = tmp_path / "actor_validation.json"
    scene = tmp_path / "scene.blend"
    scene.write_bytes(b"accepted actor scene")
    scene_sha256 = hashlib.sha256(scene.read_bytes()).hexdigest()
    recipe.write_text(
        json.dumps(
            {
                "schema_version": 3,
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
                "output": {
                    "saved": True,
                    "scene": str(scene),
                    "sha256": scene_sha256,
                },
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
            },
            sort_keys=True,
        )
    )
    validation.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "valid": True,
                "output": {
                    "saved": True,
                    "scene": str(scene),
                    "sha256": scene_sha256,
                },
                "recipe": {
                    "path": str(recipe),
                    "sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
                },
            }
        )
    )
    return recipe, validation, scene


def test_camera_uses_shared_schema_v3_actor_contract(tmp_path):
    recipe, validation, scene = _write_actor_contract(tmp_path)

    result = load_actor_scene_metadata(recipe, validation, scene)

    assert result.start_frame == 1
    assert result.end_frame == 120
    assert result.fps == 30.0
    assert result.armature_name == "SMPLX-neutral"
    assert result.camera_target_source_bone == "pelvis"
    assert result.mesh_object_names == ("SMPLX-mesh-neutral", "SMPLX-eyes")


def test_camera_scene_inputs_construct_from_actor_contract(tmp_path, monkeypatch):
    recipe, validation, scene = _write_actor_contract(tmp_path)
    layout_path = tmp_path / "scene_layout.json"
    layout_path.touch()
    layout = SimpleNamespace(rooms=())
    monkeypatch.setattr(scene_inputs, "load_scene_layout", lambda _path: layout)

    result = load_camera_scene_inputs(
        recipe,
        validation,
        scene,
        layout_path,
    )

    assert len(result.actors.actors) == 1
    assert result.actors.actors[0].armature_name == "SMPLX-neutral"
    assert result.layout is layout


def test_evaluated_bone_head_world_uses_armature_world_transform():
    class Bones:
        @staticmethod
        def get(name):
            return type("Bone", (), {"head": np.array([1.0, 2.0, 3.0, 1.0])})()

    evaluated = type(
        "EvaluatedArmature",
        (),
        {
            "matrix_world": np.array(
                [
                    [1.0, 0.0, 0.0, 10.0],
                    [0.0, 1.0, 0.0, 20.0],
                    [0.0, 0.0, 1.0, 30.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
            "pose": type("Pose", (), {"bones": Bones()})(),
        },
    )()
    armature = type(
        "Armature",
        (),
        {"name": "SMPLX-neutral", "evaluated_get": lambda self, _: evaluated},
    )()

    result = _evaluated_bone_head_world(armature, "pelvis", object())

    np.testing.assert_allclose(result, [11.0, 22.0, 33.0])


def test_camera_extraction_rejects_actor_frame_rate_mismatch_before_blender_access():
    metadata = ActorSceneMetadata(
        start_frame=1,
        end_frame=60,
        frame_count=60,
        fps=24.0,
        armature_name="SMPLX-neutral",
        mesh_object_names=("Actor",),
        camera_target_source_object="SMPLX-neutral",
        camera_target_source_bone="pelvis",
        camera_target_coordinate_space="WORLD",
        camera_target_sample="BONE_HEAD",
        navigation_route=ActorNavigationRoute(
            route_mode="local",
            rooms=(),
            route_world=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            waypoint_frames=(0, 59),
            waypoint_world=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            portal_crossings=(),
        ),
        recipe={},
        validation={},
    )

    with pytest.raises(ValueError, match="frame rate"):
        extract_camera_scene(
            metadata,
            "MaskTag.json",
            CameraPlannerConfig(fps=30),
            layout=object(),
        )


def test_parity_mesh_selection_requires_closed_manifold_components():
    cube_faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
        ],
        dtype=np.int32,
    )
    open_plane = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    assert _is_watertight_faces(cube_faces)
    assert not _is_watertight_faces(open_plane)

    mixed_faces = np.concatenate((cube_faces, open_plane + 4))
    components = _watertight_face_components(mixed_faces)

    assert len(components) == 1
    assert np.array_equal(components[0], cube_faces)


def test_routed_room_shells_are_surface_collision_geometry_only(monkeypatch) -> None:
    shell = SimpleNamespace(type="MESH")
    bpy = SimpleNamespace(data=SimpleNamespace(objects={"room_a.mesh": shell}))
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setattr(
        camera_scene,
        "_evaluated_world_mesh",
        lambda _object, _depsgraph: (
            np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=np.float32),
            np.asarray(((0, 1, 2),), dtype=np.int32),
        ),
    )
    layout = SimpleNamespace(
        rooms=(SimpleNamespace(id="room_a", object_name="room_a.mesh"),)
    )

    meshes = _retained_room_shell_meshes(layout, ("room_a",), object())

    assert len(meshes) == 1
    assert meshes[0].faces.shape == (1, 3)
    with pytest.raises(ValueError, match="invalid_room_collision_shell"):
        _retained_room_shell_meshes(layout, ("missing",), object())


def test_routed_room_shells_drop_only_degenerate_faces(monkeypatch) -> None:
    shell = SimpleNamespace(type="MESH")
    bpy = SimpleNamespace(data=SimpleNamespace(objects={"room_a.mesh": shell}))
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    layout = SimpleNamespace(
        rooms=(SimpleNamespace(id="room_a", object_name="room_a.mesh"),)
    )
    vertices = np.asarray(
        ((0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)), dtype=np.float32
    )
    monkeypatch.setattr(
        camera_scene,
        "_evaluated_world_mesh",
        lambda _object, _depsgraph: (
            vertices,
            np.asarray(((0, 1, 2), (0, 1, 3)), dtype=np.int32),
        ),
    )

    meshes = _retained_room_shell_meshes(layout, ("room_a",), object())

    np.testing.assert_array_equal(meshes[0].faces, ((0, 1, 2),))

    monkeypatch.setattr(
        camera_scene,
        "_evaluated_world_mesh",
        lambda _object, _depsgraph: (
            vertices,
            np.asarray(((0, 1, 3),), dtype=np.int32),
        ),
    )
    with pytest.raises(ValueError, match="no non-degenerate triangles"):
        _retained_room_shell_meshes(layout, ("room_a",), object())


def _navigation_route(rooms=()):
    return ActorNavigationRoute(
        route_mode="local",
        rooms=rooms,
        route_world=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        waypoint_frames=(0, 59),
        waypoint_world=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        portal_crossings=(),
    )


def _actor_metadata(mesh_object_names, *, rooms=()):
    return ActorSceneMetadata(
        start_frame=1,
        end_frame=60,
        frame_count=60,
        fps=30.0,
        armature_name=f"{mesh_object_names[0]}-armature",
        mesh_object_names=mesh_object_names,
        camera_target_source_object=f"{mesh_object_names[0]}-armature",
        camera_target_source_bone="pelvis",
        camera_target_coordinate_space="WORLD",
        camera_target_sample="BONE_HEAD",
        navigation_route=_navigation_route(rooms),
        recipe={},
        validation={},
    )


def test_camera_extraction_is_bounds_only_for_every_actor(monkeypatch, tmp_path: Path):

    primary = _actor_metadata(("PrimaryMesh",), rooms=("living_room",))
    other = _actor_metadata(("OtherMesh",), rooms=("living_room", "hallway"))

    class Scene:
        @staticmethod
        def frame_set(_frame):
            return None

    class Depsgraph:
        @staticmethod
        def update():
            return None

    bpy = SimpleNamespace(
        context=SimpleNamespace(
            scene=Scene(),
            evaluated_depsgraph_get=lambda: Depsgraph(),
        )
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)

    def fake_resolve_objects(names):
        if names == primary.mesh_object_names:
            return ("primary-object",)
        if names == other.mesh_object_names:
            return ("other-object",)
        raise AssertionError(f"unexpected object names: {names}")

    monkeypatch.setattr(camera_scene, "_resolve_objects", fake_resolve_objects)
    monkeypatch.setattr(camera_scene, "_resolve_actor_armature", lambda _meta: object())
    monkeypatch.setattr(camera_scene, "load_tag_mapping", lambda _path: {})
    monkeypatch.setattr(
        camera_scene,
        "adapt_blender_scene",
        lambda *_args, **_kwargs: SimpleNamespace(
            support_objects=(object(),),
            obstacle_objects=(),
        ),
    )
    support = TriangleMesh(
        vertices=np.asarray(((-20, -20, 0), (20, -20, 0), (0, 20, 0))),
        faces=np.asarray(((0, 1, 2),), dtype=np.int32),
    )
    monkeypatch.setattr(camera_scene, "_static_triangle_mesh", lambda *_args: support)
    monkeypatch.setattr(
        camera_scene, "_static_obstacle_meshes", lambda *_args: (None, None)
    )
    monkeypatch.setattr(camera_scene, "_retained_room_shell_meshes", lambda *_args: ())

    primary_vertices = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=np.float32)
    other_vertices = np.asarray(((5, 5, 1), (6, 5, 1), (5, 6, 2)), dtype=np.float32)
    monkeypatch.setattr(
        camera_scene,
        "_evaluated_world_mesh",
        lambda *_args: pytest.fail("bounds-only extraction must not build actor meshes"),
    )
    monkeypatch.setattr(
        camera_scene,
        "_actor_frame_bounds",
        lambda objects, _depsgraph: (
            other_vertices.min(axis=0),
            other_vertices.max(axis=0),
        )
        if objects == ("other-object",)
        else (
            primary_vertices.min(axis=0),
            primary_vertices.max(axis=0),
        ),
    )
    monkeypatch.setattr(
        camera_scene,
        "_evaluated_bone_head_world",
        lambda *_args: np.asarray((0.0, 0.0, 1.0)),
    )

    room = LayoutRoom(
        id="living_room",
        object_name="living_room.mesh",
        room_type="LivingRoom",
        level=0,
        polygon=LayoutPolygon(
            exterior=(
                (-10.0, -10.0),
                (10.0, -10.0),
                (10.0, 10.0),
                (-10.0, 10.0),
            ),
            holes=(),
        ),
        floor_z=-1.0,
        ceiling_z=4.0,
    )
    layout = SceneLayout(
        rooms=(room,),
        portals=(),
        obstacles=(),
        source_path=tmp_path / "scene_layout.json",
        sha256="0" * 64,
        furnished_room_ids=("living_room",),
    )
    result = extract_camera_scene(
        primary,
        "MaskTag.json",
        CameraPlannerConfig(start_frame=1, end_frame=60, fps=30.0),
        layout=layout,
        other_actors=(other,),
    )

    assert result.actor_population is not None
    assert result.actor_population.actor_count == 2
    assert result.actor_population.frame_count == 60
    np.testing.assert_allclose(
        result.actor_population.bounds_min[0, 0], primary_vertices.min(axis=0)
    )
    np.testing.assert_allclose(
        result.actor_population.bounds_max[0, 0], primary_vertices.max(axis=0)
    )
    np.testing.assert_allclose(
        result.actor_population.bounds_min[1, 0], other_vertices.min(axis=0)
    )
    np.testing.assert_allclose(
        result.actor_population.bounds_max[1, 0], other_vertices.max(axis=0)
    )
    assert result.actor_navigation_rooms == (
        ("living_room",),
        ("living_room", "hallway"),
    )
