from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
import procfunc as pf
from infinigen2.exporters.render_cycles import DenoiseMode

from perpetua.pipelines.shared.render import blender_scene, pipeline
from perpetua.pipelines.shared.render.config import RenderConfig
from perpetua.pipelines.shared.render.preprocess import (
    preprocess_scene,
)


def _render_config(tmp_path: Path, **overrides: object) -> RenderConfig:
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    values = dict(
        scene_path=scene_path,
        output_root=tmp_path / "renders",
        camera_names=("camera",),
        start_frame=1,
        end_frame=1,
        fps=30,
        width=640,
        height=360,
        samples=1,
        exr_reader_python=None,
        output_passes=("rgb",),
        denoise_mode=DenoiseMode.OPTIX,
    )
    values.update(overrides)
    return RenderConfig(**values)


def _camera() -> pf.CameraObject:
    camera = pf.ops.primitives.perspective_camera(focal_length_mm=35)
    camera.item().name = "camera"
    camera.item().location = (0.0, 0.0, 0.0)
    camera.item().rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.scene.camera = camera.item()
    return camera


def test_render_saved_scene_runs_preprocess_once_after_scene_configuration(
    monkeypatch, tmp_path: Path
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pf.ops.primitives.mesh_cube()
    camera = pf.ops.primitives.perspective_camera(focal_length_mm=35)
    camera.item().name = "camera"
    bpy.context.scene.camera = camera.item()
    scene_path = tmp_path / "scene.blend"
    scene_path.touch()
    config = RenderConfig(
        scene_path=scene_path,
        output_root=tmp_path / "renders",
        camera_names=("camera",),
        start_frame=1,
        end_frame=1,
        fps=30,
        width=640,
        height=360,
        samples=1,
        exr_reader_python=None,
        output_passes=("rgb",),
        denoise_mode=DenoiseMode.OPTIX,
    )
    events = []

    monkeypatch.setattr(pipeline, "open_scene", lambda _path: events.append("open"))
    monkeypatch.setattr(
        pipeline,
        "configure_scene",
        lambda _config: events.append("configure"),
    )
    monkeypatch.setattr(
        pipeline,
        "preprocess_scene",
        lambda _config: (
            events.append("preprocess")
            or SimpleNamespace(global_culling=nullcontext)
        ),
        raising=False,
    )
    monkeypatch.setattr(pipeline, "get_camera", lambda _name: camera)
    monkeypatch.setattr(
        pipeline,
        "prepare_manifest",
        lambda *_args: {
            "completed_chunks": [],
            "finalized_cameras": [],
        },
    )
    monkeypatch.setattr(pipeline, "render_chunk", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "assemble_camera", lambda *_args: None)
    monkeypatch.setattr(pipeline, "update_manifest", lambda *_args: None)

    pipeline.render_saved_scene(config)

    assert events == ["open", "configure", "preprocess", "configure"]


def test_cull_policy_requires_exact_tag_and_excludes_protected_types() -> None:
    assert blender_scene.collection_is_cull_safe("PERPETUA_RENDER_CULL_SAFE")
    assert not blender_scene.collection_is_cull_safe("PERPETUA_RENDER_CULL_SAFE_EXTRA")

    for object_type in ("ARMATURE", "CAMERA", "LIGHT"):
        obj = type("Object", (), {"type": object_type, "name": "protected"})()
        assert not blender_scene.object_is_static_preprocess_eligible(
            obj,
            collection_names=("PERPETUA_RENDER_CULL_SAFE",),
            actor_names=("protected",),
            camera_names=("protected",),
        )

    actor_mesh = type("Object", (), {"type": "MESH", "name": "actor_mesh"})()
    assert not blender_scene.object_is_static_preprocess_eligible(
        actor_mesh,
        collection_names=("PERPETUA_RENDER_CULL_SAFE",),
        actor_names=("actor_mesh",),
        camera_names=(),
    )


def test_tagged_mesh_is_eligible_and_frustum_test_is_conservative() -> None:
    mesh = type("Object", (), {"type": "MESH", "name": "static"})()
    assert blender_scene.object_is_static_preprocess_eligible(
        mesh,
        collection_names=("PERPETUA_RENDER_CULL_SAFE",),
        actor_names=(),
        camera_names=(),
    )

    planes = (
        (np.array((1.0, 0.0, 0.0)), 0.0),
        (np.array((-1.0, 0.0, 0.0)), 2.0),
    )
    assert blender_scene.aabb_intersects_frustum(
        (-1.0, -1.0, -1.0), (0.0, 1.0, 1.0), planes
    )
    assert not blender_scene.aabb_intersects_frustum(
        (3.0, -1.0, -1.0), (4.0, 1.0, 1.0), planes
    )


def test_preprocess_culls_only_when_mesh_is_outside_every_camera(
    tmp_path: Path,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _camera()
    mesh = pf.ops.primitives.mesh_cube()
    mesh.item().name = "behind_camera"
    mesh.item().location = (0.0, 0.0, 10.0)
    tagged = bpy.data.collections.new("PERPETUA_RENDER_CULL_SAFE")
    bpy.context.scene.collection.children.link(tagged)
    tagged.objects.link(mesh.item())

    second = pf.ops.primitives.perspective_camera(focal_length_mm=35)
    second.item().name = "second"
    second.item().rotation_euler = (0.0, np.pi, 0.0)

    preprocessor = preprocess_scene(
        _render_config(tmp_path, camera_names=("camera", "second"))
    )

    assert not preprocessor.culled
    assert not mesh.item().hide_render
    with preprocessor.global_culling():
        assert not mesh.item().hide_render
    assert not mesh.item().hide_render


def test_preprocess_applies_global_culling_once_and_restores_visibility(
    tmp_path: Path,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _camera()
    mesh = pf.ops.primitives.mesh_cube()
    mesh.item().name = "behind_camera"
    mesh.item().location = (0.0, 0.0, 10.0)
    tagged = bpy.data.collections.new("PERPETUA_RENDER_CULL_SAFE")
    bpy.context.scene.collection.children.link(tagged)
    tagged.objects.link(mesh.item())

    preprocessor = preprocess_scene(_render_config(tmp_path))

    assert [obj.name for obj in preprocessor.culled] == ["behind_camera"]
    assert not mesh.item().hide_render
    with preprocessor.global_culling():
        assert mesh.item().hide_render
    assert not mesh.item().hide_render
