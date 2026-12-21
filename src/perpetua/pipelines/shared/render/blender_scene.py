"""Blender scene loading, camera discovery, and render-contract validation."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
import procfunc as pf
from infinigen2.util.camera_projection import get_calibration_matrix_K_from_blender

from .config import RenderConfig

CULL_SAFE_COLLECTION = "PERPETUA_RENDER_CULL_SAFE"
BAKE_STATIC_COLLECTION = "PERPETUA_RENDER_BAKE_STATIC"


def collection_is_cull_safe(name: str) -> bool:
    return name == CULL_SAFE_COLLECTION


def collection_is_bake_static(name: str) -> bool:
    return name == BAKE_STATIC_COLLECTION


def object_is_static_preprocess_eligible(
    obj: object,
    *,
    collection_names: tuple[str, ...],
    actor_names: tuple[str, ...],
    camera_names: tuple[str, ...],
) -> bool:
    return (
        getattr(obj, "type", None) == "MESH"
        and getattr(obj, "name", None) not in {*actor_names, *camera_names}
        and any(collection_is_cull_safe(name) for name in collection_names)
    )


def aabb_intersects_frustum(
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    planes: tuple[tuple[np.ndarray, float], ...],
) -> bool:
    """Return whether an axis-aligned world box intersects every frustum plane."""

    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    for normal, offset in planes:
        normal = np.asarray(normal, dtype=np.float64)
        positive = np.where(normal >= 0.0, high, low)
        if float(normal @ positive) + float(offset) < 0.0:
            return False
    return True


def open_scene(scene_path: Path) -> None:
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    result = bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=False)
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender failed to open {scene_path}: {result}")


def wrap_scene_meshes() -> list[pf.Object]:
    renderables = [
        pf.Object(obj)
        for obj in bpy.context.scene.objects
        if obj.type in {"MESH", "CURVES"}
    ]
    if not renderables:
        raise ValueError("saved scene contains no renderable mesh or curves objects")
    return renderables


def get_camera(name: str) -> pf.CameraObject:
    obj = bpy.data.objects.get(name)
    if obj is None:
        raise KeyError(f"camera {name!r} does not exist in the saved scene")
    if obj.type != "CAMERA":
        raise TypeError(f"object {name!r} is {obj.type}, not CAMERA")
    if obj.data.type != "PERSP":
        raise ValueError(f"camera {name!r} must be perspective, got {obj.data.type}")
    return pf.CameraObject(obj)


def configure_scene(config: RenderConfig) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = config.width
    scene.render.resolution_y = config.height
    scene.render.resolution_percentage = 100
    scene.render.fps = config.fps
    scene.frame_start = config.start_frame
    scene.frame_end = config.end_frame
    scene.frame_set(config.start_frame)
    scene.render.use_persistent_data = config.persistent_data
    scene.cycles.seed = config.seed
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = False


def validate_fixed_intrinsics(
    camera: pf.CameraObject,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    """Return the constant K after checking every frame in the inclusive range."""

    data = camera.item().data
    data.sensor_height = data.sensor_width * (
        bpy.context.scene.render.resolution_y
        / bpy.context.scene.render.resolution_x
    )
    original_frame = bpy.context.scene.frame_current
    reference = None
    try:
        for frame in range(start_frame, end_frame + 1):
            bpy.context.scene.frame_set(frame)
            bpy.context.view_layer.update()
            data = camera.item().data
            if abs(float(data.shift_x)) > 1e-12 or abs(float(data.shift_y)) > 1e-12:
                raise ValueError(
                    f"camera {camera.item().name!r} uses lens shift at frame {frame}, "
                    "which the Infinigen calibration exporter does not encode"
                )
            intrinsic = np.asarray(
                get_calibration_matrix_K_from_blender(camera), dtype=np.float64
            )
            if not np.all(np.isfinite(intrinsic)):
                raise ValueError(
                    f"camera {camera.item().name!r} has non-finite intrinsics at frame {frame}"
                )
            if reference is None:
                reference = intrinsic
            elif not np.allclose(intrinsic, reference, rtol=1e-7, atol=1e-7):
                raise ValueError(
                    f"camera {camera.item().name!r} has animated intrinsics at frame {frame}"
                )
    finally:
        bpy.context.scene.frame_set(original_frame)
    assert reference is not None
    return reference


def validate_fixed_clip_end(
    camera: pf.CameraObject,
    start_frame: int,
    end_frame: int,
) -> float:
    original_frame = bpy.context.scene.frame_current
    reference = None
    try:
        for frame in range(start_frame, end_frame + 1):
            bpy.context.scene.frame_set(frame)
            bpy.context.view_layer.update()
            clip_end = float(camera.item().data.clip_end)
            if not np.isfinite(clip_end) or clip_end <= 0:
                raise ValueError(
                    f"camera {camera.item().name!r} has invalid clip_end at frame {frame}"
                )
            if reference is None:
                reference = clip_end
            elif not np.isclose(clip_end, reference, rtol=1e-7, atol=1e-7):
                raise ValueError(
                    f"camera {camera.item().name!r} has animated clip_end at frame {frame}"
                )
    finally:
        bpy.context.scene.frame_set(original_frame)
    assert reference is not None
    return reference


__all__ = [
    "configure_scene",
    "collection_is_bake_static",
    "collection_is_cull_safe",
    "aabb_intersects_frustum",
    "get_camera",
    "object_is_static_preprocess_eligible",
    "open_scene",
    "validate_fixed_clip_end",
    "validate_fixed_intrinsics",
    "wrap_scene_meshes",
]
