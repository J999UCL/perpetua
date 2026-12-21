"""Blender camera object creation for accepted camera plans."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import CameraPlannerConfig
from .types import CameraPlan


def _camera_quaternion(position: np.ndarray, target: np.ndarray, roll: float) -> Any:
    from mathutils import Quaternion, Vector

    direction = Vector(target) - Vector(position)
    if direction.length_squared <= 1e-12:
        raise ValueError("camera position and target must differ")
    direction.normalize()
    look = direction.to_track_quat("-Z", "Y")
    return Quaternion(direction, float(roll)) @ look


def create_blender_cameras(
    plan: CameraPlan,
    config: CameraPlannerConfig,
) -> tuple[Any, ...]:
    """Create and keyframe the planned fixed-intrinsics Blender cameras."""

    import bpy

    cameras = []
    for trajectory in plan.trajectories:
        name = f"Camera_View{trajectory.view_index}"
        existing = bpy.data.objects.get(name)
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        camera_data = bpy.data.cameras.new(name)
        camera_data.lens = float(trajectory.lens_mm)
        camera_data.sensor_width = float(config.sensor_width_mm)
        camera_data.sensor_fit = "HORIZONTAL"
        camera_data.clip_start = 0.05
        camera = bpy.data.objects.new(name, camera_data)
        bpy.context.scene.collection.objects.link(camera)
        camera.rotation_mode = "QUATERNION"
        previous = None
        for index, frame in enumerate(trajectory.frames):
            camera.location = trajectory.positions[index]
            quaternion = _camera_quaternion(
                trajectory.positions[index],
                trajectory.aim_targets[index],
                float(trajectory.rolls[index]),
            )
            if previous is not None and previous.dot(quaternion) < 0.0:
                quaternion.negate()
            camera.rotation_quaternion = quaternion
            camera.keyframe_insert(data_path="location", frame=int(frame))
            camera.keyframe_insert(data_path="rotation_quaternion", frame=int(frame))
            previous = quaternion.copy()
        if (
            camera.animation_data is not None
            and camera.animation_data.action is not None
        ):
            for curve in camera.animation_data.action.fcurves:
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"
        cameras.append(camera)
    if cameras:
        bpy.context.scene.camera = cameras[0]
    return tuple(cameras)
