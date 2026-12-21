"""Single-room signed-distance field construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import contains_xy

from .config import SingleRoomSDFAdamConfig
from .scene_inputs import ExtractedCameraScene


@dataclass(frozen=True)
class SingleRoomSDF:
    room_id: str
    origin: np.ndarray
    voxel_size: float
    values: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            room_id=np.asarray(self.room_id),
            origin=np.asarray(self.origin, dtype=np.float32),
            voxel_size=np.float32(self.voxel_size),
            values=np.asarray(self.values, dtype=np.float32),
        )


def _single_room(extracted: ExtractedCameraScene) -> str:
    if not extracted.actor_room_ids:
        raise ValueError("single-room SDF optimization requires indoor layout metadata")
    room_ids = set(extracted.actor_room_ids)
    if len(room_ids) != 1:
        raise ValueError("single-room SDF optimization requires the actor to stay in one room")
    room_id = room_ids.pop()
    if extracted.layout.furnished_room_ids and room_id not in extracted.layout.furnished_room_ids:
        raise ValueError("actor is not in the furnished single-room layout")
    stray = [
        index
        for index, rooms in enumerate(extracted.actor_navigation_rooms)
        if room_id not in rooms
    ]
    if stray:
        raise ValueError(
            "single-room SDF optimization requires every actor to visit "
            f"room {room_id!r}; actor index(es) {stray} do not"
        )
    return room_id


def build_single_room_sdf(
    extracted: ExtractedCameraScene,
    config: SingleRoomSDFAdamConfig,
    *,
    geometry: Any,
) -> SingleRoomSDF:
    """Rasterize room boundaries and the exact collision mesh into one SDF."""

    room_id = _single_room(extracted)
    room = extracted.layout.room_by_id(room_id)
    min_x, min_y, floor_z = room.bounds_min
    max_x, max_y, ceiling_z = room.bounds_max
    voxel = config.voxel_size_metres
    origin = np.array((min_x, min_y, floor_z), dtype=np.float32)
    counts = np.maximum(
        2,
        np.ceil((np.array((max_x, max_y, ceiling_z)) - origin) / voxel).astype(int)
        + 1,
    )
    xs = origin[0] + voxel * np.arange(counts[0], dtype=np.float32)
    ys = origin[1] + voxel * np.arange(counts[1], dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    region = extracted.layout.free_region(room_id)
    free_xy = contains_xy(region, xx.ravel(), yy.ravel()).reshape(len(ys), len(xs))
    z_margin = 0.15
    valid_z = origin[2] + voxel * np.arange(counts[2])
    free = np.stack(
        [
            free_xy
            & (z_margin <= z - floor_z)
            & (z <= ceiling_z - z_margin)
            for z in valid_z
        ],
        axis=0,
    )
    inside = distance_transform_edt(free, sampling=voxel)
    outside = distance_transform_edt(~free, sampling=voxel)
    layout_values = (inside - outside).astype(np.float32)
    zz, yy, xx = np.meshgrid(valid_z, ys, xs, indexing="ij")
    points = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    mesh_values = np.asarray(
        geometry.signed_clearance(points),
        dtype=np.float32,
    ).reshape(layout_values.shape)
    if not np.isfinite(mesh_values).all():
        raise ValueError("camera collision mesh produced non-finite SDF values")
    values = np.minimum(layout_values, mesh_values)
    return SingleRoomSDF(room_id, origin, voxel, values)
