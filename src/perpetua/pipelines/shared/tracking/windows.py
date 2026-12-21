"""Exclude observations through the complete window openings in the scene layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from .warp_visibility import load_cuda_warp

RAY_ENDPOINT_MARGIN_M = 1.0e-4
_KERNELS: dict[Any, Any] = {}


def _opening_segment(portal: dict, rooms: dict[str, Polygon]) -> LineString:
    lower, upper = portal["bounds_min"], portal["bounds_max"]
    boundary = unary_union([rooms[name].boundary for name in portal["rooms"]])
    pending = [boundary.intersection(box(lower[0], lower[1], upper[0], upper[1]))]
    segments = []
    while pending:
        geometry = pending.pop()
        if isinstance(geometry, LineString) and geometry.length > 1.0e-6:
            segments.append(geometry)
        elif hasattr(geometry, "geoms"):
            pending.extend(geometry.geoms)
    center = Point(portal["center"][:2])
    return min(segments, key=lambda line: (line.distance(center), -line.length))


def _load_openings(path: Path) -> tuple[np.ndarray, ...]:
    if Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return tuple(archive[key] for key in ("corners", "edges", "bounds_min", "bounds_max"))
    document = json.loads(Path(path).read_text())
    rooms = {
        room["id"]: Polygon(room["polygon"]["exterior"], room["polygon"]["holes"])
        for room in document["rooms"]
    }
    corners, edges, bounds_min, bounds_max = [], [], [], []
    for portal in document["portals"]:
        if portal["connector_type"] != "window":
            continue
        line = _opening_segment(portal, rooms)
        start, end = np.asarray(line.coords)[[0, -1]]
        lower, upper = portal["bounds_min"], portal["bounds_max"]
        corners.append([start[0], start[1], lower[2]])
        edges.append([end[0] - start[0], end[1] - start[1], 0.0])
        bounds_min.append(lower)
        bounds_max.append(upper)
    print(f"window openings: {len(corners)} rectangles from {path}", flush=True)
    return tuple(
        np.asarray(values, dtype=np.float32).reshape(-1, 3)
        for values in (corners, edges, bounds_min, bounds_max)
    )


def _rays(points: np.ndarray, origins: np.ndarray):
    points, origins = np.broadcast_arrays(
        np.asarray(points, dtype=np.float32), np.asarray(origins, dtype=np.float32)
    )
    return (
        np.ascontiguousarray(points.reshape(-1, 3)),
        np.ascontiguousarray(origins.reshape(-1, 3)),
        points.shape[:-1],
    )


class WindowOcclusion:
    def __init__(self, path: Path) -> None:
        self.corners, self.edges, self.bounds_min, self.bounds_max = _load_openings(path)

    def blocked(self, points: np.ndarray, origins: np.ndarray) -> np.ndarray:
        points, origins, shape = _rays(points, origins)
        result = np.zeros(len(points), dtype=bool)
        offset = points - origins
        distance = np.sqrt(np.sum(offset * offset, axis=1))
        margin = np.float32(RAY_ENDPOINT_MARGIN_M)
        for corner, edge, lower, upper in zip(
            self.corners, self.edges, self.bounds_min, self.bounds_max, strict=True
        ):
            target_in_window = np.all((points >= lower - margin) & (points <= upper + margin), axis=1)
            normal = np.array([-edge[1], edge[0], 0], dtype=np.float32)
            denominator = np.sum(offset * normal, axis=1)
            numerator = np.sum((corner - origins) * normal, axis=1)
            fraction = np.zeros(len(points), dtype=np.float32)
            np.divide(numerator, denominator, out=fraction, where=denominator != 0)
            hit = origins + fraction[:, None] * offset
            along = np.sum((hit - corner) * edge, axis=1) / np.sum(edge * edge)
            result |= (
                ~target_in_window
                & np.isfinite(distance)
                & (denominator != 0)
                & (fraction > 0)
                & ((np.float32(1) - fraction) * distance >= margin)
                & (along >= 0)
                & (along <= 1)
                & (hit[:, 2] >= lower[2])
                & (hit[:, 2] <= upper[2])
            )
        return result.reshape(shape)


def _kernel(wp: Any):
    if wp in _KERNELS:
        return _KERNELS[wp]
    wp.set_module_options({"fuse_fp": False})

    @wp.func
    def crosses_window(
        corners: wp.array(dtype=wp.vec3),
        edges: wp.array(dtype=wp.vec3),
        bounds_min: wp.array(dtype=wp.vec3),
        bounds_max: wp.array(dtype=wp.vec3),
        point: wp.vec3,
        origin: wp.vec3,
        margin: float,
    ):
        offset = point - origin
        distance = wp.length(offset)
        if wp.isfinite(distance) and distance > 0.0:
            for window in range(corners.shape[0]):
                lower, upper = bounds_min[window], bounds_max[window]
                inside = bool(True)
                for axis in range(3):
                    inside = inside and point[axis] >= lower[axis] - margin and point[axis] <= upper[axis] + margin
                if not inside:
                    corner, edge = corners[window], edges[window]
                    normal = wp.vec3(-edge[1], edge[0], 0.0)
                    denominator = wp.dot(offset, normal)
                    if denominator != 0.0:
                        fraction = wp.dot(corner - origin, normal) / denominator
                        if fraction > 0.0 and (1.0 - fraction) * distance >= margin:
                            hit = origin + fraction * offset
                            along = wp.dot(hit - corner, edge) / wp.dot(edge, edge)
                            if along >= 0.0 and along <= 1.0 and hit[2] >= lower[2] and hit[2] <= upper[2]:
                                return True
        return False

    @wp.kernel
    def blocked_rays(
        corners: wp.array(dtype=wp.vec3),
        edges: wp.array(dtype=wp.vec3),
        bounds_min: wp.array(dtype=wp.vec3),
        bounds_max: wp.array(dtype=wp.vec3),
        points: wp.array(dtype=wp.vec3),
        origins: wp.array(dtype=wp.vec3),
        margin: float,
        blocked: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        blocked[index] = crosses_window(
            corners, edges, bounds_min, bounds_max, points[index], origins[index], margin
        )

    @wp.kernel
    def exclude_visible_rays(
        corners: wp.array(dtype=wp.vec3),
        edges: wp.array(dtype=wp.vec3),
        bounds_min: wp.array(dtype=wp.vec3),
        bounds_max: wp.array(dtype=wp.vec3),
        points: wp.array(dtype=wp.vec3),
        origins: wp.array(dtype=wp.vec3),
        frame_offset: int,
        view_count: int,
        point_count: int,
        margin: float,
        visibility: wp.array(dtype=wp.bool),
        rejected_count: wp.array(dtype=wp.int32),
    ):
        index = wp.tid()
        if not visibility[index]:
            return
        point_index = index % point_count
        sample_index = index / point_count
        batch_index = sample_index / view_count
        point = points[batch_index * point_count + point_index]
        origin = origins[frame_offset * view_count + sample_index]
        if crosses_window(corners, edges, bounds_min, bounds_max, point, origin, margin):
            visibility[index] = False
            wp.atomic_add(rejected_count, 0, 1)

    _KERNELS[wp] = blocked_rays, exclude_visible_rays
    return _KERNELS[wp]


class WarpWindowOcclusion:
    def __init__(self, path: Path, device: str = "cuda:0") -> None:
        geometry = _load_openings(path)
        self.window_count = len(geometry[0])
        if not self.window_count:
            return
        self.wp = load_cuda_warp()
        self.device = self.wp.get_device(device)
        if not self.device.is_cuda:
            raise RuntimeError("window visibility requires a CUDA device")
        self.geometry = [self.wp.array(values, dtype=self.wp.vec3, device=self.device) for values in geometry]
        self.kernel, self.exclude_kernel = _kernel(self.wp)

    def blocked(self, points: np.ndarray, origins: np.ndarray) -> np.ndarray:
        points, origins, shape = _rays(points, origins)
        if not self.window_count or not len(points):
            return np.zeros(shape, dtype=bool)
        wp = self.wp
        result = wp.empty(len(points), dtype=wp.bool, device=self.device)
        wp.launch(
            self.kernel,
            dim=len(points),
            inputs=[
                *self.geometry,
                wp.array(points, dtype=wp.vec3, device=self.device),
                wp.array(origins, dtype=wp.vec3, device=self.device),
                RAY_ENDPOINT_MARGIN_M,
            ],
            outputs=[result],
            device=self.device,
        )
        return result.numpy().reshape(shape)

    def apply_device(
        self, points, origins, visibility, rejected_count, *,
        frame_offset: int, batch_count: int, view_count: int, point_count: int,
    ) -> None:
        """Exclude already-visible rays using the tracking buffers in place."""
        if not self.window_count:
            return
        self.wp.launch(
            self.exclude_kernel,
            dim=batch_count * view_count * point_count,
            inputs=[*self.geometry, points, origins, frame_offset, view_count,
                    point_count, RAY_ENDPOINT_MARGIN_M],
            outputs=[visibility, rejected_count],
            device=self.device,
        )
