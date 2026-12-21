"""Finite camera-to-point intersection tests against extracted window panes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .warp_visibility import load_cuda_warp

RAY_ENDPOINT_MARGIN_M = 1.0e-4
_KERNELS: dict[Any, Any] = {}


def _load_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        vertices = np.asarray(archive["vertices"], dtype=np.float32)
        triangles = np.asarray(archive["triangles"], dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        raise ValueError("glass vertices must have shape (N, 3)")
    if triangles.ndim != 2 or triangles.shape[1:] != (3,):
        raise ValueError("glass triangles must have shape (M, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("glass vertices must be finite")
    if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
        raise ValueError("glass triangle indices are outside the vertex array")
    print(f"glass geometry: {len(vertices)} vertices, {len(triangles)} triangles", flush=True)
    return vertices, triangles


def _rays(points: np.ndarray, origins: np.ndarray):
    points, origins = np.broadcast_arrays(
        np.asarray(points, dtype=np.float32), np.asarray(origins, dtype=np.float32)
    )
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("glass query points and origins must end in dimension 3")
    return (
        np.ascontiguousarray(points.reshape(-1, 3)),
        np.ascontiguousarray(origins.reshape(-1, 3)),
        points.shape[:-1],
    )


def _kernel(wp: Any):
    if wp in _KERNELS:
        return _KERNELS[wp]

    @wp.kernel
    def blocked_rays(
        mesh_id: wp.uint64,
        points: wp.array(dtype=wp.vec3),
        origins: wp.array(dtype=wp.vec3),
        margin: float,
        blocked: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        offset = points[index] - origins[index]
        distance = wp.length(offset)
        blocked[index] = False
        if distance > 0.0 and wp.isfinite(distance):
            hit = wp.mesh_query_ray(
                mesh_id, origins[index], offset / distance, distance + margin
            )
            blocked[index] = hit.result

    _KERNELS[wp] = blocked_rays
    return blocked_rays


class WarpGlassOcclusion:
    def __init__(self, path: Path, device: str = "cuda:0") -> None:
        vertices, triangles = _load_geometry(path)
        self.mesh = None
        if not len(triangles):
            return
        self.wp = load_cuda_warp()
        self.device = self.wp.get_device(device)
        if not self.device.is_cuda:
            raise RuntimeError("glass visibility requires a CUDA device")
        self.mesh = self.wp.Mesh(
            points=self.wp.array(vertices, dtype=self.wp.vec3, device=self.device),
            indices=self.wp.array(triangles.reshape(-1), dtype=self.wp.int32, device=self.device),
        )
        self.kernel = _kernel(self.wp)

    def blocked(self, points: np.ndarray, origins: np.ndarray) -> np.ndarray:
        points, origins, shape = _rays(points, origins)
        if self.mesh is None or not len(points):
            return np.zeros(shape, dtype=bool)
        wp = self.wp
        result = wp.empty(len(points), dtype=wp.bool, device=self.device)
        wp.launch(
            self.kernel,
            dim=len(points),
            inputs=[
                self.mesh.id,
                wp.array(points, dtype=wp.vec3, device=self.device),
                wp.array(origins, dtype=wp.vec3, device=self.device),
                RAY_ENDPOINT_MARGIN_M,
            ],
            outputs=[result],
            device=self.device,
        )
        return result.numpy().reshape(shape)


class BlenderGlassOcclusion:
    def __init__(self, path: Path) -> None:
        from mathutils.bvhtree import BVHTree

        vertices, triangles = _load_geometry(path)
        self.mesh = (
            BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
            if len(triangles)
            else None
        )

    def blocked(self, points: np.ndarray, origins: np.ndarray) -> np.ndarray:
        from mathutils import Vector

        points, origins, shape = _rays(points, origins)
        result = np.zeros(len(points), dtype=bool)
        if self.mesh is not None:
            for index, (point, origin) in enumerate(zip(points, origins, strict=True)):
                offset = point - origin
                distance = float(np.linalg.norm(offset))
                if np.isfinite(distance) and distance > 0:
                    hit = self.mesh.ray_cast(
                        Vector(origin), Vector(offset / distance), distance + RAY_ENDPOINT_MARGIN_M
                    )
                    result[index] = hit[0] is not None
        return result.reshape(shape)
