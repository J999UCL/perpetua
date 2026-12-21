"""NVIDIA Warp collision geometry for indoor camera paths."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from .config import CameraPlannerConfig
from .types import CameraPathBatch

__all__ = [
    "WarpCudaError",
    "WarpGeometryBackend",
    "WarpUnavailableError",
    "load_cuda_warp",
]


class WarpUnavailableError(RuntimeError):
    pass


class WarpCudaError(RuntimeError):
    pass


def load_cuda_warp() -> Any:
    try:
        wp = importlib.import_module("warp")
    except ImportError as exc:
        raise WarpUnavailableError("install warp-lang==1.15.0") from exc
    if getattr(wp, "__version__", None) != "1.15.0":
        raise WarpUnavailableError("camera generation requires warp-lang==1.15.0")
    wp.init()
    if not wp.is_cuda_available():
        raise WarpCudaError("NVIDIA Warp CUDA is unavailable")
    return wp


_KERNELS: dict[Any, tuple[Any, ...]] = {}


def _kernels(wp: Any) -> tuple[Any, ...]:
    cached = _KERNELS.get(wp)
    if cached is not None:
        return cached

    @wp.kernel
    def endpoint_geometry(
        mesh_id: wp.uint64,
        obstacle_mesh_id: wp.uint64,
        has_obstacles: int,
        positions: wp.array(dtype=wp.vec3),
        query_distance: float,
        clearance: wp.array(dtype=float),
        inside: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        position = positions[index]
        query = wp.mesh_query_point(mesh_id, position, query_distance)
        clearance[index] = query_distance
        if query.result:
            closest = wp.mesh_eval_position(
                mesh_id,
                query.face,
                query.u,
                query.v,
            )
            clearance[index] = wp.length(position - closest)
        inside[index] = False
        if has_obstacles != 0:
            parity = wp.mesh_query_point_sign_parity(
                obstacle_mesh_id,
                position,
                query_distance,
                5,
                0.1,
            )
            inside[index] = parity.result and parity.sign < 0.0

    @wp.kernel
    def swept_geometry(
        mesh_id: wp.uint64,
        starts: wp.array(dtype=wp.vec3),
        ends: wp.array(dtype=wp.vec3),
        spacing: float,
        query_distance: float,
        clearance: wp.array(dtype=float),
        intersects: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        start = starts[index]
        end = ends[index]
        offset = end - start
        distance = wp.length(offset)
        steps = int(wp.ceil(distance / spacing))
        steps = wp.max(steps, 1)
        minimum = query_distance
        for step in range(65):
            if step <= steps and step <= 64:
                point = start + offset * (float(step) / float(steps))
                query = wp.mesh_query_point(mesh_id, point, query_distance)
                if query.result:
                    closest = wp.mesh_eval_position(
                        mesh_id,
                        query.face,
                        query.u,
                        query.v,
                    )
                    minimum = wp.min(minimum, wp.length(point - closest))
        clearance[index] = minimum
        intersects[index] = False
        if distance > 2.0e-4:
            direction = offset / distance
            hit = wp.mesh_query_ray(
                mesh_id,
                start + direction * 1.0e-4,
                direction,
                distance - 2.0e-4,
            )
            intersects[index] = hit.result

    @wp.kernel
    def signed_clearance(
        mesh_id: wp.uint64,
        obstacle_mesh_id: wp.uint64,
        has_obstacles: int,
        positions: wp.array(dtype=wp.vec3),
        query_distance: float,
        clearance: wp.array(dtype=float),
    ):
        index = wp.tid()
        position = positions[index]
        query = wp.mesh_query_point(mesh_id, position, query_distance)
        value = query_distance
        if query.result:
            closest = wp.mesh_eval_position(
                mesh_id,
                query.face,
                query.u,
                query.v,
            )
            value = wp.length(position - closest)
        if has_obstacles != 0:
            parity = wp.mesh_query_point_sign_parity(
                obstacle_mesh_id,
                position,
                query_distance,
                5,
                0.1,
            )
            if parity.result and parity.sign < 0.0:
                value = -value
        clearance[index] = value

    result = endpoint_geometry, swept_geometry, signed_clearance
    _KERNELS[wp] = result
    return result


def _flatten_vec3(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array.reshape(-1, 3), dtype=np.float32)


class WarpGeometryBackend:
    """Audit camera paths against one resident collision mesh."""

    def __init__(
        self,
        combined_mesh: Any,
        obstacle_mesh: Any | None,
        config: CameraPlannerConfig,
    ) -> None:
        self.config = config
        self.wp = load_cuda_warp()
        self.device = self.wp.get_device(config.device)
        if not self.device.is_cuda:
            raise WarpCudaError("camera geometry requires CUDA")
        (
            self.endpoint_kernel,
            self.swept_kernel,
            self.signed_clearance_kernel,
        ) = _kernels(self.wp)
        self.vertices = self.wp.array(
            _flatten_vec3(np.asarray(combined_mesh.vertices)),
            dtype=self.wp.vec3,
            device=self.device,
        )
        self.indices = self.wp.array(
            np.ascontiguousarray(
                np.asarray(combined_mesh.faces).reshape(-1),
                dtype=np.int32,
            ),
            dtype=self.wp.int32,
            device=self.device,
        )
        self.mesh = self.wp.Mesh(points=self.vertices, indices=self.indices)
        self.obstacle_vertices = None
        self.obstacle_indices = None
        self.obstacle_mesh = None
        if obstacle_mesh is not None:
            self.obstacle_vertices = self.wp.array(
                _flatten_vec3(np.asarray(obstacle_mesh.vertices)),
                dtype=self.wp.vec3,
                device=self.device,
            )
            self.obstacle_indices = self.wp.array(
                np.ascontiguousarray(
                    np.asarray(obstacle_mesh.faces).reshape(-1),
                    dtype=np.int32,
                ),
                dtype=self.wp.int32,
                device=self.device,
            )
            self.obstacle_mesh = self.wp.Mesh(
                points=self.obstacle_vertices,
                indices=self.obstacle_indices,
            )

    def close(self) -> None:
        self.mesh = None
        self.obstacle_mesh = None
        self.vertices = None
        self.indices = None
        self.obstacle_vertices = None
        self.obstacle_indices = None

    def signed_clearance(self, points: np.ndarray) -> np.ndarray:
        """Sample signed clearance from the exact collision mesh."""

        wp = self.wp
        positions = wp.array(
            _flatten_vec3(points),
            dtype=wp.vec3,
            device=self.device,
        )
        clearance = wp.empty(len(points), dtype=float, device=self.device)
        obstacle_id = (
            self.obstacle_mesh.id
            if self.obstacle_mesh is not None
            else self.mesh.id
        )
        wp.launch(
            self.signed_clearance_kernel,
            dim=len(points),
            inputs=[
                self.mesh.id,
                obstacle_id,
                int(self.obstacle_mesh is not None),
                positions,
                float(self.config.clearance_query_distance),
            ],
            outputs=[clearance],
            device=self.device,
        )
        return clearance.numpy()

    def _geometry(self, paths: CameraPathBatch) -> dict[str, np.ndarray]:
        wp = self.wp
        shape = paths.positions.shape[:-1]
        positions = wp.array(
            _flatten_vec3(paths.positions),
            dtype=wp.vec3,
            device=self.device,
        )
        clearance = wp.empty(positions.size, dtype=float, device=self.device)
        inside = wp.empty(positions.size, dtype=wp.bool, device=self.device)
        obstacle_id = (
            self.obstacle_mesh.id
            if self.obstacle_mesh is not None
            else self.mesh.id
        )
        wp.launch(
            self.endpoint_kernel,
            dim=positions.size,
            inputs=[
                self.mesh.id,
                obstacle_id,
                int(self.obstacle_mesh is not None),
                positions,
                float(self.config.clearance_query_distance),
            ],
            outputs=[clearance, inside],
            device=self.device,
        )

        starts_host = paths.positions[:, :, :-1].reshape(-1, 3)
        ends_host = paths.positions[:, :, 1:].reshape(-1, 3)
        starts = wp.array(
            _flatten_vec3(starts_host),
            dtype=wp.vec3,
            device=self.device,
        )
        ends = wp.array(
            _flatten_vec3(ends_host),
            dtype=wp.vec3,
            device=self.device,
        )
        edge_count = len(starts_host)
        edge_clearance = wp.empty(edge_count, dtype=float, device=self.device)
        intersects = wp.empty(edge_count, dtype=wp.bool, device=self.device)
        wp.launch(
            self.swept_kernel,
            dim=edge_count,
            inputs=[
                self.mesh.id,
                starts,
                ends,
                float(self.config.edge_sample_spacing),
                float(self.config.clearance_query_distance),
            ],
            outputs=[edge_clearance, intersects],
            device=self.device,
        )
        edge_shape = *shape[:2], shape[2] - 1
        return {
            "clearance": clearance.numpy().reshape(shape),
            "inside": inside.numpy().reshape(shape),
            "edge_clearance": edge_clearance.numpy().reshape(edge_shape),
            "intersects": intersects.numpy().reshape(edge_shape),
        }

    def audit_paths(self, paths: CameraPathBatch) -> dict[str, Any]:
        geometry = self._geometry(paths)
        low_clearance = np.maximum(
            0.0,
            self.config.min_clearance - geometry["clearance"],
        )
        low_edge_clearance = np.maximum(
            0.0,
            self.config.min_clearance - geometry["edge_clearance"],
        )
        finite = np.isfinite(paths.positions).all(axis=(1, 2, 3))
        collision_count = geometry["inside"].sum(axis=(1, 2)) + geometry[
            "intersects"
        ].sum(axis=(1, 2))
        violation = (
            geometry["inside"].sum(axis=(1, 2))
            + geometry["intersects"].sum(axis=(1, 2))
            + (low_clearance > 0.0).sum(axis=(1, 2))
            + (low_edge_clearance > 0.0).sum(axis=(1, 2))
            + (~finite)
        )
        candidate_minimum_clearance = np.minimum(
            geometry["clearance"].min(axis=(1, 2), initial=np.inf),
            geometry["edge_clearance"].min(axis=(1, 2), initial=np.inf),
        )
        violations: list[dict[str, Any]] = []
        for candidate, view, frame_index in np.argwhere(geometry["inside"]):
            violations.append(
                {
                    "kind": "inside_position",
                    "candidate_index": int(candidate),
                    "view_index": int(view),
                    "frame_index": int(frame_index),
                    "frame": int(paths.frames[frame_index]),
                }
            )
        for candidate, view, start_index in np.argwhere(geometry["intersects"]):
            violations.append(
                {
                    "kind": "swept_edge_intersection",
                    "candidate_index": int(candidate),
                    "view_index": int(view),
                    "start_frame_index": int(start_index),
                    "end_frame_index": int(start_index + 1),
                    "start_frame": int(paths.frames[start_index]),
                    "end_frame": int(paths.frames[start_index + 1]),
                }
            )
        for candidate, view, frame_index in np.argwhere(low_clearance > 0.0):
            violations.append(
                {
                    "kind": "endpoint_low_clearance",
                    "candidate_index": int(candidate),
                    "view_index": int(view),
                    "frame_index": int(frame_index),
                    "frame": int(paths.frames[frame_index]),
                    "clearance_metres": float(
                        geometry["clearance"][candidate, view, frame_index]
                    ),
                }
            )
        for candidate, view, start_index in np.argwhere(low_edge_clearance > 0.0):
            violations.append(
                {
                    "kind": "edge_low_clearance",
                    "candidate_index": int(candidate),
                    "view_index": int(view),
                    "start_frame_index": int(start_index),
                    "end_frame_index": int(start_index + 1),
                    "start_frame": int(paths.frames[start_index]),
                    "end_frame": int(paths.frames[start_index + 1]),
                    "clearance_metres": float(
                        geometry["edge_clearance"][candidate, view, start_index]
                    ),
                }
            )
        for candidate in np.flatnonzero(~finite):
            violations.append(
                {
                    "kind": "non_finite_trajectory",
                    "candidate_index": int(candidate),
                }
            )
        return {
            "valid": bool(np.all(violation == 0)),
            "candidate_valid": (violation == 0).tolist(),
            "candidate_collision_count": collision_count.astype(int).tolist(),
            "candidate_violating_samples": violation.astype(int).tolist(),
            "candidate_minimum_clearance_metres": (
                candidate_minimum_clearance.astype(float).tolist()
            ),
            "collision_count": int(collision_count.sum()),
            "minimum_clearance_metres": float(
                min(
                    geometry["clearance"].min(initial=np.inf),
                    geometry["edge_clearance"].min(initial=np.inf),
                )
            ),
            "violating_samples": int(violation.sum()),
            "violation_counts": {
                "inside_position": int(geometry["inside"].sum()),
                "swept_edge_intersection": int(geometry["intersects"].sum()),
                "endpoint_low_clearance": int((low_clearance > 0.0).sum()),
                "edge_low_clearance": int((low_edge_clearance > 0.0).sum()),
                "non_finite_trajectory": int((~finite).sum()),
            },
            "violations": violations,
        }
