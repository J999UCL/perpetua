"""CUDA camera-to-point visibility using static and refitted scene meshes."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from .warp_visibility import load_cuda_warp

__all__ = ["WarpRayVisibility"]
_KERNELS: dict[Any, Any] = {}


def _kernel(wp: Any):
    if wp in _KERNELS:
        return _KERNELS[wp]
    wp.set_module_options({"fuse_fp": False})

    @wp.kernel
    def ray_visibility(
        points: wp.array(dtype=wp.vec3),
        world_to_camera: wp.array(dtype=wp.float32),
        intrinsics: wp.array(dtype=wp.float32),
        origins: wp.array(dtype=wp.vec3),
        static_bvh: wp.uint64,
        static_mesh_ids: wp.array(dtype=wp.uint64),
        dynamic_mesh: wp.uint64,
        point_count: int,
        height: int,
        width: int,
        endpoint_margin: wp.float32,
        visible: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        view = index / point_count
        point = points[index % point_count]
        visible[index] = False
        m = view * 16
        x = (world_to_camera[m] * point[0] + world_to_camera[m + 1] * point[1]
             + world_to_camera[m + 2] * point[2] + world_to_camera[m + 3])
        y = (world_to_camera[m + 4] * point[0] + world_to_camera[m + 5] * point[1]
             + world_to_camera[m + 6] * point[2] + world_to_camera[m + 7])
        z = (world_to_camera[m + 8] * point[0] + world_to_camera[m + 9] * point[1]
             + world_to_camera[m + 10] * point[2] + world_to_camera[m + 11])
        if not wp.isfinite(x) or not wp.isfinite(y) or not wp.isfinite(z) or z <= 0.0:
            return
        k = view * 4
        pixel_x = (intrinsics[k] * x + intrinsics[k + 2] * z) / z
        pixel_y = (intrinsics[k + 1] * y + intrinsics[k + 3] * z) / z
        if (not wp.isfinite(pixel_x) or not wp.isfinite(pixel_y)
                or pixel_x < -0.5 or pixel_x >= wp.float32(width) - 0.5
                or pixel_y < -0.5 or pixel_y >= wp.float32(height) - 0.5):
            return
        origin = origins[view]
        offset = point - origin
        distance = wp.length(offset)
        if not wp.isfinite(distance):
            return
        if distance > endpoint_margin:
            direction = offset / distance
            max_distance = distance - endpoint_margin
            if dynamic_mesh != wp.uint64(0):
                if wp.mesh_query_ray_anyhit(dynamic_mesh, origin, direction, max_distance):
                    return
            if static_bvh != wp.uint64(0):
                query = wp.bvh_query_ray(static_bvh, origin, direction)
                object_index = int(0)
                while wp.bvh_query_next(query, object_index, max_distance):
                    if wp.mesh_query_ray_anyhit(
                        static_mesh_ids[object_index], origin, direction, max_distance
                    ):
                        return
        visible[index] = True

    _KERNELS[wp] = ray_visibility
    return ray_visibility


class WarpRayVisibility:
    """Build each mesh once, then update dynamic vertices and refit per frame.

    Static geometry is a list of (vertices, triangles) pairs, one per object.
    Each object gets a mesh BVH; another BVH indexes their world-space bounds.
    Vertices are in world metres and triangles contain local vertex indices.
    Empty triangle arrays have no occluders. Changed dynamic topology rebuilds its BVH.
    """

    def __init__(
        self,
        static_meshes: list[tuple[np.ndarray, np.ndarray]],
        dynamic_vertices: np.ndarray,
        dynamic_triangles: np.ndarray,
        *,
        device: str = "cuda:0",
        endpoint_margin_m: float = 1.0e-4,
        windows: Any = None,
    ) -> None:
        started = perf_counter()
        self.wp = wp = load_cuda_warp()
        self.device = wp.get_device(device)
        self.endpoint_margin_m = float(endpoint_margin_m)
        self.kernel = _kernel(wp)
        wp.load_module(module=self.kernel.module, device=self.device)
        self.windows = windows if windows is not None and windows.window_count else None
        self.window_rejections = 0
        self.last_window_rejections = 0
        if self.windows is not None:
            wp.load_module(module=self.windows.exclude_kernel.module, device=self.device)
            self._rejections_device = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._rejections_host = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True)
            self._rejections_numpy = self._rejections_host.numpy()

        def mesh(vertices, triangles):
            if not len(triangles):
                return None
            return wp.Mesh(
                points=wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=self.device),
                indices=wp.array(np.asarray(triangles, dtype=np.int32).reshape(-1), dtype=wp.int32, device=self.device),
            )

        phase = perf_counter()
        self.static_meshes = []
        lower_bounds, upper_bounds = [], []
        self.static_triangle_count = 0
        print(f"ray visibility: building {len(static_meshes)} static object BVHs", flush=True)
        for vertices, triangles in static_meshes:
            if not len(triangles):
                continue
            vertices = np.asarray(vertices, dtype=np.float32)
            self.static_meshes.append(mesh(vertices, triangles))
            lower_bounds.append(vertices.min(axis=0))
            upper_bounds.append(vertices.max(axis=0))
            self.static_triangle_count += len(triangles)
        self.static_object_count = len(self.static_meshes)
        self.static_mesh_ids = wp.array(
            np.asarray([item.id for item in self.static_meshes], dtype=np.uint64),
            dtype=wp.uint64, device=self.device,
        )
        self.static_bvh = None
        if self.static_meshes:
            self.static_bvh = wp.Bvh(
                lowers=wp.array(np.asarray(lower_bounds), dtype=wp.vec3, device=self.device),
                uppers=wp.array(np.asarray(upper_bounds), dtype=wp.vec3, device=self.device),
            )
        wp.synchronize_device(self.device)
        self.static_bvh_build_seconds = perf_counter() - phase
        phase = perf_counter()
        self._set_dynamic_geometry(dynamic_vertices, dynamic_triangles)
        wp.synchronize_device(self.device)
        self.dynamic_bvh_build_seconds = perf_counter() - phase
        self.dynamic_rebuild_count = 0
        self._shape = None
        self._events = [wp.Event(self.device, enable_timing=True) for _ in range(5)]
        self.last_timings: dict[str, float] = {}
        self.total_timings: dict[str, float] = {}
        self.evaluation_count = 0
        self.refit_count = 0
        self.setup_seconds = perf_counter() - started
        print(f"ray visibility: built {self.static_object_count} static object BVHs "
              f"({self.static_triangle_count} triangles) in {self.static_bvh_build_seconds:.3f}s; "
              f"dynamic {len(dynamic_triangles)} triangles in {self.dynamic_bvh_build_seconds:.3f}s; "
              f"total setup {self.setup_seconds:.3f}s", flush=True)

    def _set_dynamic_geometry(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        wp = self.wp
        self._dynamic_triangles = triangles
        self._dynamic_vertex_count = len(vertices)
        self.dynamic_mesh = None
        self._dynamic_host = self._dynamic_numpy = None
        if len(triangles):
            self.dynamic_mesh = wp.Mesh(
                points=wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=self.device),
                indices=wp.array(np.asarray(triangles, dtype=np.int32).reshape(-1), dtype=wp.int32, device=self.device),
            )
            self._dynamic_host = wp.empty(len(vertices), dtype=wp.vec3, device="cpu", pinned=True)
            self._dynamic_numpy = self._dynamic_host.numpy()

    def _allocate(self, point_count: int, view_count: int) -> None:
        wp = self.wp
        self._shape = (view_count, point_count)
        self._points_device = wp.empty(point_count, dtype=wp.vec3, device=self.device)
        self._camera_device = wp.empty(view_count * 16, dtype=wp.float32, device=self.device)
        self._intrinsics_device = wp.empty(view_count * 4, dtype=wp.float32, device=self.device)
        self._origins_device = wp.empty(view_count, dtype=wp.vec3, device=self.device)
        self._visible_device = wp.empty(view_count * point_count, dtype=wp.bool, device=self.device)
        self._points_host = wp.empty(point_count, dtype=wp.vec3, device="cpu", pinned=True)
        self._camera_host = wp.empty(view_count * 16, dtype=wp.float32, device="cpu", pinned=True)
        self._intrinsics_host = wp.empty(view_count * 4, dtype=wp.float32, device="cpu", pinned=True)
        self._origins_host = wp.empty(view_count, dtype=wp.vec3, device="cpu", pinned=True)
        self._visible_host = wp.empty(view_count * point_count, dtype=wp.bool, device="cpu", pinned=True)
        self._points_numpy = self._points_host.numpy()
        self._camera_numpy = self._camera_host.numpy().reshape(view_count, 4, 4)
        self._intrinsics_numpy = self._intrinsics_host.numpy().reshape(view_count, 4)
        self._origins_numpy = self._origins_host.numpy()
        self._visible_numpy = self._visible_host.numpy().reshape(view_count, point_count)

    def evaluate(
        self,
        points: np.ndarray,
        world_to_camera: np.ndarray,
        intrinsics: np.ndarray,
        image_hw: tuple[int, int],
        dynamic_vertices: np.ndarray,
        dynamic_triangles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return a reused (V, N) bool array; copy it before the next call.

        Inputs: points (N, 3), CV world_to_camera (V, 4, 4), intrinsics (V, 4)
        containing [fx, fy, cx, cy] in integer-pixel-center coordinates, image_hw
        (height, width), and dynamic_vertices for this frame. Pass a new dynamic_triangles array when
        topology changes; unchanged topology reuses the existing BVH.
        Caller removes invalid tracks before evaluation. Timings are in seconds.
        """
        started = perf_counter()
        if dynamic_triangles is not None and (
            dynamic_triangles is not self._dynamic_triangles
            or len(dynamic_vertices) != self._dynamic_vertex_count
        ):
            self._set_dynamic_geometry(dynamic_vertices, dynamic_triangles)
            self.dynamic_rebuild_count += 1
            print(f"ray visibility: rebuilt dynamic BVH ({len(dynamic_triangles)} triangles)", flush=True)
        point_count, view_count = len(points), len(world_to_camera)
        if self._shape != (view_count, point_count):
            self._allocate(point_count, view_count)
        np.copyto(self._points_numpy, points)
        np.copyto(self._camera_numpy, world_to_camera)
        np.copyto(self._intrinsics_numpy, intrinsics)
        self._origins_numpy[:] = -np.einsum(
            "vji,vj->vi", self._camera_numpy[:, :3, :3], self._camera_numpy[:, :3, 3],
        )
        if self.dynamic_mesh is not None:
            np.copyto(self._dynamic_numpy, dynamic_vertices)
        wp = self.wp
        stream = wp.get_stream(self.device)
        with wp.ScopedStream(stream):
            stream.record_event(self._events[0])
            for device_array, host_array in (
                (self._points_device, self._points_host),
                (self._camera_device, self._camera_host),
                (self._intrinsics_device, self._intrinsics_host),
                (self._origins_device, self._origins_host),
            ):
                wp.copy(device_array, host_array, stream=stream)
            if self.dynamic_mesh is not None:
                wp.copy(self.dynamic_mesh.points, self._dynamic_host, stream=stream)
            if self.windows is not None:
                self._rejections_device.zero_()
            stream.record_event(self._events[1])
            if self.dynamic_mesh is not None:
                self.dynamic_mesh.refit()
                self.refit_count += 1
            stream.record_event(self._events[2])
            if point_count and view_count:
                wp.launch(
                    self.kernel, dim=view_count * point_count,
                    inputs=[self._points_device, self._camera_device, self._intrinsics_device,
                            self._origins_device, self.static_bvh.id if self.static_bvh else 0,
                            self.static_mesh_ids,
                            self.dynamic_mesh.id if self.dynamic_mesh else 0, point_count,
                            int(image_hw[0]), int(image_hw[1]), self.endpoint_margin_m],
                    outputs=[self._visible_device], device=self.device, stream=stream,
                )
                if self.windows is not None:
                    self.windows.apply_device(
                        self._points_device, self._origins_device, self._visible_device,
                        self._rejections_device, frame_offset=0, batch_count=1,
                        view_count=view_count, point_count=point_count,
                    )
            stream.record_event(self._events[3])
            wp.copy(self._visible_host, self._visible_device, stream=stream)
            if self.windows is not None:
                wp.copy(self._rejections_host, self._rejections_device, stream=stream)
            stream.record_event(self._events[4])
        wp.synchronize_event(self._events[4])
        if self.windows is not None:
            self.last_window_rejections = int(self._rejections_numpy[0])
            self.window_rejections += self.last_window_rejections
        self.last_timings = {
            name: wp.get_event_elapsed_time(start, end, synchronize=False) / 1000
            for name, start, end in zip(
                ("gpu_upload", "gpu_refit", "gpu_kernel", "gpu_readback"),
                self._events[:-1], self._events[1:], strict=True,
            )
        }
        self.last_timings["host_total"] = perf_counter() - started
        for name, seconds in self.last_timings.items():
            self.total_timings[name] = self.total_timings.get(name, 0.0) + seconds
        self.evaluation_count += 1
        return self._visible_numpy
