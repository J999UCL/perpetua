"""Batched CUDA projection and render-consistent visibility for tracking."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

__all__ = ["WarpTrackingVisibility", "load_cuda_warp"]


def load_cuda_warp() -> Any:
    try:
        wp = importlib.import_module("warp")
    except ImportError as exc:
        raise RuntimeError("install warp-lang==1.15.0") from exc
    if getattr(wp, "__version__", None) != "1.15.0":
        raise RuntimeError("tracking requires warp-lang==1.15.0")
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("tracking requires NVIDIA Warp CUDA")
    return wp


_KERNELS: dict[Any, Any] = {}


def _kernels(wp: Any):
    cached = _KERNELS.get(wp)
    if cached is not None:
        return cached

    # Keep operation rounding aligned with the NumPy float32 reference.
    wp.set_module_options({"fuse_fp": False})

    @wp.kernel
    def visibility_kernel(
        positions: wp.array(dtype=wp.vec3),
        intrinsics: wp.array(dtype=wp.float32),
        world_to_camera: wp.array(dtype=wp.float32),
        point_object_ids: wp.array(dtype=wp.uint32),
        depth_images: wp.array(dtype=wp.float32),
        object_images: wp.array(dtype=wp.uint32),
        frame_offset: int,
        batch_count: int,
        view_count: int,
        point_count: int,
        height: int,
        width: int,
        absolute_tolerance: wp.float32,
        relative_tolerance: wp.float32,
        visibility: wp.array(dtype=wp.bool),
        validity: wp.array(dtype=wp.bool),
    ):
        index = wp.tid()
        point_index = index % point_count
        sample_index = index / point_count
        view_index = sample_index % view_count
        batch_index = sample_index / view_count
        point = positions[batch_index * point_count + point_index]

        visibility[index] = False
        validity[index] = False
        expected_id = point_object_ids[view_index * point_count + point_index]
        if (not wp.isfinite(point[0]) or not wp.isfinite(point[1])
                or not wp.isfinite(point[2]) or expected_id == wp.uint32(0)):
            return

        matrix_offset = ((frame_offset + batch_index) * view_count + view_index) * 16
        camera_x = (
            world_to_camera[matrix_offset] * point[0]
            + world_to_camera[matrix_offset + 1] * point[1]
            + world_to_camera[matrix_offset + 2] * point[2]
            + world_to_camera[matrix_offset + 3]
        )
        camera_y = (
            world_to_camera[matrix_offset + 4] * point[0]
            + world_to_camera[matrix_offset + 5] * point[1]
            + world_to_camera[matrix_offset + 6] * point[2]
            + world_to_camera[matrix_offset + 7]
        )
        predicted_depth = (
            world_to_camera[matrix_offset + 8] * point[0]
            + world_to_camera[matrix_offset + 9] * point[1]
            + world_to_camera[matrix_offset + 10] * point[2]
            + world_to_camera[matrix_offset + 11]
        )
        if (not wp.isfinite(camera_x) or not wp.isfinite(camera_y)
                or not wp.isfinite(predicted_depth)):
            return
        if predicted_depth <= 0.0:
            validity[index] = True
            return
        k_offset = view_index * 9
        homogeneous_x = (
            intrinsics[k_offset] * camera_x
            + intrinsics[k_offset + 1] * camera_y
            + intrinsics[k_offset + 2] * predicted_depth
        )
        homogeneous_y = (
            intrinsics[k_offset + 3] * camera_x
            + intrinsics[k_offset + 4] * camera_y
            + intrinsics[k_offset + 5] * predicted_depth
        )
        pixel_x = homogeneous_x / predicted_depth
        pixel_y = homogeneous_y / predicted_depth
        if not wp.isfinite(pixel_x) or not wp.isfinite(pixel_y):
            return
        if (pixel_x < -0.5 or pixel_x >= wp.float32(width) - 0.5
                or pixel_y < -0.5 or pixel_y >= wp.float32(height) - 0.5):
            validity[index] = True
            return

        pixel_column = int(wp.floor(pixel_x))
        pixel_row = int(wp.floor(pixel_y))
        image_offset = (batch_index * view_count + view_index) * height * width
        tolerance = absolute_tolerance + relative_tolerance * predicted_depth
        usable = False
        supported = False
        for offset_y in range(2):
            for offset_x in range(2):
                column = wp.clamp(pixel_column + offset_x, 0, width - 1)
                row = wp.clamp(pixel_row + offset_y, 0, height - 1)
                neighbor_index = image_offset + row * width + column
                neighbor_depth = depth_images[neighbor_index]
                neighbor_id = object_images[neighbor_index]
                if (wp.isfinite(neighbor_depth) and neighbor_depth > 0.0
                        and neighbor_id > wp.uint32(0)):
                    usable = True
                    if (neighbor_id == expected_id
                            and predicted_depth <= neighbor_depth + tolerance):
                        supported = True
        visibility[index] = supported
        validity[index] = usable

    _KERNELS[wp] = visibility_kernel
    return visibility_kernel


class WarpTrackingVisibility:
    """Keep camera and object metadata resident while evaluating frame batches."""

    def __init__(
        self,
        intrinsics: np.ndarray,
        world_to_camera: np.ndarray,
        point_object_ids: np.ndarray,
        image_hw: tuple[int, int],
        *,
        camera_origins: np.ndarray | None = None,
        windows: Any = None,
        batch_capacity: int = 32,
        device: str = "cuda:0",
    ) -> None:
        camera_k = np.asarray(intrinsics, dtype=np.float32)
        transforms = np.asarray(world_to_camera, dtype=np.float32)
        expected_ids = np.asarray(point_object_ids, dtype=np.uint32)
        self.wp = wp = load_cuda_warp()
        self.device = wp.get_device(device)
        self.visibility_kernel = _kernels(wp)
        wp.load_module(module=self.visibility_kernel.module, device=self.device)
        if windows is not None and windows.window_count:
            wp.load_module(module=windows.exclude_kernel.module, device=self.device)
        self.frame_count = len(transforms)
        self.view_count = len(camera_k)
        self.point_count = expected_ids.shape[1]
        self.height, self.width = map(int, image_hw)
        self.batch_capacity = min(int(batch_capacity), self.frame_count)
        self.windows = windows
        self.intrinsics = wp.array(camera_k.reshape(-1), dtype=wp.float32, device=self.device)
        self.world_to_camera = wp.array(transforms.reshape(-1), dtype=wp.float32, device=self.device)
        self.point_object_ids = wp.array(expected_ids.reshape(-1), dtype=wp.uint32, device=self.device)
        self.camera_origins = (
            wp.array(np.asarray(camera_origins, dtype=np.float32).reshape(-1, 3),
                     dtype=wp.vec3, device=self.device)
            if camera_origins is not None else None
        )
        point_size = self.batch_capacity * self.point_count
        image_size = self.batch_capacity * self.view_count * self.height * self.width
        observation_size = point_size * self.view_count
        self.positions_device = wp.empty(point_size, dtype=wp.vec3, device=self.device)
        self.depth_device = wp.empty(image_size, dtype=wp.float32, device=self.device)
        self.objects_device = wp.empty(image_size, dtype=wp.uint32, device=self.device)
        self.visibility_device = wp.empty(observation_size, dtype=wp.bool, device=self.device)
        self.validity_device = wp.empty_like(self.visibility_device)
        self.rejections_device = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._positions_host = wp.empty(point_size, dtype=wp.vec3, device="cpu", pinned=True)
        self._depth_host = wp.empty(image_size, dtype=wp.float32, device="cpu", pinned=True)
        self._objects_host = wp.empty(image_size, dtype=wp.uint32, device="cpu", pinned=True)
        self._visibility_host = wp.empty(observation_size, dtype=wp.bool, device="cpu", pinned=True)
        self._validity_host = wp.empty(observation_size, dtype=wp.bool, device="cpu", pinned=True)
        self._rejections_host = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True)
        self.host_positions = self._positions_host.numpy().reshape(self.batch_capacity, self.point_count, 3)
        image_shape = (self.batch_capacity, self.view_count, self.height, self.width)
        self.host_depth = self._depth_host.numpy().reshape(image_shape)
        self.host_objects = self._objects_host.numpy().reshape(image_shape)
        self._visibility_numpy = self._visibility_host.numpy()
        self._validity_numpy = self._validity_host.numpy()
        self._rejections_numpy = self._rejections_host.numpy()
        self._events = [wp.Event(self.device, enable_timing=True) for _ in range(4)]
        self.last_timings = {}
        self.window_rejections = 0

    def evaluate(
        self,
        positions: np.ndarray,
        depth_images: np.ndarray,
        object_images: np.ndarray,
        *,
        frame_offset: int,
        depth_absolute_tolerance: float,
        depth_relative_tolerance: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch; returned arrays use buffers reused by the next call."""
        count = len(positions)
        if count > self.batch_capacity:
            raise ValueError("frame batch exceeds allocated capacity")
        for target, source in (
            (self.host_positions[:count], positions),
            (self.host_depth[:count], depth_images),
            (self.host_objects[:count], object_images),
        ):
            if target.ctypes.data != source.ctypes.data:
                np.copyto(target, source)
        wp = self.wp
        observation_count = count * self.view_count * self.point_count
        image_count = count * self.view_count * self.height * self.width
        stream = wp.get_stream(self.device)
        stream.record_event(self._events[0])
        wp.copy(self.positions_device, self._positions_host, count=count * self.point_count, stream=stream)
        wp.copy(self.depth_device, self._depth_host, count=image_count, stream=stream)
        wp.copy(self.objects_device, self._objects_host, count=image_count, stream=stream)
        self.rejections_device.zero_()
        stream.record_event(self._events[1])
        wp.launch(
            self.visibility_kernel,
            dim=observation_count,
            inputs=[
                self.positions_device, self.intrinsics, self.world_to_camera,
                self.point_object_ids, self.depth_device, self.objects_device,
                int(frame_offset), count, self.view_count, self.point_count,
                self.height, self.width, float(depth_absolute_tolerance),
                float(depth_relative_tolerance),
            ],
            outputs=[self.visibility_device, self.validity_device],
            device=self.device,
        )
        if self.windows is not None:
            self.windows.apply_device(
                self.positions_device, self.camera_origins, self.visibility_device,
                self.rejections_device, frame_offset=frame_offset, batch_count=count,
                view_count=self.view_count, point_count=self.point_count,
            )
        stream.record_event(self._events[2])
        wp.copy(self._visibility_host, self.visibility_device, count=observation_count, stream=stream)
        wp.copy(self._validity_host, self.validity_device, count=observation_count, stream=stream)
        wp.copy(self._rejections_host, self.rejections_device, stream=stream)
        stream.record_event(self._events[3])
        # This is the existing readback boundary; timings add no synchronization.
        wp.synchronize_event(self._events[3])
        self.last_timings = {
            name: wp.get_event_elapsed_time(start, end, synchronize=False) / 1000
            for name, start, end in zip(
                ("gpu_upload", "gpu_execution", "gpu_readback"),
                self._events[:-1], self._events[1:], strict=True,
            )
        }
        self.window_rejections = int(self._rejections_numpy[0])
        shape = (count, self.view_count, self.point_count)
        return (
            self._visibility_numpy[:observation_count].reshape(shape),
            self._validity_numpy[:observation_count].reshape(shape),
        )

    def close(self) -> None:
        self.windows = None
        for name in tuple(vars(self)):
            if name.endswith(("_device", "_host", "_numpy")) or name in {
                "intrinsics", "world_to_camera", "point_object_ids", "camera_origins",
                "host_positions", "host_depth", "host_objects", "_events",
            }:
                setattr(self, name, None)
