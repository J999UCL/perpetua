import json

import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.windows import (
    WarpWindowOcclusion,
    WindowOcclusion,
)


def test_cuda_window_intersections_match_numpy(tmp_path):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("NVIDIA Warp CUDA is unavailable")
    path = tmp_path / "scene_layout.json"
    path.write_text(json.dumps({
        "rooms": [{"id": "room", "polygon": {"exterior": [[0, 0], [2, 0], [2, 4], [0, 4]], "holes": []}}],
        "portals": [{"connector_type": "window", "rooms": ["room"],
                     "bounds_min": [1.9, 1, 1], "bounds_max": [2.1, 3, 3], "center": [2, 2, 2]}],
    }))
    rng = np.random.default_rng(30)
    points = rng.uniform([-1, -1, -1], [5, 5, 5], size=(2, 1000, 3)).astype(np.float32)
    points[:, :5] = [[2, 2, 2], [2.10005, 2, 2], [2.1002, 2, 2], [4, 4, 2], [4, 2, 4]]
    origins = np.array([[[0, 2, 2]], [[4, 2, 2]]], dtype=np.float32)
    np.testing.assert_array_equal(
        WarpWindowOcclusion(path).blocked(points, origins),
        WindowOcclusion(path).blocked(points, origins),
    )


def test_window_pass_uses_shared_points_and_skips_invisible_observations(tmp_path):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("NVIDIA Warp CUDA is unavailable")
    path = tmp_path / "openings.npz"
    np.savez(path, corners=np.array([[2, 1, 1]], np.float32),
             edges=np.array([[0, 2, 0]], np.float32),
             bounds_min=np.array([[1.9, 1, 1]], np.float32),
             bounds_max=np.array([[2.1, 3, 3]], np.float32))
    windows = WarpWindowOcclusion(path)
    points = np.array([[[4, 2, 2], [1, 2, 2]], [[4, 2, 2], [1, 2, 2]]], np.float32)
    origins = np.array([[[100, 100, 100], [100, 100, 100]],
                        [[0, 2, 2], [4, 2, 2]], [[0, 2, 2], [4, 2, 2]]], np.float32)
    initial = np.array([[[True, True], [True, True]], [[False, True], [True, False]]])
    visible = wp.array(initial.ravel(), dtype=wp.bool, device="cuda:0")
    rejected = wp.zeros(1, dtype=wp.int32, device="cuda:0")
    windows.apply_device(
        wp.array(points.reshape(-1, 3), dtype=wp.vec3, device="cuda:0"),
        wp.array(origins.reshape(-1, 3), dtype=wp.vec3, device="cuda:0"),
        visible, rejected, frame_offset=1, batch_count=2, view_count=2, point_count=2,
    )
    expected = initial & ~WindowOcclusion(path).blocked(points[:, None], origins[1:, :, None])
    np.testing.assert_array_equal(visible.numpy().reshape(initial.shape), expected)
    assert rejected.numpy()[0] == np.count_nonzero(initial & ~expected)
