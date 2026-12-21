import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.glass import WarpGlassOcclusion


def test_glass_blocks_only_finite_segments_up_to_the_target(tmp_path):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("NVIDIA Warp CUDA is unavailable")
    path = tmp_path / "glass.npz"
    np.savez(path, vertices=np.array([[-2, -2, 2], [2, -2, 2], [2, 2, 2], [-2, 2, 2]], np.float32),
             triangles=np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    occlusion = WarpGlassOcclusion(path)
    # Include back-side hits, a pane endpoint, finite range and a miss outside the pane.
    points = np.array([[[0, 0, 1], [0, 0, 2], [0, 0, 3], [5, 0, 3]],
                       [[0, 0, 3], [0, 0, 2], [0, 0, 1], [5, 0, 1]]], np.float32)
    origins = np.array([[[0, 0, 0]], [[0, 0, 4]]], np.float32)
    np.testing.assert_array_equal(occlusion.blocked(points, origins),
                                  [[False, True, True, False], [False, True, True, False]])
