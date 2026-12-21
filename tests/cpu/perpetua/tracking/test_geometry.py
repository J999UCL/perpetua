import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.geometry import (
    c2w_to_w2c,
    integer_center_in_bounds,
    nearest_pixel_indices,
    project_world_points,
    unproject_pixels,
)


def test_integer_center_projection_roundtrip_with_rigid_camera_pose() -> None:
    intrinsics = np.array([[400.0, 0.0, 320.0], [0.0, 420.0, 240.0], [0.0, 0.0, 1.0]])
    c2w = np.array(
        [
            [0.0, 0.0, 1.0, 2.0],
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    pixels = np.array([[0, 0], [320, 240], [639, 479]])
    depth = np.array([1.5, 3.0, 7.25])

    world_points = unproject_pixels(pixels, depth, intrinsics, c2w)
    projected, projected_depth = project_world_points(
        world_points, intrinsics, c2w_to_w2c(c2w)
    )

    np.testing.assert_allclose(projected, pixels, atol=1e-10)
    np.testing.assert_allclose(projected_depth, depth, atol=1e-10)


def test_c2w_to_w2c_accepts_exported_rotation_drift() -> None:
    c2w = np.array(
        [
            [0.0, -1.0, 0.0, 3.0],
            [1.0, 0.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_allclose(c2w_to_w2c(c2w) @ c2w, np.eye(4), atol=1e-12)

    drifted = c2w.copy()
    drifted[0, 0] = 1e-6
    assert np.isfinite(c2w_to_w2c(drifted)).all()

    malformed = c2w.copy()
    malformed[3, 3] = 2.0
    with pytest.raises(ValueError, match="bottom row"):
        c2w_to_w2c(malformed)


def test_integer_center_bounds_and_nearest_indices_agree_at_half_pixels() -> None:
    pixels = np.array(
        [
            [-0.5, -0.5],
            [0.49, 0.49],
            [0.5, 0.5],
            [3.499999, 2.499999],
            [3.5, 1.0],
            [1.0, 2.5],
            [np.nan, 1.0],
        ]
    )

    np.testing.assert_array_equal(
        integer_center_in_bounds(pixels, image_width=4, image_height=3),
        [True, True, True, True, False, False, False],
    )
    np.testing.assert_array_equal(
        nearest_pixel_indices(pixels[:4]),
        [[0, 0], [0, 0], [1, 1], [3, 2]],
    )


def test_projection_preserves_signed_camera_forward_depth() -> None:
    pixels, depth = project_world_points(
        np.array([[2.0, 4.0, 2.0], [1.0, 1.0, -1.0]]),
        np.eye(3),
        np.eye(4),
    )

    np.testing.assert_allclose(pixels, [[1.0, 2.0], [-1.0, -1.0]])
    np.testing.assert_allclose(depth, [2.0, -1.0])
