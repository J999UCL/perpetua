import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.visibility import (
    depth_consistent_visibility,
    evaluate_visibility,
    project_visibility_points,
)


def _visibility(pixels, predicted, depth, objects=None, **kwargs):
    if objects is None:
        objects = np.full(depth.shape, 7)
    return depth_consistent_visibility(pixels, predicted, 7, depth, objects, **kwargs)


def test_projection_preserves_warp_float32_order_at_pixel_boundaries() -> None:
    points = [[12.487302780151367, -1.2704204320907593, 18.59151840209961]]
    camera_k = [[300, 0, 255.5], [0, 300, 143.5], [0, 0, 1]]
    pixels, depth = project_visibility_points(points, camera_k, np.eye(4))
    assert pixels.dtype == depth.dtype == np.float32
    np.testing.assert_array_equal(pixels, [[457.0000305175781, 122.99999237060547]])
    np.testing.assert_array_equal(np.floor(pixels), [[457, 122]])


def test_sloping_surface_remains_visible_at_fractional_projection() -> None:
    rows, columns = np.mgrid[:7, :8]
    depth = 1.0 / (0.1 + 0.002 * columns - 0.001 * rows)
    pixels = np.array([[x, 2.35] for x in (2.1, 2.49, 2.51, 2.9, 3.49, 3.51)])
    predicted = 1.0 / (0.1 + 0.002 * pixels[:, 0] - 0.001 * pixels[:, 1])
    nearest = np.floor(pixels + 0.5).astype(int)
    assert np.any(np.abs(predicted - depth[nearest[:, 1], nearest[:, 0]])
                  > 0.005 + 0.001 * predicted)
    assert _visibility(pixels, predicted, depth).all()


def test_visibility_clips_four_neighbors_at_image_edges() -> None:
    pixels = np.array([[-0.5, 1], [0.49, 1], [1, 1], [2, 1], [3.49, 1],
                       [3.5, 1], [1, -0.5], [1, 2.5]])
    visible = _visibility(pixels, 2, np.full((3, 4), 2.0))
    np.testing.assert_array_equal(visible, [True, True, True, True, True,
                                          False, True, False])
    assert _visibility([[0, 0]], 2, np.full((1, 1), 2.0)).item()


def test_only_a_closer_rendered_surface_occludes_same_object_points() -> None:
    predicted = np.array([2, 2.001, 2.01, 2.1, 1.999, 1.5, -1, np.nan])
    visible = _visibility(np.tile([2, 2], (len(predicted), 1)), predicted,
                          np.full((5, 5), 2.0))
    np.testing.assert_array_equal(visible, [True, True, False, False,
                                          True, True, False, False])


@pytest.mark.parametrize('offset', [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_one_pixel_matching_both_depth_and_identity_is_sufficient(offset) -> None:
    objects = np.full((5, 5), 8)
    objects[offset] = 7
    depth = np.full((5, 5), 1.0)
    depth[offset] = 2
    assert _visibility([[2.25, 2.75]], 2, depth, objects).item()


def test_depth_and_identity_from_different_pixels_do_not_support_visibility() -> None:
    objects = np.full((5, 5), 8)
    objects[2, 2] = 7
    depth = np.full((5, 5), 3.0)
    depth[2, 2] = 1
    visible, valid = evaluate_visibility([[2.25, 2.75]], 2, 7, depth, objects)
    assert not visible.item()
    assert valid.item()


def test_neighbors_are_floor_and_floor_plus_one_even_at_integer_centers() -> None:
    objects = np.full((5, 5), 8)
    depth = np.full((5, 5), 2.0)
    objects[1, 1] = 7  # Old 3x3 patch included this; the four neighbors do not.
    assert not _visibility([[2, 2]], 2, depth, objects).item()
    objects[3, 3] = 7
    assert _visibility([[2, 2]], 2, depth, objects).item()


@pytest.mark.parametrize('invalid', [0, -1, np.inf, np.nan])
def test_missing_neighbors_do_not_reject_a_supported_observation(invalid) -> None:
    depth = np.full((5, 5), invalid)
    depth[2, 3] = 2
    assert _visibility([[2.25, 2.25]], 2, depth).item()


def test_curvature_and_depth_steps_do_not_require_a_planar_neighborhood() -> None:
    rows, columns = np.mgrid[-2:3, -2:3]
    curved = 2.0 + 0.02 * (rows**2 + columns**2)
    assert _visibility([[2, 2]], 2, curved).item()
    step = np.full((5, 5), 1.0)
    step[:, 3:] = 2
    assert _visibility([[2.4, 2]], 2, step).item()


def test_tolerance_boundary_uses_float32_inclusive_comparison() -> None:
    tolerance = np.float32(0.007)
    limit = np.float32(2) + tolerance
    predicted = [np.nextafter(limit, np.float32(-np.inf)), limit,
                 np.nextafter(limit, np.float32(np.inf))]
    visible = _visibility([[2, 2]] * 3, predicted, np.full((5, 5), 2.0),
                          depth_absolute_tolerance=float(tolerance),
                          depth_relative_tolerance=0)
    np.testing.assert_array_equal(visible, [True, True, False])


def test_invalid_data_is_distinct_from_occlusion() -> None:
    depth = np.full((4, 4), np.nan)
    objects = np.full((4, 4), 7)
    visible, valid = evaluate_visibility([[1, 1]], 2, 7, depth, objects)
    assert not visible.item() and not valid.item()
    depth[1, 1] = 1  # Actual same-object occlusion is a valid evaluation.
    visible, valid = evaluate_visibility([[1, 1]], 2, 7, depth, objects)
    assert not visible.item() and valid.item()
    objects[1, 1] = 8  # A different occluder also supplies usable data.
    visible, valid = evaluate_visibility([[1, 1]], 2, 7, depth, objects)
    assert not visible.item() and valid.item()
    objects[1, 1] = 0  # Missing object identity cannot supply a usable sample.
    visible, valid = evaluate_visibility([[1, 1]], 2, 7, depth, objects)
    assert not visible.item() and not valid.item()


def test_invalid_expected_identity_and_projection_are_not_occlusion() -> None:
    visible, valid = evaluate_visibility(
        [[1, 1], [1, 1], [np.nan, 1], [1, 1]], [2, 2, 2, np.nan],
        [0, -1, 7, 7], np.full((4, 4), 2), np.full((4, 4), 7),
    )
    assert not visible.any() and not valid.any()


def test_outside_and_behind_camera_need_no_depth_data() -> None:
    visible, valid = evaluate_visibility(
        [[-1, 1], [4, 1], [1, 1], [np.nan, np.nan]], [2, 2, -1, 0],
        7, np.full((4, 4), np.nan), np.zeros((4, 4)),
    )
    assert not visible.any() and valid.all()


def test_visibility_preserves_chunk_shape_and_empty_inputs() -> None:
    visible = _visibility(np.full((2, 3, 2), 2), np.full((2, 1), 2),
                          np.full((5, 5), 2.0))
    assert visible.shape == (2, 3) and visible.all()
    visible, valid = evaluate_visibility(np.empty((0, 2)), np.empty(0), 7,
                                         np.full((5, 5), 2.0), np.full((5, 5), 7))
    assert visible.shape == valid.shape == (0,)
    assert _visibility([2, 2], 2, np.full((5, 5), 2.0)).item()
