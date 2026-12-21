import json

import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.windows import (
    WarpWindowOcclusion,
    WindowOcclusion,
)


@pytest.fixture
def layout(tmp_path):
    document = {
        "rooms": [{"id": "room", "polygon": {"exterior": [[0, 0], [2, 0], [2, 4], [0, 4]], "holes": []}}],
        "portals": [{"connector_type": "window", "rooms": ["room"],
                     "bounds_min": [1.9, 1, 1], "bounds_max": [2.1, 3, 3], "center": [2, 2, 2]}],
    }
    path = tmp_path / "scene_layout.json"
    path.write_text(json.dumps(document))
    return path


def test_window_rectangles_block_crossings_and_preserve_frames_and_foreground(layout):
    points = np.array([
        [4, 2, 2],  # Through the opening.
        [1, 2, 2],  # Foreground.
        [2, 2, 2],  # On the opening plane.
        [2.05, 2, 2],  # An opaque frame point in the portal bounds.
        [4, 2, 5],  # Above the opening.
        [4, 2, -1],  # Below the opening.
        [4, 5, 2],  # Beyond its horizontal extent.
        [4, 4, 2],  # Exactly on the opening edge.
    ], dtype=np.float32)
    occlusion = WindowOcclusion(layout)
    np.testing.assert_array_equal(
        occlusion.blocked(points, [0, 2, 2]),
        [True, False, False, False, False, False, False, True],
    )


def test_window_crossings_are_two_sided_and_broadcast(layout):
    points = np.array([[[4, 2, 2], [1, 2, 2]], [[0, 2, 2], [3, 2, 2]]])
    origins = np.array([[[0, 2, 2]], [[4, 2, 2]]])
    np.testing.assert_array_equal(WindowOcclusion(layout).blocked(points, origins), [[True, False], [True, False]])


def test_window_uses_opening_plane_not_its_bounding_box(layout):
    # The ray enters the portal's thick bounds after missing its opening edge.
    assert not WindowOcclusion(layout).blocked([[4, 1.95, 2]], [[0, 0, 2]])[0]


def test_parallel_zero_length_and_nonfinite_rays_do_not_cross(layout):
    points = [[0, 3, 2], [0, 2, 2], [float("nan"), 2, 2]]
    assert not WindowOcclusion(layout).blocked(points, [0, 2, 2]).any()


def test_frame_margin_does_not_expand_opening(layout):
    points = [[2.10005, 2, 2], [2.1002, 2, 2], [4, 2, 3.0002]]
    origins = [[0, 2, 2], [0, 2, 2], [0, 2, 3.0002]]
    np.testing.assert_array_equal(WindowOcclusion(layout).blocked(points, origins), [False, True, False])


def test_inside_one_portal_does_not_exempt_other_windows(layout):
    document = json.loads(layout.read_text())
    document["rooms"].append({"id": "second", "polygon": {"exterior": [[2, 0], [4, 0], [4, 4], [2, 4]], "holes": []}})
    document["portals"].append({"connector_type": "window", "rooms": ["second"],
                                "bounds_min": [3.9, 1, 1], "bounds_max": [4.1, 3, 3], "center": [4, 2, 2]})
    layout.write_text(json.dumps(document))
    assert WindowOcclusion(layout).blocked([[4, 2, 2]], [0, 2, 2])[0]


def test_connected_room_boundary_nearest_portal_center_is_selected(layout):
    document = json.loads(layout.read_text())
    document["rooms"].append({"id": "second", "polygon": {"exterior": [[2.05, 0], [4, 0], [4, 4], [2.05, 4]], "holes": []}})
    document["portals"][0]["rooms"].append("second")
    layout.write_text(json.dumps(document))
    occlusion = WindowOcclusion(layout)
    np.testing.assert_array_equal(occlusion.corners[:, 0], [2])


@pytest.mark.parametrize("cls", [WindowOcclusion, WarpWindowOcclusion])
def test_empty_windows_need_no_cuda_and_preserve_broadcast_shape(tmp_path, cls):
    path = tmp_path / "scene_layout.json"
    path.write_text(json.dumps({"rooms": [], "portals": []}))
    result = cls(path).blocked(np.zeros((2, 4, 3)), np.zeros((2, 1, 3)))
    assert result.shape == (2, 4)
    assert result.dtype == bool
    assert not result.any()


def test_prepared_openings_match_layout_geometry(layout, tmp_path):
    original = WindowOcclusion(layout)
    prepared = tmp_path / "windows.npz"
    np.savez(prepared, **{name: getattr(original, name) for name in
             ("corners", "edges", "bounds_min", "bounds_max")})
    points = [[4, 2, 2], [1, 2, 2], [4, 5, 2], [2.05, 2, 2]]
    np.testing.assert_array_equal(WindowOcclusion(prepared).blocked(points, [0, 2, 2]),
                                  original.blocked(points, [0, 2, 2]))
