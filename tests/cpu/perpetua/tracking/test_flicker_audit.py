import json
import shutil

import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.flicker_audit import (
    analyse_flicker_audit,
    plan_flicker_audit,
)


def _json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))


def _fixture(tmp_path, visibility, depth=None):
    visible = np.asarray(visibility, dtype=bool)
    if visible.ndim == 1:
        visible = visible[:, None]
    frames, points = visible.shape
    tracking, render, plan, output = [tmp_path / name for name in ("tracking", "render", "plan", "audit")]
    annotations = tracking / "annotations"
    camera = render / "Camera_View0"
    (annotations / "0").mkdir(parents=True)
    camera.mkdir(parents=True)
    np.save(annotations / "tracks_xyz.npy", np.broadcast_to(
        np.array([2, 2, 2], np.float32), (frames, points, 3),
    ).copy())
    np.save(annotations / "0/visibility.npy", visible)
    np.save(annotations / "0/intrinsics.npy", np.array([1, 1, 0, 0], np.float32))
    np.save(annotations / "0/extrinsics_w2c.npy", np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0))
    queries = np.ones((points, 4), dtype=np.float32)
    queries[:, 2] = np.argmax(visible, axis=0)
    queries[:, 3] = 0
    np.save(annotations / "queries_xytv.npy", queries)
    np.savez(tracking / "descriptors.npz", object_names=np.full(points, "Wall"),
             categories=np.ones(points, dtype=np.uint8))
    _json(tracking / "tracking_manifest.json", {
        "annotations": "annotations", "camera_names": ["Camera_View0"],
        "timeline": {"start_frame": 11, "end_frame": 10 + frames, "fps": 30},
        "image_hw": [3, 3],
    })
    np.savez(camera / "camera.npz", T=np.repeat(np.eye(4)[None], frames, axis=0))
    _json(camera / "object-index-table.json", ["none", "Wall", "Occluder"])
    for frame in range(frames):
        value = 2 if depth is None else depth[frame]
        np.save(camera / f"depth_{frame + 11:04d}.npy", np.full((3, 3), value, np.float32))
        np.save(camera / f"object_{frame + 11:04d}.npy", np.ones((3, 3), np.uint32))
    return tracking, render, plan, output


def _audit(paths, layout=None):
    tracking, render, plan, output = paths
    temporal = plan_flicker_audit(tracking, plan)
    report = analyse_flicker_audit(tracking, render, layout, plan, output)
    return temporal, report


@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize("inside", [False, True])
def test_legitimate_short_occlusion_or_glimpse_is_only_a_flag(tmp_path, length, inside):
    visible = [not inside] * 2 + [inside] * length + [not inside] * 2
    paths = _fixture(tmp_path, visible, depth=[2 if value else 1 for value in visible])
    source_before = (paths[0] / "annotations/0/visibility.npy").read_bytes()
    temporal, report = _audit(paths)
    kind = "visible_flashes" if inside else "hidden_gaps"
    assert temporal["counts"][kind][str(length)] == 1
    assert report["status"] == "passed"
    assert report["checks"]["saved_visible_expected_hidden"] == 0
    assert report["checks"]["saved_hidden_expected_visible"] == 0
    assert report["coverage"]["selected_observations"] == len(visible)
    assert (paths[0] / "annotations/0/visibility.npy").read_bytes() == source_before


@pytest.mark.parametrize("incorrect_visible", [False, True])
def test_incorrect_short_run_produces_consistency_failure(tmp_path, incorrect_visible):
    visible = [not incorrect_visible] * 3 + [incorrect_visible] + [not incorrect_visible] * 3
    paths = _fixture(tmp_path, visible, depth=[1 if incorrect_visible else 2] * 7)
    _, report = _audit(paths)
    key = "saved_visible_expected_hidden" if incorrect_visible else "saved_hidden_expected_visible"
    assert report["status"] == "failed"
    assert report["checks"][key] == 1
    example = report["mismatch_examples"][0]
    assert example["frame"] == 3
    assert example["render_frame"] == 14
    assert example["expected_object_id"] == 1
    assert example["neighbor_object_ids"] == [1, 1, 1, 1]
    assert example["pixel_xy"] == [1, 1]


def test_boundary_runs_are_not_short_run_candidates(tmp_path):
    visible = np.ones((8, 67), dtype=bool)
    visible[:, :64] = np.arange(8)[:, None] % 2 == 0
    visible[:2, 64] = False
    visible[-2:, 65] = False
    paths = _fixture(tmp_path, visible)
    plan = plan_flicker_audit(paths[0], paths[2])
    with np.load(paths[2] / "selection.npz") as archive:
        selected = archive["selection"]
    assert not selected[:, :, 64:].any()
    assert plan["counts"]["visible_flashes"]["2"] == 0
    assert plan["counts"]["hidden_gaps"]["2"] == 0
    assert len(plan["views"][0]["ranked_tracks"]) == 64
    assert plan["views"][0]["ranked_tracks"][0]["track"] == 0


def test_unranked_short_runs_still_select_their_full_context(tmp_path):
    visible = np.ones((9, 65), dtype=bool)
    visible[:, :64] = np.arange(9)[:, None] % 2 == 0
    visible[3:5, 64] = False
    paths = _fixture(tmp_path, visible)
    plan_flicker_audit(paths[0], paths[2])
    with np.load(paths[2] / "selection.npz") as archive:
        np.testing.assert_array_equal(np.flatnonzero(archive["selection"][0, :, 64]), [2, 3, 4, 5])


def test_constant_tracks_need_no_render_arrays(tmp_path):
    paths = _fixture(tmp_path, [True] * 7)
    shutil.rmtree(paths[1])
    temporal, report = _audit(paths)
    assert temporal["required_frames"] == {"Camera_View0": []}
    assert report["status"] == "passed"
    assert report["coverage"]["selected_observations"] == 0
    assert report["coverage"]["total_observations"] == 7


def test_invalid_data_is_reported_separately_from_occlusion(tmp_path):
    paths = _fixture(tmp_path, [True, True, True, False, True, True, True],
                     depth=[2, 2, 2, np.nan, 2, 2, 2])
    _, report = _audit(paths)
    assert report["status"] == "failed"
    assert report["checks"]["invalid_observations"] == 1
    assert report["checks"]["saved_hidden_expected_visible"] == 0
    assert report["mismatch_examples"][0]["valid"] is False


def test_depth_and_identity_must_support_the_same_pixel(tmp_path):
    paths = _fixture(tmp_path, [False, False, True, False, False])
    for frame in range(11, 16):
        depth = np.full((3, 3), 3, np.float32)
        objects = np.full((3, 3), 2, np.uint32)
        depth[1, 1], objects[1, 1] = 1, 1
        np.save(paths[1] / "Camera_View0" / f"depth_{frame:04d}.npy", depth)
        np.save(paths[1] / "Camera_View0" / f"object_{frame:04d}.npy", objects)
    _, report = _audit(paths)
    assert report["checks"]["saved_visible_expected_hidden"] == 1
    assert report["checks"]["depth_supported_observations"] == 0


def test_windows_exclude_depth_supported_observations(tmp_path):
    paths = _fixture(tmp_path, [False, False, True, False, False])
    layout = tmp_path / "layout.json"
    _json(layout, {
        "rooms": [{"id": "room", "polygon": {"exterior": [[0, 0], [1, 0], [1, 2], [0, 2]], "holes": []}}],
        "portals": [{"connector_type": "window", "rooms": ["room"],
                     "bounds_min": [.9, 0, 0], "bounds_max": [1.1, 2, 3], "center": [1, 1, 1.5]}],
    })
    _, report = _audit(paths, layout)
    assert report["checks"]["window_excluded_observations"] == 5
    assert report["checks"]["saved_visible_expected_hidden"] == 1
    assert report["mismatch_examples"][0]["window_blocked"] is True


def test_window_rays_use_original_camera_origins(tmp_path, monkeypatch):
    from perpetua.pipelines.shared.tracking import windows

    paths = _fixture(tmp_path, [False, True, False])
    camera_to_world = np.repeat(np.eye(4)[None], 3, axis=0)
    camera_to_world[:, :3, 3] = [100, 200, 300]
    np.savez(paths[1] / "Camera_View0/camera.npz", T=camera_to_world)
    seen = []

    class Window:
        def __init__(self, _path):
            pass

        def blocked(self, points, origin):
            seen.append(origin.copy())
            return np.zeros(len(points), dtype=bool)

    monkeypatch.setattr(windows, "WindowOcclusion", Window)
    _audit(paths, tmp_path / "layout.json")
    np.testing.assert_array_equal(seen, [[100, 200, 300]] * 3)


def test_each_view_has_independent_selection_and_query_visibility(tmp_path):
    paths = _fixture(tmp_path, [True, False, True], depth=[2, 1, 2])
    tracking, render, plan, output = paths
    manifest_path = tracking / "tracking_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["camera_names"].append("Camera_View1")
    _json(manifest_path, manifest)
    second = tracking / "annotations/1"
    second.mkdir()
    np.save(second / "visibility.npy", np.ones((3, 1), bool))
    queries = np.load(tracking / "annotations/queries_xytv.npy")
    queries[:, 3] = 1
    np.save(tracking / "annotations/queries_xytv.npy", queries)
    temporal, report = _audit(paths)
    assert temporal["required_frames"] == {"Camera_View0": [0, 1, 2], "Camera_View1": []}
    assert report["checks"]["query_not_visible"] == 0
    assert report["checks"]["never_visible_tracks"] == 0
    assert report["coverage"] == {"selected_observations": 3, "total_observations": 6, "fraction": .5}
    assert report["status"] == "passed"


def test_query_and_never_visible_counts_are_not_temporal_flags(tmp_path):
    paths = _fixture(tmp_path, [False] * 5)
    _, report = _audit(paths)
    assert report["checks"]["query_not_visible"] == 1
    assert report["checks"]["never_visible_tracks"] == 1
    assert report["status"] == "failed"
    assert report["coverage"]["selected_observations"] == 0


def test_mismatch_examples_are_capped_and_counts_cover_all_selected(tmp_path):
    visible = np.ones((5, 250), dtype=bool)
    visible[2] = False
    paths = _fixture(tmp_path, visible)
    _, report = _audit(paths)
    assert report["checks"]["saved_hidden_expected_visible"] == 250
    assert len(report["mismatch_examples"]) == 200
    assert len(report["views"][0]["short_run_examples"]) == 64
