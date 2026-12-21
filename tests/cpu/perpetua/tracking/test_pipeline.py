# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from perpetua.pipelines.shared.package import _foreground_mask_frames
from perpetua.pipelines.shared.tracking.candidate_generation import (
    _concatenate_tables,
    _descriptor_deduplication_indices,
    _source_consistent_descriptors,
)
from perpetua.pipelines.shared.tracking.candidate_generation import (
    generate_candidates as generate_candidates_stage,
)
from perpetua.pipelines.shared.tracking.geometry import (
    integer_center_in_bounds,
    project_world_points,
)
from perpetua.pipelines.shared.tracking.merge_package import (
    _selected_candidate_indices,
)
from perpetua.pipelines.shared.tracking.merge_package import (
    merge_and_package as merge_and_package_stage,
)
from perpetua.pipelines.shared.tracking.pipeline import (
    TrackingPipelinePaths,
    evaluate_shard,
    generate_candidates,
    merge_and_package,
    run_tracking_pipeline,
)
from perpetua.pipelines.shared.tracking.render_data import (
    RenderSequence,
)
from perpetua.pipelines.shared.tracking.shard_evaluation import (
    _exported_projection_inputs,
)
from perpetua.pipelines.shared.tracking.shard_evaluation import (
    evaluate_shard as evaluate_shard_stage,
)
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
    TrackingConfig,
)


def _world_table(points, names, views, frames, pixels, categories) -> DescriptorTable:
    count = len(points)
    return DescriptorTable(
        kinds=np.full(count, DescriptorKind.WORLD, dtype=np.uint8),
        categories=np.asarray(categories, dtype=np.uint8),
        object_names=np.asarray(names),
        positions=np.asarray(points, dtype=np.float64),
        face_indices=np.full(count, -1, dtype=np.int64),
        triangle_vertices=np.full((count, 3), -1, dtype=np.int64),
        barycentric=np.zeros((count, 3), dtype=np.float64),
        source_views=np.asarray(views, dtype=np.int32),
        source_frames=np.asarray(frames, dtype=np.int32),
        source_pixels_xy=np.asarray(pixels, dtype=np.float64),
    )


def test_public_pipeline_facade_reexports_decomposed_stages() -> None:
    assert generate_candidates is generate_candidates_stage
    assert evaluate_shard is evaluate_shard_stage
    assert merge_and_package is merge_and_package_stage


def test_candidate_generation_allows_an_empty_population() -> None:
    table = _concatenate_tables(())

    assert len(table) == 0
    assert table.positions.shape == (0, 3)


def test_shard_projection_uses_exported_float32_precision() -> None:
    boundary_x = np.nextafter(3.5, -np.inf)
    world = np.array([[boundary_x, 0.0, 1.0]], dtype=np.float64)

    projected_world, intrinsics, w2c = _exported_projection_inputs(
        world,
        np.eye(3, dtype=np.float64),
        np.eye(4, dtype=np.float64),
    )

    assert world[0, 0] < 3.5
    assert projected_world.dtype == np.float32
    assert intrinsics.dtype == np.float32
    assert w2c.dtype == np.float32
    assert projected_world[0, 0] == 3.5
    original_pixels, _ = project_world_points(world, np.eye(3), np.eye(4))
    exported_pixels, _ = project_world_points(projected_world, intrinsics, w2c)
    assert integer_center_in_bounds(original_pixels, 4, 1)[0]
    assert not integer_center_in_bounds(exported_pixels, 4, 1)[0]


def _render_view(root, name: str) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    intrinsics = np.array([[10.0, 0, 4.0], [0, 10.0, 4.0], [0, 0, 1]])
    (directory / "object-index-table.json").write_text(
        json.dumps(["none", "floor", "actor"]), encoding="utf-8"
    )
    object_ids = np.ones((8, 8), dtype=np.uint32)
    object_ids[:3, :3] = 2
    for frame in (1, 2):
        np.save(directory / f"depth_{frame:04d}.npy", np.full((8, 8), 5, np.float32))
        np.save(directory / f"object_{frame:04d}.npy", object_ids)
    np.savez(
        directory / "camera.npz",
        K=np.repeat(intrinsics[None], 2, axis=0),
        T=np.repeat(np.eye(4)[None], 2, axis=0),
        HW=np.repeat(np.array([[8, 8]]), 2, axis=0),
    )


def _render_view_with_hair(root, name: str) -> None:
    _render_view(root, name)
    directory = root / name
    (directory / "object-index-table.json").write_text(
        json.dumps(["none", "floor", "hair", "actor"]), encoding="utf-8"
    )
    object_ids = np.full((8, 8), 2, dtype=np.uint32)
    object_ids[1:6, 1:6] = 1
    object_ids[6, 6] = 3
    for frame in (1, 2):
        np.save(directory / f"object_{frame:04d}.npy", object_ids)


def test_foreground_mask_includes_actor_mesh_and_render_only_geometry(tmp_path) -> None:
    render_root = tmp_path / "renders"
    _render_view_with_hair(render_root, "camera")
    view = RenderSequence.load(render_root, ("camera",), (1, 2)).views[0]

    masks = np.stack(
        tuple(_foreground_mask_frames(view, (1, 2), frozenset({"actor", "hair"})))
    )

    expected = np.ones((2, 8, 8), dtype=bool)
    expected[:, 1:6, 1:6] = False
    expected[:, 6, 6] = True
    np.testing.assert_array_equal(masks, expected)


def test_merge_uses_only_available_visible_points() -> None:
    table = _world_table(
        np.zeros((5, 3)),
        ["floor", "floor", "actor", "actor", "actor"],
        np.zeros(5),
        np.ones(5),
        np.zeros((5, 2)),
        [
            PointCategory.SCENE,
            PointCategory.SCENE,
            PointCategory.ACTOR,
            PointCategory.ACTOR,
            PointCategory.ACTOR,
        ],
    )

    selected = _selected_candidate_indices(
        table,
        np.array([True, False, True, False, True]),
        actor_target=8,
    )

    np.testing.assert_array_equal(selected, [0, 2, 4])


def test_candidate_generation_excludes_render_only_hair(
    tmp_path, monkeypatch
) -> None:
    scene = tmp_path / "scene.blend"
    scene.write_bytes(b"blend")
    actor_recipe = tmp_path / "actor_recipe.json"
    actor_recipe.write_text("{}", encoding="utf-8")
    render_root = tmp_path / "renders"
    _render_view_with_hair(render_root, "camera")

    from perpetua.pipelines.shared.tracking import (
        scene as scene_backend,
    )

    monkeypatch.setattr(scene_backend, "open_scene", lambda _path: None)
    monkeypatch.setattr(scene_backend, "assert_open_scene", lambda _path: None)
    monkeypatch.setattr(scene_backend, "load_actor_mesh_names", lambda _path: ("actor",))
    monkeypatch.setattr(
        scene_backend,
        "load_actor_render_only_object_names",
        lambda _path: ("hair",),
        raising=False,
    )

    def attach(
        points, names, source_view, source_frame, pixels, _actors, *, reference_frame
    ):
        assert reference_frame == 1
        return _world_table(
            points,
            names,
            np.full(len(points), source_view),
            np.full(len(points), source_frame),
            pixels,
            np.full(len(points), PointCategory.SCENE),
        )

    monkeypatch.setattr(scene_backend, "attach_rendered_points", attach)
    monkeypatch.setattr(
        scene_backend,
        "sample_actor_descriptors",
        lambda _names, frame, count, _seed: _world_table(
            np.repeat([[0.25, 0.25, 5.0]], count, axis=0),
            ["actor"] * count,
            np.full(count, -1),
            np.full(count, frame),
            np.full((count, 2), -1),
            np.full(count, PointCategory.ACTOR),
        ),
    )
    monkeypatch.setattr(
        scene_backend,
        "evaluate_descriptors",
        lambda table, _frame: (table.positions.copy(), table.object_names.copy()),
    )
    paths = TrackingPipelinePaths(
        scene,
        actor_recipe,
        render_root,
        tmp_path / "work",
        tmp_path / "output",
    )

    generate_candidates_stage(
        paths,
        TrackingConfig(
            1,
            2,
            30,
            ("camera",),
            points_per_view=4,
            actor_fraction=0.25,
            actor_oversample_factor=1,
            deduplication_radius_m=1e-8,
            stable_border_pixels=1,
        ),
    )

    candidates, _metadata = DescriptorTable.load(paths.candidates_path)
    assert "hair" not in set(candidates.object_names.tolist())


def test_descriptor_deduplication_uses_surface_owner_and_canonical_position() -> None:
    table = _world_table(
        [[10, 0, 0], [20, 0, 0], [10, 0, 0]],
        ["moving", "moving", "other"],
        [0, 1, 2],
        [1, 101, 1],
        [[1, 1], [2, 2], [1, 1]],
        [PointCategory.DYNAMIC_OBJECT] * 3,
    )
    canonical_world = np.array([[0, 0, 0], [0.001, 0, 0], [0, 0, 0]])

    kept = _descriptor_deduplication_indices(table, canonical_world, radius=0.005)

    assert kept.tolist() == [0, 2]


def test_descriptor_deduplication_preserves_nearby_distinct_faces() -> None:
    original = _world_table(
        [[0, 0, 0], [0.001, 0, 0]],
        ["thin_mesh", "thin_mesh"],
        [0, 1],
        [1, 1],
        [[1, 1], [2, 2]],
        [PointCategory.SCENE] * 2,
    )
    columns = {
        name: getattr(original, name) for name in DescriptorTable.__dataclass_fields__
    }
    columns["face_indices"] = np.array([3, 4])
    table = DescriptorTable(**columns)

    kept = _descriptor_deduplication_indices(
        table,
        np.array([[0, 0, 0], [0.001, 0, 0]]),
        radius=0.005,
    )

    assert kept.tolist() == [0, 1]


def test_source_consistency_rejects_attachment_shifted_from_rendered_pixel(
    tmp_path,
) -> None:
    for name in ("a", "b", "c", "d"):
        _render_view(tmp_path, name)
    view = RenderSequence.load(tmp_path, ("a", "b", "c", "d"), (1, 2)).views[0]
    table = _world_table(
        [[-0.1, -0.25, 5.0]],
        ["floor"],
        [0],
        [1],
        [[3.0, 3.0]],
        [PointCategory.SCENE],
    )
    config = TrackingConfig(1, 2, 30, ("a", "b", "c", "d"))

    accepted = _source_consistent_descriptors(
        table,
        table.positions,
        view,
        1,
        config,
    )

    assert len(accepted) == 0


def test_source_consistency_rejects_windows_before_accepting_an_anchor(tmp_path) -> None:
    _render_view(tmp_path, "camera")
    view = RenderSequence.load(tmp_path, ("camera",), (1, 2)).views[0]
    table = _world_table(
        [[0.25, 0.25, 5.0], [1.25, 0.25, 5.0]], ["floor", "floor"],
        [0, 0], [1, 1], [[4, 4], [6, 4]], [PointCategory.SCENE] * 2,
    )
    config = TrackingConfig(1, 2, 30, ("camera",))
    assert len(_source_consistent_descriptors(table, table.positions, view, 1, config)) == 2

    class Windows:
        def blocked(self, points, origin):
            np.testing.assert_array_equal(points, table.positions)
            np.testing.assert_array_equal(origin, [0, 0, 0])
            return np.array([True, False])

    accepted = _source_consistent_descriptors(
        table, table.positions, view, 1, config, windows=Windows()
    )
    np.testing.assert_array_equal(accepted.positions, table.positions[1:])


@pytest.mark.parametrize("camera_names", [("a",), ("a", "b"), ("a", "b", "c", "d")])
@pytest.mark.parametrize("window_blocks_actor", [False, True])
@pytest.mark.parametrize("invalid_actor", [False, True])
def test_complete_staged_pipeline_scales_with_configured_views(
    tmp_path, monkeypatch, camera_names: tuple[str, ...], window_blocks_actor: bool, invalid_actor: bool
) -> None:
    scene = tmp_path / "scene.blend"
    scene.write_bytes(b"blend")
    actor_recipe = tmp_path / "actor_recipe.json"
    actor_recipe.write_text("{}", encoding="utf-8")
    render_root = tmp_path / "renders"
    for name in camera_names:
        _render_view(render_root, name)

    layout_path = None
    if window_blocks_actor:
        from perpetua.pipelines.shared.tracking import windows

        class ActorBlockingWindow:
            def __init__(self, _path):
                pass

            def blocked(self, points, origin):
                np.testing.assert_array_equal(origin, [0, 0, 0])
                return np.all(np.isclose(points, [-1.25, -1.25, 5.0]), axis=-1)

        monkeypatch.setattr(windows, "WindowOcclusion", ActorBlockingWindow)
        layout_path = tmp_path / "scene_layout.json"
        layout_path.touch()

    from perpetua.pipelines.shared.tracking import (
        scene as scene_backend,
    )

    monkeypatch.setattr(scene_backend, "open_scene", lambda _path: None)
    monkeypatch.setattr(scene_backend, "assert_open_scene", lambda _path: None)
    monkeypatch.setattr(
        scene_backend, "load_actor_mesh_names", lambda _path: ("actor",)
    )
    monkeypatch.setattr(
        scene_backend,
        "load_actor_render_only_object_names",
        lambda _path: (),
    )

    def attach(
        points, names, source_view, source_frame, pixels, _actors, *, reference_frame
    ):
        assert reference_frame == 1
        return _world_table(
            points,
            names,
            np.full(len(points), source_view),
            np.full(len(points), source_frame),
            pixels,
            np.full(len(points), PointCategory.SCENE),
        )

    def sample_actor(_names, frame, count, _seed):
        return _world_table(
            np.repeat([[-1.25, -1.25, 5.0]], count, axis=0),
            ["actor"] * count,
            np.full(count, -1),
            np.full(count, frame),
            np.full((count, 2), -1),
            np.full(count, PointCategory.ACTOR),
        )

    monkeypatch.setattr(scene_backend, "attach_rendered_points", attach)
    monkeypatch.setattr(scene_backend, "sample_actor_descriptors", sample_actor)
    def evaluate(table, frame):
        world = table.positions.copy()
        if invalid_actor and frame == 2:
            world[table.categories == PointCategory.ACTOR] = np.nan
        return world, table.object_names.copy()

    monkeypatch.setattr(scene_backend, "evaluate_descriptors", evaluate)


    work_root = tmp_path / "work"
    output_root = tmp_path / "raw" / "tracking-package"
    progress: list[dict[str, object]] = []
    result = run_tracking_pipeline(
        TrackingPipelinePaths(
            scene,
            actor_recipe,
            render_root,
            work_root,
            output_root,
            scene_layout_path=layout_path,
        ),
        TrackingConfig(
            1,
            2,
            30,
            camera_names,
            points_per_view=4,
            actor_fraction=0.25,
            actor_oversample_factor=2,
            deduplication_radius_m=1e-8,
        ),
        shard_count=2,
        progress_callback=lambda event: progress.append(dict(event)),
    )

    assert result == output_root
    sequence_root = output_root / "annotations"
    tracks = np.load(sequence_root / "tracks_xyz.npy")
    tracking_manifest = json.loads(
        (output_root / "tracking_manifest.json").read_text()
    )
    assert tracking_manifest["status"] == "complete"
    assert tracking_manifest["annotations"] == "annotations"
    assert tracking_manifest["format"] == "perpetua-tracking-annotations-v1"
    assert "sequence" not in tracking_manifest
    _candidates, metadata = DescriptorTable.load(work_root / "candidates.npz")
    assert tracks.dtype == np.float32
    assert tracks.shape[0] == 2
    assert metadata["environment_raw_counts_per_view"] == [3] * len(camera_names)
    assert metadata["config"]["camera_names"] == list(camera_names)
    assert tracks.shape[1] == (
        metadata["environment_deduplicated_count"]
        + (0 if window_blocks_actor or invalid_actor else metadata["actor_target_count"])
    )
    audit = json.loads((work_root / "audit/final_export.json").read_text())
    assert audit["invalid_tracks"] == (metadata["actor_oversampled_count"] if invalid_actor else 0)
    queries = np.load(sequence_root / "queries_xytv.npy")
    assert len(queries) == tracks.shape[1]
    assert np.isfinite(tracks).all()
    assert metadata["actor_target_count"] > 0
    assert not (work_root / "shards").exists()
    assert not (work_root / "merged").exists()
    for view_index in range(len(camera_names)):
        visibility = np.load(sequence_root / str(view_index) / "visibility.npy")
        assert visibility.shape == tracks.shape[:2]
        for name in ("images_jpeg_bytes.npy", "depth.npy", "foreground_mask.npy"):
            assert not (sequence_root / str(view_index) / name).exists()
    assert not list(render_root.rglob("*.jpg"))
    selected, descriptor_metadata = DescriptorTable.load(output_root / "descriptors.npz")
    assert len(selected) == tracks.shape[1]
    assert descriptor_metadata["candidate_id"] == metadata["candidate_id"]
    assert not any("sha256" in key or "fingerprint" in key for key in metadata)
    np.testing.assert_array_equal(tracks[0], tracks[1])
    np.testing.assert_allclose(queries[:, :2], tracks[0, :, :2] * 2 + 3.5)
    actor_points = selected.categories == PointCategory.ACTOR
    if actor_points.any():
        np.testing.assert_array_equal(tracks[0, actor_points], np.broadcast_to([-1.25, -1.25, 5.0], (actor_points.sum(), 3)))
        np.testing.assert_array_equal(queries[actor_points, :2], np.ones((actor_points.sum(), 2)))
    for point, (_, _, frame, camera) in enumerate(queries):
        assert np.load(sequence_root / str(int(camera)) / "visibility.npy")[int(frame), point]
    shard_progress = [
        (int(event["completed"]), int(event["total"]))
        for event in progress
        if event.get("phase") == "evaluating tracking frames"
    ]
    assert shard_progress == [(1, 2), (2, 2)]
    assert any(event.get("phase") == "merging annotations" for event in progress)
    assert any(event.get("phase") == "selecting queries" for event in progress)
