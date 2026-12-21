from __future__ import annotations

import numpy as np

from perpetua.pipelines.indoor.camera.config import (
    CameraPlannerConfig,
)
from perpetua.pipelines.indoor.camera.types import CameraPathBatch
from perpetua.pipelines.indoor.camera.warp_geometry import (
    WarpGeometryBackend,
)


def _paths() -> CameraPathBatch:
    return CameraPathBatch(
        frames=np.array((11, 21, 31)),
        positions=np.zeros((1, 4, 3, 3), dtype=np.float64),
    )


def _clear_geometry(paths: CameraPathBatch) -> dict[str, np.ndarray]:
    shape = paths.positions.shape[:-1]
    edge_shape = *shape[:2], shape[2] - 1
    return {
        "clearance": np.full(shape, 10.0),
        "inside": np.zeros(shape, dtype=bool),
        "edge_clearance": np.full(edge_shape, 10.0),
        "intersects": np.zeros(edge_shape, dtype=bool),
    }


def _backend(
    config: CameraPlannerConfig,
    geometry: dict[str, np.ndarray],
) -> WarpGeometryBackend:
    backend = object.__new__(WarpGeometryBackend)
    backend.config = config
    backend._geometry = lambda _paths: geometry
    return backend


def test_geometry_audit_accepts_a_clear_path() -> None:
    config = CameraPlannerConfig(end_frame=31)
    paths = _paths()

    audit = _backend(config, _clear_geometry(paths)).audit_paths(paths)

    assert audit["valid"]
    assert audit["candidate_valid"] == [True]
    assert audit["candidate_collision_count"] == [0]
    assert audit["candidate_violating_samples"] == [0]
    assert audit["candidate_minimum_clearance_metres"] == [10.0]
    assert audit["collision_count"] == 0
    assert audit["violating_samples"] == 0
    assert audit["violations"] == []


def test_geometry_audit_reports_each_violation_at_its_frame() -> None:
    config = CameraPlannerConfig(end_frame=31)
    paths = _paths()
    geometry = _clear_geometry(paths)
    geometry["inside"][0, 0, 0] = True
    geometry["intersects"][0, 1, 1] = True
    geometry["clearance"][0, 2, 1] = config.min_clearance * 0.5
    geometry["edge_clearance"][0, 3, 0] = config.min_clearance * 0.25

    audit = _backend(config, geometry).audit_paths(paths)

    assert audit["violation_counts"] == {
        "inside_position": 1,
        "swept_edge_intersection": 1,
        "endpoint_low_clearance": 1,
        "edge_low_clearance": 1,
        "non_finite_trajectory": 0,
    }
    assert audit["candidate_valid"] == [False]
    assert audit["candidate_collision_count"] == [2]
    assert audit["candidate_violating_samples"] == [4]
    assert audit["candidate_minimum_clearance_metres"] == [
        config.min_clearance * 0.25
    ]
    assert audit["violations"] == [
        {
            "kind": "inside_position",
            "candidate_index": 0,
            "view_index": 0,
            "frame_index": 0,
            "frame": 11,
        },
        {
            "kind": "swept_edge_intersection",
            "candidate_index": 0,
            "view_index": 1,
            "start_frame_index": 1,
            "end_frame_index": 2,
            "start_frame": 21,
            "end_frame": 31,
        },
        {
            "kind": "endpoint_low_clearance",
            "candidate_index": 0,
            "view_index": 2,
            "frame_index": 1,
            "frame": 21,
            "clearance_metres": config.min_clearance * 0.5,
        },
        {
            "kind": "edge_low_clearance",
            "candidate_index": 0,
            "view_index": 3,
            "start_frame_index": 0,
            "end_frame_index": 1,
            "start_frame": 11,
            "end_frame": 21,
            "clearance_metres": config.min_clearance * 0.25,
        },
    ]
