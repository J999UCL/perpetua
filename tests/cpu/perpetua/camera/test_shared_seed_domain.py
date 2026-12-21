from __future__ import annotations

import numpy as np

from perpetua.pipelines.indoor.camera.seed_selection import (
    build_sparse_reachability,
)


def test_sparse_reachability_builds_each_geometric_edge_once() -> None:
    candidates = np.array(
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (2.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    eligible = np.ones((3, 3), dtype=bool)
    calls: list[tuple[tuple[float, ...], tuple[float, ...]]] = []

    def transition_is_free(start: np.ndarray, end: np.ndarray) -> bool:
        calls.append((tuple(start), tuple(end)))
        return not np.allclose(np.sort((start[0], end[0])), (1.0, 2.0))

    graphs, visibility_check_count = build_sparse_reachability(
        candidates,
        eligible,
        np.array(((0.9, 1.1), (0.9, 1.1)), dtype=np.float64),
        transition_is_free=transition_is_free,
    )

    assert visibility_check_count == 2
    assert len(calls) == 2
    assert len(graphs) == 2
    for graph in graphs:
        np.testing.assert_array_equal(graph.neighbours(0), (1,))
        np.testing.assert_array_equal(graph.neighbours(1), (0,))
        assert graph.neighbours(2).size == 0
        assert graph.edge_count == 2


def test_sparse_reachability_respects_interval_eligibility() -> None:
    candidates = np.array(
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (2.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    eligible = np.array(
        (
            (True, False, False),
            (False, True, False),
            (False, False, True),
        )
    )

    graphs, visibility_check_count = build_sparse_reachability(
        candidates,
        eligible,
        np.array(((0.9, 1.1), (0.9, 1.1)), dtype=np.float64),
        transition_is_free=lambda _start, _end: True,
    )

    assert visibility_check_count == 2
    np.testing.assert_array_equal(graphs[0].neighbours(0), (1,))
    assert graphs[0].neighbours(1).size == 0
    np.testing.assert_array_equal(graphs[1].neighbours(1), (2,))
    assert graphs[1].neighbours(0).size == 0
