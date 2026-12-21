import networkx as nx
import numpy as np
import pytest
from scipy.spatial import cKDTree

from perpetua.pipelines.indoor.actor import ergodic_exploration
from perpetua.pipelines.indoor.actor.ergodic_exploration import (
    explore_ergodic_route,
    plan_ergodic_route,
)
from perpetua.pipelines.indoor.actor.navigation_geometry import validate_world_path
from perpetua.pipelines.indoor.actor.navigation_grid import (
    NavigationConfig,
    NavigationGrid,
    build_navigation_graph,
)


def _flat_grid(
    rows: int,
    cols: int,
    *,
    blocked: np.ndarray | None = None,
) -> NavigationGrid:
    heights = np.zeros((rows, cols), dtype=float)
    normals = np.zeros((rows, cols, 3), dtype=float)
    normals[..., 2] = 1.0
    return NavigationGrid.from_samples(
        heights,
        normals,
        blocked=blocked,
        config=NavigationConfig(cell_size=1.0),
    )


def _assert_graph_route(grid: NavigationGrid, route_nodes: tuple[object, ...]) -> None:
    graph = build_navigation_graph(grid)
    assert all(node in graph for node in route_nodes)
    assert all(
        graph.has_edge(first, second)
        for first, second in zip(route_nodes, route_nodes[1:])
    )


def test_grid_exploration_is_deterministic_walkable_and_near_exact() -> None:
    blocked = np.zeros((12, 12), dtype=bool)
    blocked[2:10, 6] = True
    blocked[6, 6] = False
    grid = _flat_grid(12, 12, blocked=blocked)

    first = explore_ergodic_route(
        grid,
        (0, 5, 3),
        60.0,
        seed=19,
    )
    second = explore_ergodic_route(
        grid,
        (0, 5, 3),
        60.0,
        seed=19,
    )

    assert first.nodes == second.nodes
    np.testing.assert_array_equal(first.points, second.points)
    assert first.horizontal_distance == second.horizontal_distance
    assert 60.0 <= first.horizontal_distance < 60.0 + np.sqrt(2.0)
    assert first.coverage_fraction > 0.35
    _assert_graph_route(grid, first.nodes)


def test_long_route_revisits_cells_and_covers_reachable_domain() -> None:
    grid = _flat_grid(8, 8)
    route = explore_ergodic_route(
        grid,
        (0, 4, 4),
        180.0,
        seed=7,
    )

    assert len(set(route.nodes)) < len(route.nodes)
    # These fixtures use one-metre cells, so measuring clearance to the obstacle face
    # rather than the blocked sample centre drops the outer ring to 0.5 m — under the
    # 0.70 m band — and the route rightly concentrates on the 6x6 interior (0.5625).
    assert route.coverage_fraction > 0.60
    _assert_graph_route(grid, route.nodes)


def test_clearance_preference_keeps_more_route_steps_in_open_space() -> None:
    grid = _flat_grid(15, 15)
    route = explore_ergodic_route(
        grid,
        (0, 7, 7),
        120.0,
        seed=31,
        clearance_bands=(2.0, 4.0, 6.0),
    )
    route_clearance = np.asarray([grid.clearance[node] for node in route.nodes])

    assert np.count_nonzero(route_clearance > 4.0) > np.count_nonzero(
        route_clearance <= 2.0
    )
    assert route.coverage_fraction > 0.35


def test_visit_heatmap_spreads_gaussian_weight_within_radius() -> None:
    positions = np.asarray(
        [
            (0.0, 0.0),
            (0.0, 0.5),
            (0.0, 1.5),
        ]
    )
    heat = np.zeros(3)

    ergodic_exploration._add_spatial_visit(
        heat,
        0,
        positions,
        cKDTree(positions),
        radius=1.25,
        sigma=0.5,
    )

    np.testing.assert_allclose(heat, (1.0, np.exp(-0.5), 0.0))


@pytest.mark.parametrize(
    ("clearance", "expected_multiplier"),
    [
        (1.5, 1.0),
        (1.0, 1.5),
        (0.5, 5.0),
    ],
)
def test_clearance_edge_cost_uses_explicit_traversal_multipliers(
    clearance: float,
    expected_multiplier: float,
) -> None:
    cost = ergodic_exploration._coverage_edge_cost(
        {"horizontal_distance": 2.0},
        clearance,
        clearance,
        np.asarray((0.35, 0.70, 1.25)),
        (1.0, 1.5, 5.0),
        {"start": np.zeros(3), "end": np.asarray((2.0, 0.0, 0.0))},
        "start",
        "end",
        first_visit_heat=0.0,
        second_visit_heat=0.0,
        maximum_revisit_edge_multiplier=2.0,
    )

    assert cost == pytest.approx(2.0 * expected_multiplier)


def test_revisit_heat_caps_edge_cost_at_configured_multiplier() -> None:
    cost = ergodic_exploration._coverage_edge_cost(
        {"horizontal_distance": 2.0},
        1.5,
        1.5,
        np.asarray((0.35, 0.70, 1.25)),
        (1.0, 1.5, 5.0),
        {"start": np.zeros(3), "end": np.asarray((2.0, 0.0, 0.0))},
        "start",
        "end",
        first_visit_heat=10.0,
        second_visit_heat=10.0,
        maximum_revisit_edge_multiplier=2.0,
    )

    assert cost == pytest.approx(4.0)


def test_planned_route_exposes_reusable_gaussian_visit_state() -> None:
    grid = _flat_grid(8, 8)

    first, curve = ergodic_exploration.plan_ergodic_route_with_state(
        grid,
        (0, 4, 4),
        24.0,
        seed=13,
    )
    second, _ = ergodic_exploration.plan_ergodic_route_with_state(
        grid,
        first.nodes[-1],
        12.0,
        seed=14,
        initial_visits=first.visit_weights,
        visit_decay=0.5,
    )

    assert len(curve) > 1
    assert any(not weight.is_integer() for weight in first.visit_weights.values())
    assert all(
        second.visit_weights[node] >= 0.5 * weight
        for node, weight in first.visit_weights.items()
    )


def test_allowed_nodes_restrict_a_navigation_grid_component() -> None:
    grid = _flat_grid(10, 10)
    allowed = {
        (0, row, col)
        for row in range(2, 8)
        for col in range(2, 8)
    }
    route = explore_ergodic_route(
        grid,
        (0, 4, 4),
        45.0,
        seed=5,
        allowed_nodes=allowed,
    )

    assert set(route.nodes) <= allowed
    _assert_graph_route(grid, route.nodes)


def test_allowed_nodes_also_constrain_curve_smoothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = _flat_grid(10, 10)
    allowed = {
        (0, row, col)
        for row in range(2, 8)
        for col in range(2, 8)
    }
    original = ergodic_exploration.smooth_path
    captured: dict[str, set[object]] = {}

    def inspect_graph(*args: object, **kwargs: object) -> np.ndarray:
        captured["nodes"] = set(kwargs["graph"].nodes)
        return original(*args, **kwargs)

    monkeypatch.setattr(ergodic_exploration, "smooth_path", inspect_graph)

    plan_ergodic_route(
        grid,
        (0, 4, 4),
        30.0,
        seed=5,
        allowed_nodes=allowed,
    )

    assert captured["nodes"] == allowed


def test_optional_end_node_reserves_a_safe_doorway_finish() -> None:
    grid = _flat_grid(10, 12)
    end_node = (0, 5, 11)
    route = explore_ergodic_route(
        grid,
        (0, 5, 2),
        65.0,
        seed=17,
        end_node=end_node,
    )
    route_nodes, route_world = plan_ergodic_route(
        grid,
        (0, 5, 2),
        65.0,
        seed=17,
        end_node=end_node,
    )

    assert route.nodes[-1] == end_node
    assert route_nodes[-1] == end_node
    _assert_graph_route(grid, route_nodes)
    np.testing.assert_array_equal(route_world[0], route.points[0])
    np.testing.assert_array_equal(route_world[-1], route.points[-1])
    assert len(route_world) > len(route.points)
    assert validate_world_path(grid, route_world)
    assert np.linalg.norm(np.diff(route_world[:, :2], axis=0), axis=1).sum() >= 65.0
    assert 65.0 <= route.horizontal_distance < 65.0 + 2.0 * np.sqrt(2.0)
    assert len(set(route.nodes)) < len(route.nodes)
    _assert_graph_route(grid, route.nodes)


def test_end_node_route_may_exceed_preferred_distance() -> None:
    graph = nx.path_graph(6)
    for node in graph:
        graph.nodes[node]["position"] = (float(node), 0.0, 0.0)
        graph.nodes[node]["clearance"] = 2.0
    for first, second in graph.edges:
        graph.edges[first, second]["horizontal_distance"] = 1.0

    route = explore_ergodic_route(
        graph,
        0,
        2.0,
        seed=11,
        end_node=5,
    )

    assert route.nodes[-1] == 5
    assert route.horizontal_distance == pytest.approx(5.0)


def test_planned_route_curves_grid_corners_without_leaving_walkable_space() -> None:
    blocked = np.zeros((12, 12), dtype=bool)
    blocked[3:10, 6] = True
    grid = _flat_grid(12, 12, blocked=blocked)

    route_nodes, curved = plan_ergodic_route(
        grid,
        (0, 2, 2),
        50.0,
        seed=23,
    )
    skeleton = np.stack(
        [
            np.array([node[2], node[1], grid.heights[node]], dtype=float)
            for node in route_nodes
        ]
    )

    np.testing.assert_array_equal(curved[0], skeleton[0])
    np.testing.assert_array_equal(curved[-1], skeleton[-1])
    assert len(curved) > len(skeleton)
    assert validate_world_path(grid, curved)
    assert np.any(
        np.logical_and(
            ~np.isclose(curved[:, 0], np.round(curved[:, 0])),
            ~np.isclose(curved[:, 1], np.round(curved[:, 1])),
        )
    )


def test_continuous_exploration_is_curved_and_clearance_safe() -> None:
    grid = _flat_grid(18, 18)

    _route_nodes, curved = plan_ergodic_route(
        grid,
        (0, 9, 9),
        80.0,
        seed=23,
    )

    assert validate_world_path(grid, curved)
    steps = np.diff(curved[:, :2], axis=0)
    headings = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    turns = np.abs(np.diff(headings))
    distance_from_grid_heading = np.abs(
        np.angle(np.exp(1j * (headings[:, None] - np.arange(8) * np.pi / 4.0)))
    ).min(axis=1)

    assert turns.sum() > 2.0 * np.pi
    assert np.count_nonzero(distance_from_grid_heading > np.deg2rad(2.0)) / len(
        headings
    ) > 0.20


def test_exploration_prefers_controlled_detour_over_compact_neck() -> None:
    graph = nx.Graph()
    positions = {
        "start": (0.0, 0.0, 0.0),
        "compact": (1.0, 0.0, 0.0),
        "goal": (2.0, 0.0, 0.0),
        "safe_a": (0.0, 1.0, 0.0),
        "safe_b": (1.0, 1.0, 0.0),
        "safe_c": (2.0, 1.0, 0.0),
    }
    clearances = {
        "start": 1.5,
        "compact": 0.5,
        "goal": 1.5,
        "safe_a": 1.0,
        "safe_b": 1.0,
        "safe_c": 1.0,
    }
    for node, position in positions.items():
        graph.add_node(node, position=position, clearance=clearances[node])
    graph.add_edges_from(
        [
            ("start", "compact"),
            ("compact", "goal"),
            ("start", "safe_a"),
            ("safe_a", "safe_b"),
            ("safe_b", "safe_c"),
            ("safe_c", "goal"),
        ]
    )
    for first, second in graph.edges:
        graph.edges[first, second]["horizontal_distance"] = float(
            np.linalg.norm(
                np.subtract(positions[first][:2], positions[second][:2])
            )
        )

    route = explore_ergodic_route(
        graph,
        "start",
        3.0,
        seed=4,
    )

    assert "compact" not in route.nodes
    assert {"safe_a", "safe_b"} <= set(route.nodes)

    necessary_route = explore_ergodic_route(
        graph.subgraph({"start", "compact", "goal"}).copy(),
        "start",
        2.0,
        seed=4,
    )
    assert "compact" in necessary_route.nodes


def test_planned_route_does_not_fall_back_when_smoothing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = _flat_grid(8, 8)

    def fail_smoothing(*args: object, **kwargs: object) -> np.ndarray:
        raise ValueError("invalid curve")

    monkeypatch.setattr(
        "perpetua.pipelines.indoor.actor.ergodic_exploration.smooth_path",
        fail_smoothing,
    )

    with pytest.raises(RuntimeError, match="continuous exploration left"):
        plan_ergodic_route(
            grid,
            (0, 4, 4),
            30.0,
            seed=5,
        )


def test_graph_and_bare_node_domains_are_supported() -> None:
    graph = nx.grid_2d_graph(7, 7)
    for node in graph:
        graph.nodes[node]["position"] = (node[1], node[0], 0.0)
        graph.nodes[node]["clearance"] = 1.0 + min(
            node[0], node[1], 6 - node[0], 6 - node[1]
        )
    for first, second in graph.edges:
        graph.edges[first, second]["horizontal_distance"] = 1.0
        graph.edges[first, second]["clearance"] = min(
            graph.nodes[first]["clearance"],
            graph.nodes[second]["clearance"],
        )

    graph_route = explore_ergodic_route(graph, (3, 3), 35.0, seed=11)
    bare_route = explore_ergodic_route(set(graph.nodes), (3, 3), 35.0, seed=11)

    assert graph_route.points.shape[1] == 3
    assert bare_route.points.shape[1] == 3
    assert all(
        graph.has_edge(first, second)
        for first, second in zip(graph_route.nodes, graph_route.nodes[1:])
    )
    assert set(bare_route.nodes) <= set(graph.nodes)


@pytest.mark.parametrize(
    ("target_distance", "bands", "message"),
    [
        (0.0, (0.35, 0.7, 1.25), "target_distance"),
        (10.0, (0.7, 0.35), "clearance_bands"),
    ],
)
def test_invalid_inputs_fail_directly(
    target_distance: float,
    bands: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        explore_ergodic_route(
            {(0, row, col) for row in range(3) for col in range(3)},
            (0, 1, 1),
            target_distance,
            seed=1,
            clearance_bands=bands,
        )
