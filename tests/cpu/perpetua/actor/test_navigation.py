from dataclasses import FrozenInstanceError, replace

import networkx as nx
import numpy as np
import pytest

from perpetua.pipelines.indoor.actor import (
    navigation,
    navigation_grid,
    navigation_reservation,
)
from perpetua.pipelines.indoor.actor.navigation import (
    NavigationConfig,
    NavigationGrid,
    NavigationReservation,
    NavigationSamples,
    astar_path,
    build_navigation_grid,
    edge_traversal_cost,
    euclidean_clearance,
    generate_route_for_distance,
    inflate_obstacles,
    path_length,
    reserve_multiturn_route_for_distance,
    reserve_route_for_distance,
    segment_is_walkable,
    simplify_path,
    smooth_path,
    turn_angle,
    validate_world_path,
)


def _flat_samples(
    shape: tuple[int, ...],
    *,
    height: float = 0.0,
    blocked: np.ndarray | None = None,
) -> NavigationSamples:
    heights = np.full(shape, height, dtype=float)
    normals = np.zeros(shape + (3,), dtype=float)
    normals[..., 2] = 1.0
    return NavigationSamples(heights, normals, blocked=blocked)


def _flat_grid(
    rows: int,
    cols: int,
    *,
    blocked: np.ndarray | None = None,
    config: NavigationConfig | None = None,
) -> NavigationGrid:
    return build_navigation_grid(
        _flat_samples((rows, cols), blocked=blocked),
        config=config or NavigationConfig(cell_size=1.0),
    )


def test_config_and_sample_shapes_are_validated() -> None:
    with pytest.raises(ValueError, match="cell_size"):
        NavigationConfig(cell_size=0)
    with pytest.raises(ValueError, match="normals"):
        NavigationSamples(np.zeros((2, 2)), np.zeros((2, 2, 2)))

    samples = _flat_samples((2, 3, 4))
    assert samples.heights.shape == (2, 3, 4)
    assert samples.normals.shape == (2, 3, 4, 3)
    assert np.all(np.isinf(samples.headroom))


def test_grid_builds_one_graph_and_reuses_it_across_navigation_operations(
    monkeypatch,
) -> None:
    original = navigation_grid._build_navigation_graph_uncached
    calls = 0

    def counted_build(grid):
        nonlocal calls
        calls += 1
        return original(grid)

    monkeypatch.setattr(
        navigation_grid, "_build_navigation_graph_uncached", counted_build
    )
    grid = _flat_grid(8, 8)
    path = astar_path(grid, (0, 0, 0), (0, 7, 7))
    reservation = reserve_route_for_distance(grid, 5.0, seed=7)
    smoothed = smooth_path(grid, path)

    assert calls == 1
    assert reservation.usable_distance >= 5.0
    assert validate_world_path(grid, smoothed)


def test_public_graph_results_are_independent_copies_with_exact_parity() -> None:
    grid = _flat_grid(5, 5)
    first = navigation.build_navigation_graph(grid)
    second = navigation.build_navigation_graph(grid)

    assert first is not second
    assert set(first.nodes) == set(second.nodes)
    assert {
        (min(start, end), max(start, end), tuple(sorted(attributes.items())))
        for start, end, attributes in first.edges(data=True)
    } == {
        (min(start, end), max(start, end), tuple(sorted(attributes.items())))
        for start, end, attributes in second.edges(data=True)
    }

    removed = next(iter(first.nodes))
    first.remove_node(removed)
    assert removed in second
    assert removed in navigation.build_navigation_graph(grid)


def test_explicit_graph_cache_invalidation_rebuilds_component_labels() -> None:
    grid = _flat_grid(3, 3)
    assert np.unique(grid.components[grid.walkable]).tolist() == [0]

    grid.walkable[:, :, 1] = False
    grid.clear_graph_cache()

    assert np.unique(grid.components[grid.walkable]).tolist() == [0, 1]
    assert grid.components[0, 1, 1] == -1


def test_graph_cache_detects_grid_mutation_automatically() -> None:
    grid = _flat_grid(3, 3)
    assert np.unique(grid.components[grid.walkable]).tolist() == [0]

    grid.walkable[:, :, 1] = False
    graph = navigation.build_navigation_graph(grid)

    assert (0, 1, 1) not in graph
    assert np.unique(grid.components[grid.walkable]).tolist() == [0, 1]
    assert grid.components[0, 1, 1] == -1


def test_route_reservation_enumerates_connected_components_once(monkeypatch) -> None:
    blocked = np.zeros((5, 13), dtype=bool)
    blocked[:, 6] = True
    grid = _flat_grid(5, 13, blocked=blocked)
    original = navigation_reservation._connected_components
    calls = 0

    def counted_components(graph):
        nonlocal calls
        calls += 1
        return original(graph)

    monkeypatch.setattr(
        navigation_reservation, "_connected_components", counted_components
    )
    reservation = reserve_route_for_distance(grid, 4.0, seed=11)

    assert calls == 1
    assert reservation.component_id in {0, 1}


def test_walkability_combines_all_sampled_constraints_per_layer() -> None:
    heights = np.zeros((2, 3, 3), dtype=float)
    normals = np.zeros(heights.shape + (3,), dtype=float)
    normals[..., 2] = 1.0
    semantics = np.full(heights.shape, "floor", dtype=object)
    headroom = np.full(heights.shape, 2.5)
    blocked = np.zeros(heights.shape, dtype=bool)

    heights[0, 0, 0] = np.nan
    normals[0, 0, 1] = (1.0, 0.0, 0.0)
    semantics[0, 0, 2] = "lava"
    headroom[0, 1, 0] = 1.0
    blocked[0, 1, 1] = True

    config = NavigationConfig(
        cell_size=1.0,
        max_slope_degrees=30,
        minimum_headroom=2.0,
        allowed_semantics=("floor", "lava"),
        blocked_semantics=("lava",),
    )
    grid = build_navigation_grid(
        heights,
        normals,
        semantics=semantics,
        headroom=headroom,
        blocked=blocked,
        config=config,
    )

    assert not grid.base_walkable[0, 0, 0]
    assert not grid.base_walkable[0, 0, 1]
    assert not grid.base_walkable[0, 0, 2]
    assert not grid.base_walkable[0, 1, 0]
    assert not grid.base_walkable[0, 1, 1]
    assert np.all(grid.walkable[1])


def test_euclidean_obstacle_inflation_uses_physical_sampling() -> None:
    walkable = np.ones((7, 7), dtype=bool)
    walkable[3, 3] = False

    clearance = euclidean_clearance(walkable, cell_size=0.5)
    inflated = inflate_obstacles(walkable, radius=0.30, cell_size=0.5)

    assert clearance[3, 4] == pytest.approx(0.5 - 0.25)
    assert clearance[4, 4] == pytest.approx(np.sqrt(0.5) - 0.25)
    assert not inflated[3, 4]
    assert inflated[4, 4]
    assert np.allclose(
        euclidean_clearance(np.ones((2, 2), dtype=bool)),
        0.5,
    )


def test_clearance_measures_to_obstacle_face_not_sample_centre() -> None:
    """A blocked sample only proves the obstacle covers that centre, not that its
    face sits there, so clearance must discount half a cell."""

    walkable = np.ones((9, 6), dtype=bool)
    walkable[:, 5] = False

    clearance = euclidean_clearance(walkable, cell_size=0.1)

    # The cell touching the obstacle keeps half a cell, not a whole one.
    assert clearance[4, 4] == pytest.approx(0.05)
    assert clearance[4, 3] == pytest.approx(0.15)
    # Blocked cells stay at zero rather than going negative.
    assert clearance[4, 5] == pytest.approx(0.0)


def test_components_respect_blocked_walls_and_corner_cutting() -> None:
    wall = np.zeros((5, 5), dtype=bool)
    wall[:, 2] = True
    wall_grid = _flat_grid(5, 5, blocked=wall)
    labels = np.unique(wall_grid.components[wall_grid.walkable])
    assert labels.tolist() == [0, 1]

    corners = np.array([[False, True], [True, False]])
    safe_grid = _flat_grid(2, 2, blocked=corners)
    cutting_grid = _flat_grid(
        2,
        2,
        blocked=corners,
        config=NavigationConfig(cell_size=1.0, allow_corner_cutting=True),
    )
    assert len(np.unique(safe_grid.components[safe_grid.walkable])) == 2
    assert len(np.unique(cutting_grid.components[cutting_grid.walkable])) == 1


def test_astar_routes_on_the_requested_multilayer_surface() -> None:
    heights = np.stack((np.zeros((3, 5)), np.full((3, 5), 3.0)))
    normals = np.zeros(heights.shape + (3,))
    normals[..., 2] = 1.0
    blocked = np.zeros(heights.shape, dtype=bool)
    blocked[1, 1, 2] = True
    grid = build_navigation_grid(
        heights,
        normals,
        blocked=blocked,
        config=NavigationConfig(cell_size=1.0, max_step_height=0.4),
    )

    path = astar_path(grid, (1, 1, 0), (1, 1, 4))

    assert path[0] == (1, 1, 0)
    assert path[-1] == (1, 1, 4)
    assert all(node[0] == 1 for node in path)
    assert (1, 1, 2) not in path


def test_slope_clearance_and_turn_costs_are_effective() -> None:
    heights = np.array([[0.0, 0.2, 0.0], [0.0, 0.0, 0.0]])
    normals = np.zeros(heights.shape + (3,))
    normals[..., 2] = 1.0
    base_config = NavigationConfig(
        cell_size=1.0,
        max_slope_degrees=45,
        max_step_height=0.3,
    )
    unweighted = build_navigation_grid(heights, normals, config=base_config)
    slope_weighted = build_navigation_grid(
        heights,
        normals,
        config=replace(base_config, slope_weight=20.0),
    )

    assert (0, 0, 1) in astar_path(unweighted, (0, 0, 0), (0, 0, 2))
    assert (0, 0, 1) not in astar_path(slope_weighted, (0, 0, 0), (0, 0, 2))

    obstacle = np.zeros((7, 7), dtype=bool)
    obstacle[3, 3] = True
    clearance_grid = _flat_grid(
        7,
        7,
        blocked=obstacle,
        config=NavigationConfig(cell_size=1.0, clearance_weight=3.0),
    )
    near_cost = edge_traversal_cost(clearance_grid, (0, 2, 2), (0, 2, 3))
    far_cost = edge_traversal_cost(clearance_grid, (0, 1, 1), (0, 1, 2))
    assert near_cost > far_cost
    assert turn_angle(clearance_grid, (0, 0, 0), (0, 0, 1), (0, 1, 1)) == pytest.approx(
        np.pi / 2
    )


def test_clearance_weighted_astar_stays_farther_from_an_obstacle() -> None:
    blocked = np.zeros((11, 11), dtype=bool)
    blocked[5, 5] = True
    unweighted = _flat_grid(11, 11, blocked=blocked)
    weighted = _flat_grid(
        11,
        11,
        blocked=blocked,
        config=NavigationConfig(cell_size=1.0, clearance_weight=1.0),
    )

    near = astar_path(unweighted, (0, 5, 0), (0, 5, 10))
    clear = astar_path(weighted, (0, 5, 0), (0, 5, 10))

    assert np.mean([weighted.clearance[node] for node in clear]) > np.mean(
        [unweighted.clearance[node] for node in near]
    )


def test_multiturn_route_is_seeded_nonrepeating_and_uses_clear_anchors(
    monkeypatch,
) -> None:
    grid = _flat_grid(
        20,
        20,
        config=NavigationConfig(cell_size=0.25, clearance_weight=1.0),
    )
    recorded_legs = []
    original = navigation_reservation._smooth_clearance_preserving_leg

    def record_leg(grid, leg, *, graph):
        smoothed = original(grid, leg, graph=graph)
        recorded_legs.append((tuple(leg), smoothed))
        return smoothed

    monkeypatch.setattr(
        navigation_reservation, "_smooth_clearance_preserving_leg", record_leg
    )
    first = reserve_multiturn_route_for_distance(grid, 2.2, seed=42)
    first_legs = tuple(recorded_legs)
    recorded_legs.clear()
    repeated = reserve_multiturn_route_for_distance(grid, 2.2, seed=42)

    component = tuple(sorted(node for node in navigation.iter_walkable_nodes(grid)))
    ranked = sorted(component, key=lambda node: (-float(grid.clearance[node]), node))
    high_clearance = set(ranked[: (len(ranked) + 1) // 2])
    anchors = (first_legs[0][0][0], *(leg[0][-1] for leg in first_legs))
    assert first == repeated
    assert tuple(leg[0] for leg in first_legs) == tuple(leg[0] for leg in recorded_legs)
    assert set(anchors) <= high_clearance
    assert first.usable_distance >= 2.2
    assert len(first.route_nodes) == len(set(first.route_nodes))
    assert (
        sum(navigation._horizontal_polyline_length(leg[1]) for leg in first_legs[:2])
        < 2.2
    )
    for previous, current, following in zip(anchors, anchors[1:], anchors[2:]):
        angle = turn_angle(grid, previous, current, following)
        assert np.deg2rad(30.0) < angle < np.deg2rad(150.0)


def test_multiturn_leg_smoothing_preserves_discrete_clearance(monkeypatch) -> None:
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[8:12, 8:12] = True
    grid = _flat_grid(
        20,
        20,
        blocked=blocked,
        config=NavigationConfig(cell_size=0.25, clearance_weight=1.0),
    )
    observed = []
    original = navigation_reservation._smooth_clearance_preserving_leg

    def record_clearance(grid, leg, *, graph):
        result = original(grid, leg, graph=graph)
        observed.append(
            (
                min(grid.clearance[node] for node in leg),
                navigation._minimum_world_path_clearance(grid, result),
            )
        )
        return result

    monkeypatch.setattr(
        navigation_reservation,
        "_smooth_clearance_preserving_leg",
        record_clearance,
    )
    reservation = reserve_multiturn_route_for_distance(grid, 2.2, seed=17)

    assert reservation.usable_distance >= 2.2
    assert observed
    assert observed[-1][1] + 1e-12 >= observed[-1][0]


def test_multiturn_route_fails_without_a_direct_route_fallback() -> None:
    grid = _flat_grid(
        1,
        20,
        config=NavigationConfig(cell_size=0.25, clearance_weight=1.0),
    )

    with pytest.raises(nx.NetworkXNoPath, match="no high-clearance multi-turn route"):
        reserve_multiturn_route_for_distance(grid, 2.2, seed=42)


def test_required_distance_route_is_a_deterministic_direct_reservation() -> None:
    grid = _flat_grid(8, 8)

    first = generate_route_for_distance(grid, 8.0, start=(0, 0, 0), seed=17)
    second = generate_route_for_distance(grid, 8.0, start=(0, 0, 0), seed=17)

    assert first == second
    assert path_length(grid, first) >= 8.0
    assert first[0] == (0, 0, 0)
    assert len(first) == len(set(first))


def test_required_distance_recovers_when_bounded_sweep_is_too_short(
    monkeypatch,
) -> None:
    grid = _flat_grid(2, 8)

    def deliberately_short_pair(_graph, component, *, start):
        assert start is None
        return component[0], component[1]

    monkeypatch.setattr(
        navigation_reservation, "_farthest_pair", deliberately_short_pair
    )
    reservation = reserve_route_for_distance(grid, 5.0, seed=7)

    assert reservation.usable_distance >= 5.0


def test_route_reservation_fails_instead_of_manufacturing_multileg_distance() -> None:
    grid = _flat_grid(8, 8)

    with pytest.raises(nx.NetworkXNoPath, match="no direct route"):
        generate_route_for_distance(grid, 20.0, start=(0, 0, 0), seed=17)


def test_reservation_filters_capacity_before_seeded_component_ranking() -> None:
    blocked = np.zeros((5, 12), dtype=bool)
    blocked[:, 3] = True
    grid = _flat_grid(5, 12, blocked=blocked)

    selected = {
        reserve_route_for_distance(grid, 6.0, seed=seed).component_id
        for seed in range(16)
    }

    assert selected == {1}


def test_seed_ranks_only_equally_feasible_direct_components() -> None:
    blocked = np.zeros((5, 13), dtype=bool)
    blocked[:, 6] = True
    grid = _flat_grid(5, 13, blocked=blocked)

    first = reserve_route_for_distance(grid, 4.0, seed=11)
    repeated = reserve_route_for_distance(grid, 4.0, seed=11)
    selected = {
        reserve_route_for_distance(grid, 4.0, seed=seed).component_id
        for seed in range(32)
    }

    assert first == repeated
    assert selected == {0, 1}
    assert len(first.route_nodes) == len(set(first.route_nodes))


def test_large_route_reservation_does_not_use_quadratic_all_pairs_search(
    monkeypatch,
) -> None:
    grid = _flat_grid(40, 40)

    def reject_all_pairs(*_args, **_kwargs):
        raise AssertionError("all-pairs route search must not be used")

    monkeypatch.setattr(nx, "all_pairs_dijkstra_path_length", reject_all_pairs)

    reservation = reserve_route_for_distance(grid, 30.0, seed=19)

    assert reservation.usable_distance >= 30.0


def test_reservation_reports_anchor_clearance_headroom_and_immutable_geometry() -> None:
    heights = np.zeros((5, 5), dtype=float)
    normals = np.zeros(heights.shape + (3,), dtype=float)
    normals[..., 2] = 1.0
    headroom = np.full(heights.shape, 3.0)
    headroom[0, 0] = 2.1
    grid = build_navigation_grid(
        heights,
        normals,
        headroom=headroom,
        config=NavigationConfig(cell_size=1.0, minimum_headroom=2.0),
    )

    reservation = reserve_route_for_distance(
        grid,
        4.0,
        start=(0, 0, 0),
    )

    assert isinstance(reservation, NavigationReservation)
    assert reservation.route_nodes[0] == (0, 0, 0)
    assert reservation.local_anchor == (0, 2, 2)
    assert reservation.local_anchor_xyz == (2.0, 2.0, 0.0)
    assert reservation.local_clearance == pytest.approx(2.5)
    assert reservation.minimum_route_headroom == pytest.approx(2.1)
    assert reservation.usable_distance >= 4.0
    assert isinstance(reservation.route_xyz, tuple)
    with pytest.raises(FrozenInstanceError):
        reservation.usable_distance = 0.0


def test_localized_anchor_prefers_flat_walkable_support() -> None:
    normals = np.zeros((5, 5, 3), dtype=float)
    normals[..., 2] = 1.0
    normals[2, 2] = (0.5, 0.0, np.sqrt(0.75))
    grid = build_navigation_grid(
        np.zeros((5, 5), dtype=float),
        normals,
        config=NavigationConfig(cell_size=1.0, max_slope_degrees=35.0),
    )

    reservation = reserve_route_for_distance(grid, 4.0, seed=3)

    assert grid.normals[reservation.local_anchor][2] == pytest.approx(1.0)
    assert reservation.local_anchor != (0, 2, 2)


def test_simplification_keeps_obstacle_avoiding_segments() -> None:
    obstacle = np.zeros((5, 5), dtype=bool)
    obstacle[2, 1:4] = True
    grid = _flat_grid(5, 5, blocked=obstacle)
    path = astar_path(grid, (0, 2, 0), (0, 2, 4))

    simplified = simplify_path(grid, path)

    assert simplified[0] == path[0]
    assert simplified[-1] == path[-1]
    assert len(simplified) <= len(path)
    assert len(simplified) > 2
    assert not segment_is_walkable(grid, path[0], path[-1])


def test_safe_smoothing_preserves_endpoints_and_revalidates() -> None:
    grid = _flat_grid(6, 6)
    right_angle = [(0, 0, 0), (0, 0, 4), (0, 4, 4)]

    smoothed = smooth_path(grid, right_angle, iterations=2, simplify=False)

    assert np.array_equal(smoothed[0], np.array([0.0, 0.0, 0.0]))
    assert np.array_equal(smoothed[-1], np.array([4.0, 4.0, 0.0]))
    assert len(smoothed) > len(right_angle)
    assert validate_world_path(grid, smoothed)


def test_world_validation_traces_the_actual_subcell_chord() -> None:
    obstacle = np.zeros((3, 4), dtype=bool)
    obstacle[1, 1] = True
    grid = _flat_grid(
        3,
        4,
        blocked=obstacle,
        config=NavigationConfig(cell_size=1.0, allow_corner_cutting=True),
    )
    points = np.array([[0.0, 0.49, 0.0], [3.0, 1.49, 0.0]])

    assert segment_is_walkable(grid, (0, 0, 0), (0, 1, 3))
    assert not validate_world_path(grid, points)


def test_smoothing_an_obstacle_route_never_crosses_blocked_cells() -> None:
    obstacle = np.zeros((7, 7), dtype=bool)
    obstacle[2:5, 3] = True
    grid = _flat_grid(7, 7, blocked=obstacle)
    route = astar_path(grid, (0, 3, 0), (0, 3, 6))

    smoothed = smooth_path(grid, route, iterations=3)

    assert validate_world_path(grid, smoothed)
    assert not segment_is_walkable(grid, route[0], route[-1])
