"""Deterministic coverage-driven exploration on walkable navigation graphs."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from .navigation_geometry import (
    project_point_to_surface,
    smooth_path,
    validate_world_path,
)
from .navigation_grid import (
    NavigationGrid,
    build_navigation_graph,
    node_to_world,
)

DEFAULT_CLEARANCE_BANDS = (0.35, 0.70, 1.25)

__all__ = [
    "DEFAULT_CLEARANCE_BANDS",
    "ErgodicRoute",
    "explore_ergodic_route",
    "plan_ergodic_route",
    "plan_ergodic_route_with_state",
]


@dataclass(frozen=True)
class ErgodicRoute:
    """A walkable graph route and its world-space polyline."""

    nodes: tuple[Hashable, ...]
    points: np.ndarray
    horizontal_distance: float
    coverage_fraction: float
    visit_weights: dict[Hashable, float]


def explore_ergodic_route(
    navigation: NavigationGrid | nx.Graph | Collection[Hashable],
    start_node: Hashable,
    target_distance: float,
    *,
    seed: int,
    clearance_bands: Sequence[float] = DEFAULT_CLEARANCE_BANDS,
    allowed_nodes: Collection[Hashable] | None = None,
    cell_size: float = 1.0,
    end_node: Hashable | None = None,
    initial_visits: Mapping[Hashable, float] | None = None,
    visit_decay: float = 1.0,
    visit_heatmap_radius: float = 1.25,
    visit_heatmap_sigma: float = 0.5,
    maximum_revisit_edge_multiplier: float = 2.0,
    clearance_traversal_multipliers: Sequence[float] = (1.0, 1.5, 5.0),
    attraction_points: Sequence[Sequence[float]] = (),
    attraction_weight: float = 0.0,
    attraction_radius: float = 2.0,
) -> ErgodicRoute:
    """Build a smooth loopy route that covers high-clearance walkable space.

    The route is assembled exclusively from paths in the supplied navigation
    graph. Repeated nodes are allowed, so long routes can keep exploring one
    finite connected domain instead of exhausting it. ``target_distance`` is
    a preference; a fixed ``end_node`` may require a longer safe route.
    """

    if not np.isfinite(target_distance) or target_distance <= 0:
        raise ValueError("target_distance must be finite and positive")
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be finite and positive")
    if not np.isfinite(visit_decay) or not 0.0 <= visit_decay <= 1.0:
        raise ValueError("visit_decay must be finite and between zero and one")
    if not np.isfinite(visit_heatmap_radius) or visit_heatmap_radius <= 0.0:
        raise ValueError("visit_heatmap_radius must be finite and positive")
    if not np.isfinite(visit_heatmap_sigma) or visit_heatmap_sigma <= 0.0:
        raise ValueError("visit_heatmap_sigma must be finite and positive")
    if (
        not np.isfinite(maximum_revisit_edge_multiplier)
        or maximum_revisit_edge_multiplier < 1.0
    ):
        raise ValueError(
            "maximum_revisit_edge_multiplier must be finite and at least one"
        )
    if not np.isfinite(attraction_weight) or attraction_weight < 0.0:
        raise ValueError("attraction_weight must be finite and non-negative")
    if not np.isfinite(attraction_radius) or attraction_radius <= 0.0:
        raise ValueError("attraction_radius must be finite and positive")
    bands = np.asarray(clearance_bands, dtype=float)
    if (
        bands.ndim != 1
        or np.any(~np.isfinite(bands))
        or np.any(bands < 0)
        or np.any(np.diff(bands) <= 0)
    ):
        raise ValueError("clearance_bands must be finite, non-negative, and increasing")
    traversal_multipliers = np.asarray(
        clearance_traversal_multipliers,
        dtype=float,
    )
    if (
        traversal_multipliers.shape != (3,)
        or np.any(~np.isfinite(traversal_multipliers))
        or np.any(traversal_multipliers <= 0.0)
    ):
        raise ValueError(
            "clearance_traversal_multipliers must contain positive finite "
            "expressive, controlled, and compact values"
        )

    graph, positions, clearances = _navigation_domain(navigation, cell_size)
    if allowed_nodes is not None:
        graph = graph.subgraph(set(allowed_nodes)).copy()
    if start_node not in graph:
        raise ValueError("start_node is not in the allowed walkable domain")

    component_nodes = nx.node_connected_component(graph, start_node)
    graph = graph.subgraph(component_nodes).copy()
    if graph.number_of_nodes() < 2 or graph.number_of_edges() == 0:
        raise ValueError("start_node has no explorable walkable component")
    if end_node is not None and end_node not in graph:
        raise ValueError("end_node is not reachable from start_node")

    nodes = sorted(graph.nodes, key=repr)
    positions = {node: positions[node] for node in nodes}
    clearances = {node: clearances[node] for node in nodes}
    edge_lengths = np.asarray(
        [_horizontal_edge_distance(graph, positions, first, second) for first, second in graph.edges],
        dtype=float,
    )
    if np.any(~np.isfinite(edge_lengths)) or np.any(edge_lengths <= 0):
        raise ValueError("navigation edges must have positive horizontal distance")
    clearance_rank = {
        node: int(np.searchsorted(bands, clearances[node], side="right"))
        for node in nodes
    }
    target_weights = np.asarray(
        [(1.0 + clearance_rank[node]) ** 2 for node in nodes],
        dtype=float,
    )
    target_weights /= target_weights.sum()
    node_index = {node: index for index, node in enumerate(nodes)}
    position_xy = np.stack([positions[node][:2] for node in nodes])
    target_xy = np.asarray(attraction_points, dtype=float)
    if target_xy.size:
        target_xy = target_xy.reshape((-1, target_xy.shape[-1]))[:, :2]
        if np.any(~np.isfinite(target_xy)):
            raise ValueError("attraction_points must be finite")
    else:
        target_xy = np.empty((0, 2), dtype=float)
    visit_tree = cKDTree(position_xy)
    visits = np.asarray(
        [
            0.0 if initial_visits is None else float(initial_visits.get(node, 0.0))
            for node in nodes
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(visits)) or np.any(visits < 0.0):
        raise ValueError("initial_visits must contain finite non-negative weights")
    visits *= visit_decay
    _add_spatial_visit(
        visits,
        node_index[start_node],
        position_xy,
        visit_tree,
        visit_heatmap_radius,
        visit_heatmap_sigma,
    )

    rng = np.random.default_rng(seed)
    route = [start_node]
    current = start_node
    previous: Hashable | None = None
    achieved = 0.0
    median_edge = float(np.median(edge_lengths))
    preferred_leg = max(4.0 * median_edge, np.sqrt(len(nodes)) * median_edge)
    max_iterations = int(np.ceil(target_distance / edge_lengths.min()) * 4 + len(nodes))

    for _ in range(max_iterations):
        current_end_path: list[Hashable] | None = None
        current_end_distance = 0.0
        if end_node is not None:
            current_end_path = _shortest_horizontal_path(
                graph, positions, current, end_node
            )
            current_end_distance = _path_distance(
                graph, positions, current_end_path
            )
            if achieved + current_end_distance >= target_distance:
                achieved = _append_path(
                    graph,
                    positions,
                    route,
                    current_end_path[1:],
                    visits,
                    node_index,
                    position_xy,
                    visit_tree,
                    visit_heatmap_radius,
                    visit_heatmap_sigma,
                    achieved,
                )
                break

        weighted_distances, paths = nx.single_source_dijkstra(
            graph,
            current,
            weight=lambda first, second, data: _coverage_edge_cost(
                data,
                clearances[first],
                clearances[second],
                bands,
                traversal_multipliers,
                positions,
                first,
                second,
                first_visit_heat=visits[node_index[first]],
                second_visit_heat=visits[node_index[second]],
                maximum_revisit_edge_multiplier=maximum_revisit_edge_multiplier,
            ),
        )
        candidates = [node for node in nodes if node != current and node in paths]
        if not candidates:
            raise RuntimeError("walkable component cannot produce an exploration leg")

        remaining = target_distance - achieved
        total_visits = max(float(visits.sum()), 1.0)
        desired_leg = min(preferred_leg, max(remaining, median_edge))
        scores: list[tuple[float, str, Hashable]] = []
        for candidate in candidates:
            path = paths[candidate]
            path_distance = _path_distance(graph, positions, path)
            if path_distance <= 0:
                continue
            index = node_index[candidate]
            expected_visits = target_weights[index] * total_visits
            deficit = expected_visits - visits[index]
            novelty = 1.0 / (1.0 + visits[index])
            clearance_score = (
                2.0 * clearance_rank[candidate] / max(len(bands), 1)
            )
            leg_score = float(
                np.exp(-0.5 * ((path_distance - desired_leg) / desired_leg) ** 2)
            )
            heading_score = _heading_continuity(
                positions,
                previous,
                current,
                path[1],
            )
            attraction_score = (
                float(
                    np.exp(
                        -0.5
                        * (
                            np.linalg.norm(
                                target_xy - positions[candidate][:2],
                                axis=1,
                            )
                            / attraction_radius
                        )
                        ** 2
                    ).max()
                )
                if len(target_xy)
                else 0.0
            )
            jitter = float(rng.uniform(0.0, 0.05))
            score = (
                2.0 * novelty
                + deficit
                + clearance_score
                + 0.5 * leg_score
                + 0.35 * heading_score
                + attraction_weight * attraction_score
                + jitter
                - 0.05 * weighted_distances[candidate]
            )
            scores.append((score, repr(candidate), candidate))
        if not scores:
            raise RuntimeError("walkable component has no positive-length exploration leg")

        _, _, target = max(scores, key=lambda item: (item[0], item[1]))
        leg = paths[target]
        completed = False
        for next_node in leg[1:]:
            edge_distance = _horizontal_edge_distance(
                graph, positions, current, next_node
            )
            next_total = achieved + edge_distance
            next_end_path: list[Hashable] | None = None
            next_end_distance = 0.0
            if end_node is not None:
                next_end_path = _shortest_horizontal_path(
                    graph, positions, next_node, end_node
                )
                next_end_distance = _path_distance(
                    graph, positions, next_end_path
                )

            if end_node is not None and next_total + next_end_distance >= target_distance:
                achieved = _append_path(
                    graph,
                    positions,
                    route,
                    [next_node, *next_end_path[1:]],
                    visits,
                    node_index,
                    position_xy,
                    visit_tree,
                    visit_heatmap_radius,
                    visit_heatmap_sigma,
                    achieved,
                )
                completed = True
                break

            if end_node is None and next_total >= target_distance:
                route.append(next_node)
                _add_spatial_visit(
                    visits,
                    node_index[next_node],
                    position_xy,
                    visit_tree,
                    visit_heatmap_radius,
                    visit_heatmap_sigma,
                )
                achieved = next_total
                completed = True
                break
            route.append(next_node)
            _add_spatial_visit(
                visits,
                node_index[next_node],
                position_xy,
                visit_tree,
                visit_heatmap_radius,
                visit_heatmap_sigma,
            )
            achieved = next_total
            previous, current = current, next_node
            if end_node is not None:
                current_end_path = next_end_path
                current_end_distance = next_end_distance
        if completed:
            break
        if route[-1] != current:
            previous, current = current, route[-1]
    else:
        raise RuntimeError("ergodic exploration did not reach the requested distance")

    route_points = np.stack([positions[node] for node in route])
    coverage = float(len(set(route)) / len(nodes))
    return ErgodicRoute(
        nodes=tuple(route),
        points=route_points,
        horizontal_distance=float(achieved),
        coverage_fraction=coverage,
        visit_weights={
            node: float(visits[node_index[node]])
            for node in nodes
            if visits[node_index[node]] > 0.0
        },
    )


def plan_ergodic_route(
    navigation: NavigationGrid,
    start_node: Hashable,
    target_distance: float,
    *,
    seed: int,
    clearance_bands: Sequence[float] = DEFAULT_CLEARANCE_BANDS,
    allowed_nodes: Collection[Hashable] | None = None,
    cell_size: float = 1.0,
    end_node: Hashable | None = None,
    initial_visits: Mapping[Hashable, float] | None = None,
    visit_decay: float = 1.0,
    visit_heatmap_radius: float = 1.25,
    visit_heatmap_sigma: float = 0.5,
    maximum_revisit_edge_multiplier: float = 2.0,
    clearance_traversal_multipliers: Sequence[float] = (1.0, 1.5, 5.0),
    attraction_points: Sequence[Sequence[float]] = (),
    attraction_weight: float = 0.0,
    attraction_radius: float = 2.0,
) -> tuple[tuple[Hashable, ...], np.ndarray]:
    """Return the graph skeleton and collision-checked continuous route."""

    state, curve = plan_ergodic_route_with_state(
        navigation,
        start_node,
        target_distance,
        seed=seed,
        clearance_bands=clearance_bands,
        allowed_nodes=allowed_nodes,
        cell_size=cell_size,
        end_node=end_node,
        initial_visits=initial_visits,
        visit_decay=visit_decay,
        visit_heatmap_radius=visit_heatmap_radius,
        visit_heatmap_sigma=visit_heatmap_sigma,
        maximum_revisit_edge_multiplier=maximum_revisit_edge_multiplier,
        clearance_traversal_multipliers=clearance_traversal_multipliers,
        attraction_points=attraction_points,
        attraction_weight=attraction_weight,
        attraction_radius=attraction_radius,
    )
    return state.nodes, curve


def plan_ergodic_route_with_state(
    navigation: NavigationGrid,
    start_node: Hashable,
    target_distance: float,
    *,
    seed: int,
    clearance_bands: Sequence[float] = DEFAULT_CLEARANCE_BANDS,
    allowed_nodes: Collection[Hashable] | None = None,
    cell_size: float = 1.0,
    end_node: Hashable | None = None,
    initial_visits: Mapping[Hashable, float] | None = None,
    visit_decay: float = 1.0,
    visit_heatmap_radius: float = 1.25,
    visit_heatmap_sigma: float = 0.5,
    maximum_revisit_edge_multiplier: float = 2.0,
    clearance_traversal_multipliers: Sequence[float] = (1.0, 1.5, 5.0),
    attraction_points: Sequence[Sequence[float]] = (),
    attraction_weight: float = 0.0,
    attraction_radius: float = 2.0,
) -> tuple[ErgodicRoute, np.ndarray]:
    """Return the accepted discrete exploration state and continuous route.

    ``end_node`` may reserve the final graph path to a doorway gate while the
    preceding route explores the rest of the allowed walkable domain.
    """

    skeleton_distance = target_distance
    smoothing_graph = build_navigation_graph(navigation)
    if allowed_nodes is not None:
        smoothing_graph = smoothing_graph.subgraph(set(allowed_nodes)).copy()
    for _ in range(4):
        route = explore_ergodic_route(
            navigation,
            start_node,
            skeleton_distance,
            seed=seed,
            clearance_bands=clearance_bands,
            allowed_nodes=allowed_nodes,
            cell_size=cell_size,
            end_node=end_node,
            initial_visits=initial_visits,
            visit_decay=visit_decay,
            visit_heatmap_radius=visit_heatmap_radius,
            visit_heatmap_sigma=visit_heatmap_sigma,
            maximum_revisit_edge_multiplier=maximum_revisit_edge_multiplier,
            clearance_traversal_multipliers=clearance_traversal_multipliers,
            attraction_points=attraction_points,
            attraction_weight=attraction_weight,
            attraction_radius=attraction_radius,
        )
        try:
            initial = smooth_path(
                navigation,
                route.nodes,
                simplify=False,
                graph=smoothing_graph,
            )
            curved = _continuous_coverage_curve(
                navigation,
                initial,
                route.nodes,
                max(target_distance, route.horizontal_distance),
                seed=seed,
                allowed_nodes=allowed_nodes,
                graph=smoothing_graph,
            )
        except ValueError as error:
            raise RuntimeError(
                "continuous exploration left the walkable domain"
            ) from error
        curved_distance = _polyline_horizontal_distance(curved)
        if curved_distance + 1e-9 >= target_distance:
            return route, curved
        skeleton_distance += target_distance - curved_distance + navigation.config.cell_size
    raise RuntimeError("curved ergodic route did not reach the requested distance")


def _continuous_coverage_curve(
    navigation: NavigationGrid,
    initial: np.ndarray,
    route_nodes: Sequence[Hashable],
    target_distance: float,
    *,
    seed: int,
    allowed_nodes: Collection[Hashable] | None,
    graph: nx.Graph,
) -> np.ndarray:
    """Bend a proven graph route with a low-frequency clearance-safe spline."""

    initial = np.asarray(initial, dtype=float)
    if len(initial) < 4:
        return initial
    layers = {int(node[0]) for node in route_nodes}
    if len(layers) != 1:
        raise ValueError("continuous exploration must remain on one navigation layer")
    layer = layers.pop()
    allowed = (
        set(graph.nodes)
        if allowed_nodes is None
        else {node for node in allowed_nodes if node in graph}
    )
    allowed = {node for node in allowed if int(node[0]) == layer}
    if not allowed:
        raise ValueError("continuous exploration has no allowed navigation cells")
    allowed_xy = np.stack([node_to_world(navigation, node)[:2] for node in allowed])
    lower_bound = allowed_xy.min(axis=0)
    upper_bound = allowed_xy.max(axis=0)

    mask = np.zeros(navigation.shape[1:], dtype=bool)
    for _layer, row, col in allowed:
        mask[int(row), int(col)] = True
    safe_distance = distance_transform_edt(mask) * navigation.config.cell_size
    cell_size = navigation.config.cell_size
    sample_count = max(64, int(np.ceil(target_distance / (0.25 * cell_size))) + 1)
    base = _resample_polyline(initial, sample_count)
    deltas = np.gradient(base[:, :2], axis=0)
    tangent_norm = np.linalg.norm(deltas, axis=1, keepdims=True)
    tangents = deltas / np.maximum(tangent_norm, 1e-9)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))

    control_count = min(16, max(6, int(np.ceil(target_distance / 8.0)) + 3))
    degree = 3
    knots = _clamped_uniform_knots(control_count, degree)
    parameters = np.linspace(0.0, 1.0, sample_count)
    basis = BSpline.design_matrix(parameters, knots, degree).toarray()
    origin_x, origin_y = navigation.config.origin[:2]
    rows = (base[:, 1] - origin_y) / cell_size
    cols = (base[:, 0] - origin_x) / cell_size
    margin = map_coordinates(
        safe_distance,
        np.vstack((rows, cols)),
        order=1,
        mode="constant",
        cval=0.0,
    )
    available_offset = np.minimum(
        1.0,
        0.45 * np.maximum(margin - cell_size, 0.0),
    )
    rng = np.random.default_rng(
        np.random.SeedSequence((seed, 0x63757276655F726F757465))
    )
    offset_controls = rng.uniform(-1.0, 1.0, size=control_count)
    offset_controls[0] = 0.0
    offset_controls[-1] = 0.0
    normalized_offset = basis @ offset_controls
    normalized_offset *= np.sin(np.pi * parameters)
    proposed_offset = normalized_offset * available_offset

    def deform(scale: float) -> np.ndarray:
        xy = base[:, :2] + scale * proposed_offset[:, None] * normals
        return np.stack(
            [
                project_point_to_surface(
                    navigation,
                    (point[0], point[1], z),
                )
                for point, z in zip(xy, base[:, 2])
            ]
        )

    best = base
    low, high = 0.0, 1.0
    for _ in range(12):
        scale = (low + high) / 2.0
        try:
            candidate = deform(scale)
        except ValueError:
            high = scale
            continue
        inside_bounds = np.all(candidate[:, :2] >= lower_bound - 1e-9) and np.all(
            candidate[:, :2] <= upper_bound + 1e-9
        )
        if inside_bounds and validate_world_path(navigation, candidate, graph=graph):
            best = candidate
            low = scale
        else:
            high = scale
    return best


def _clamped_uniform_knots(control_count: int, degree: int) -> np.ndarray:
    interior_count = control_count - degree - 1
    interior = (
        np.linspace(0.0, 1.0, interior_count + 2)[1:-1]
        if interior_count
        else np.empty(0, dtype=float)
    )
    return np.concatenate(
        (
            np.zeros(degree + 1, dtype=float),
            interior,
            np.ones(degree + 1, dtype=float),
        )
    )


def _resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    segment_lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    if cumulative[-1] <= 0.0:
        raise ValueError("exploration route has zero horizontal length")
    distances = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack(
        [
            np.interp(distances, cumulative, points[:, axis])
            for axis in range(3)
        ]
    )


def _navigation_domain(
    navigation: NavigationGrid | nx.Graph | Collection[Hashable],
    cell_size: float,
) -> tuple[
    nx.Graph,
    dict[Hashable, np.ndarray],
    dict[Hashable, float],
]:
    if isinstance(navigation, NavigationGrid):
        graph = build_navigation_graph(navigation)
        positions = {
            node: node_to_world(navigation, node).astype(float) for node in graph.nodes
        }
        clearances = {
            node: float(navigation.clearance[node]) for node in graph.nodes
        }
        return graph, positions, clearances

    if isinstance(navigation, nx.Graph):
        graph = navigation.copy(as_view=False)
        positions = {
            node: _graph_node_position(graph, node, cell_size) for node in graph.nodes
        }
        clearances = {
            node: _graph_node_clearance(graph, node) for node in graph.nodes
        }
        return graph, positions, clearances

    return _graph_from_allowed_nodes(navigation, cell_size)


def _graph_from_allowed_nodes(
    allowed_nodes: Collection[Hashable],
    cell_size: float,
) -> tuple[nx.Graph, dict[Hashable, np.ndarray], dict[Hashable, float]]:
    nodes = set(allowed_nodes)
    if not nodes:
        raise ValueError("allowed node set cannot be empty")
    if not all(
        isinstance(node, tuple)
        and len(node) in {2, 3}
        and all(isinstance(axis, (int, np.integer)) for axis in node)
        for node in nodes
    ):
        raise TypeError("allowed node sets must contain 2D or 3D integer grid tuples")
    dimensions = {len(node) for node in nodes}
    if len(dimensions) != 1:
        raise ValueError("allowed node tuples must have a consistent dimensionality")

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    offsets = [
        (row_offset, col_offset)
        for row_offset in (-1, 0, 1)
        for col_offset in (-1, 0, 1)
        if (row_offset, col_offset) != (0, 0)
    ]
    for node in nodes:
        prefix = node[:-2]
        row, col = node[-2:]
        for row_offset, col_offset in offsets:
            neighbor = (*prefix, row + row_offset, col + col_offset)
            if len(node) == 2:
                neighbor = neighbor[-2:]
            if neighbor not in nodes or repr(neighbor) <= repr(node):
                continue
            horizontal = cell_size * float(np.hypot(row_offset, col_offset))
            graph.add_edge(
                node,
                neighbor,
                weight=horizontal,
                distance=horizontal,
                horizontal_distance=horizontal,
            )

    positions = {
        node: np.array(
            [node[-1] * cell_size, node[-2] * cell_size, 0.0],
            dtype=float,
        )
        for node in nodes
    }
    clearances = _allowed_node_clearances(nodes, cell_size)
    for first, second in graph.edges:
        graph.edges[first, second]["clearance"] = min(
            clearances[first], clearances[second]
        )
    return graph, positions, clearances


def _allowed_node_clearances(
    nodes: set[Hashable],
    cell_size: float,
) -> dict[Hashable, float]:
    layers: dict[tuple[int, ...], list[Hashable]] = {}
    for node in nodes:
        layers.setdefault(tuple(node[:-2]), []).append(node)

    result: dict[Hashable, float] = {}
    for layer_nodes in layers.values():
        rows = [node[-2] for node in layer_nodes]
        cols = [node[-1] for node in layer_nodes]
        min_row, max_row = min(rows), max(rows)
        min_col, max_col = min(cols), max(cols)
        mask = np.zeros((max_row - min_row + 1, max_col - min_col + 1), dtype=bool)
        for node in layer_nodes:
            mask[node[-2] - min_row, node[-1] - min_col] = True
        padded = np.pad(mask, 1, constant_values=False)
        clearance = distance_transform_edt(padded)[1:-1, 1:-1] * cell_size
        for node in layer_nodes:
            result[node] = float(
                clearance[node[-2] - min_row, node[-1] - min_col]
            )
    return result


def _graph_node_position(
    graph: nx.Graph,
    node: Hashable,
    cell_size: float,
) -> np.ndarray:
    attributes: Mapping[str, object] = graph.nodes[node]
    value = attributes.get("position", attributes.get("xyz"))
    if value is not None:
        position = np.asarray(value, dtype=float)
        if position.shape not in {(2,), (3,)} or np.any(~np.isfinite(position)):
            raise ValueError(f"node {node!r} has an invalid position")
        return np.pad(position, (0, 3 - len(position)))
    if isinstance(node, tuple) and len(node) in {2, 3}:
        return np.array(
            [float(node[-1]) * cell_size, float(node[-2]) * cell_size, 0.0],
            dtype=float,
        )
    raise ValueError(
        "graph nodes must provide a finite position/xyz attribute or use grid tuples"
    )


def _graph_node_clearance(graph: nx.Graph, node: Hashable) -> float:
    value = graph.nodes[node].get("clearance")
    if value is None:
        edge_values = [
            data.get("clearance")
            for _, _, data in graph.edges(node, data=True)
            if data.get("clearance") is not None
        ]
        value = max(edge_values, default=np.inf)
    clearance = float(value)
    if np.isnan(clearance) or clearance < 0:
        raise ValueError(f"node {node!r} has invalid clearance")
    return clearance


def _horizontal_edge_distance(
    graph: nx.Graph,
    positions: Mapping[Hashable, np.ndarray],
    first: Hashable,
    second: Hashable,
) -> float:
    value = graph.edges[first, second].get("horizontal_distance")
    if value is None:
        value = np.linalg.norm(positions[second][:2] - positions[first][:2])
    return float(value)


def _path_distance(
    graph: nx.Graph,
    positions: Mapping[Hashable, np.ndarray],
    path: Sequence[Hashable],
) -> float:
    return float(
        sum(
            _horizontal_edge_distance(graph, positions, first, second)
            for first, second in zip(path, path[1:])
        )
    )


def _shortest_horizontal_path(
    graph: nx.Graph,
    positions: Mapping[Hashable, np.ndarray],
    start: Hashable,
    end: Hashable,
) -> list[Hashable]:
    return nx.shortest_path(
        graph,
        start,
        end,
        weight=lambda first, second, _: _horizontal_edge_distance(
            graph, positions, first, second
        ),
    )


def _append_path(
    graph: nx.Graph,
    positions: Mapping[Hashable, np.ndarray],
    route: list[Hashable],
    nodes: Sequence[Hashable],
    visits: np.ndarray,
    node_index: Mapping[Hashable, int],
    position_xy: np.ndarray,
    visit_tree: cKDTree,
    visit_heatmap_radius: float,
    visit_heatmap_sigma: float,
    achieved: float,
) -> float:
    current = route[-1]
    for node in nodes:
        achieved += _horizontal_edge_distance(graph, positions, current, node)
        route.append(node)
        _add_spatial_visit(
            visits,
            node_index[node],
            position_xy,
            visit_tree,
            visit_heatmap_radius,
            visit_heatmap_sigma,
        )
        current = node
    return achieved


def _add_spatial_visit(
    visits: np.ndarray,
    visited_index: int,
    position_xy: np.ndarray,
    visit_tree: cKDTree,
    radius: float,
    sigma: float,
    amount: float = 1.0,
) -> None:
    nearby = np.asarray(
        visit_tree.query_ball_point(position_xy[visited_index], radius),
        dtype=int,
    )
    offsets = position_xy[nearby] - position_xy[visited_index]
    squared_distance = np.einsum("ij,ij->i", offsets, offsets)
    visits[nearby] += amount * np.exp(-0.5 * squared_distance / sigma**2)


def _coverage_edge_cost(
    data: Mapping[str, object],
    first_clearance: float,
    second_clearance: float,
    bands: np.ndarray,
    clearance_traversal_multipliers: Sequence[float],
    positions: Mapping[Hashable, np.ndarray],
    first: Hashable,
    second: Hashable,
    *,
    first_visit_heat: float,
    second_visit_heat: float,
    maximum_revisit_edge_multiplier: float,
) -> float:
    distance = data.get("horizontal_distance")
    if distance is None:
        distance = np.linalg.norm(positions[second][:2] - positions[first][:2])
    clearance = min(first_clearance, second_clearance)
    rank = int(np.searchsorted(bands, clearance, side="right"))
    if rank >= len(bands):
        clearance_multiplier = clearance_traversal_multipliers[0]
    elif rank == len(bands) - 1:
        clearance_multiplier = clearance_traversal_multipliers[1]
    else:
        clearance_multiplier = clearance_traversal_multipliers[2]
    edge_heat = min(1.0, 0.5 * (first_visit_heat + second_visit_heat))
    revisit_multiplier = 1.0 + (
        maximum_revisit_edge_multiplier - 1.0
    ) * edge_heat
    return float(distance) * clearance_multiplier * revisit_multiplier


def _polyline_horizontal_distance(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum())


def _heading_continuity(
    positions: Mapping[Hashable, np.ndarray],
    previous: Hashable | None,
    current: Hashable,
    following: Hashable,
) -> float:
    if previous is None:
        return 0.5
    incoming = positions[current][:2] - positions[previous][:2]
    outgoing = positions[following][:2] - positions[current][:2]
    denominator = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
    if denominator == 0:
        return 0.0
    cosine = float(np.clip(np.dot(incoming, outgoing) / denominator, -1.0, 1.0))
    return 0.5 * (cosine + 1.0)
