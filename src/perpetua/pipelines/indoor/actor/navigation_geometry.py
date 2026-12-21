"""World-space projection and path geometry for actor navigation."""

from __future__ import annotations

from typing import Sequence

import networkx as nx
import numpy as np

from .navigation_grid import (
    GridNode,
    NavigationGrid,
    _coerce_node,
    _navigation_graph,
    node_is_walkable,
    node_to_world,
    nodes_to_world,
    world_to_cell,
)


def polyline_length(points: Sequence[Sequence[float]] | np.ndarray) -> float:
    points_array = np.asarray(points, dtype=float)
    if points_array.size == 0:
        return 0.0
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("points must have shape (count, 3)")
    if len(points_array) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points_array, axis=0), axis=1).sum())


def path_length(grid: NavigationGrid, path: Sequence[Sequence[int]]) -> float:
    return polyline_length(nodes_to_world(grid, path))


def _horizontal_polyline_length(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    points_array = np.asarray(points, dtype=float)
    if points_array.size == 0:
        return 0.0
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("points must have shape (count, 3)")
    if len(points_array) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points_array[:, :2], axis=0), axis=1).sum())


def _minimum_world_path_headroom(
    grid: NavigationGrid,
    points: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    points_array = np.asarray(points, dtype=float)
    if points_array.ndim != 2 or points_array.shape[1] != 3 or not len(points_array):
        raise ValueError("points must have non-empty shape (count, 3)")

    sampled_headroom: list[float] = []
    segments = zip(points_array, points_array[1:])
    for start_point, goal_point in segments:
        xy_cells = (
            np.max(np.abs(goal_point[:2] - start_point[:2])) / grid.config.cell_size
        )
        sample_count = max(1, int(np.ceil(xy_cells * 4)))
        for index in range(sample_count):
            point = start_point + (index / sample_count) * (goal_point - start_point)
            candidates = _candidate_layers_for_point(grid, point)
            if not candidates:
                raise ValueError("route point does not project to a walkable surface")
            sampled_headroom.append(float(grid.headroom[candidates[0]]))

    final_candidates = _candidate_layers_for_point(grid, points_array[-1])
    if not final_candidates:
        raise ValueError("route endpoint does not project to a walkable surface")
    sampled_headroom.append(float(grid.headroom[final_candidates[0]]))
    return min(sampled_headroom)


def _candidate_layers_for_point(
    grid: NavigationGrid, point: np.ndarray
) -> list[GridNode]:
    row, col = world_to_cell(grid, point)
    if not (0 <= row < grid.shape[1] and 0 <= col < grid.shape[2]):
        return []
    tolerance = grid.config.path_surface_tolerance + 1e-12
    candidates = [
        (layer, row, col)
        for layer in range(grid.num_layers)
        if grid.walkable[layer, row, col]
        and abs(grid.heights[layer, row, col] - point[2]) <= tolerance
    ]
    return sorted(
        candidates, key=lambda node: (abs(grid.heights[node] - point[2]), node)
    )


def project_point_to_surface(
    grid: NavigationGrid, point: Sequence[float]
) -> np.ndarray:
    """Project a world point vertically to the nearest compatible walkable layer."""

    point_array = np.asarray(point, dtype=float)
    if point_array.shape != (3,) or not np.all(np.isfinite(point_array)):
        raise ValueError("point must contain three finite coordinates")
    candidates = _candidate_layers_for_point(grid, point_array)
    if not candidates:
        raise ValueError("point does not project to a walkable surface")
    projected = point_array.copy()
    projected[2] = grid.heights[candidates[0]]
    return projected


def segment_is_walkable(
    grid: NavigationGrid,
    start: Sequence[int],
    goal: Sequence[int],
    *,
    graph: nx.Graph | None = None,
) -> bool:
    """Conservatively trace and revalidate a straight grid-node segment."""

    start_node = _coerce_node(start)
    goal_node = _coerce_node(goal)
    if not node_is_walkable(grid, start_node) or not node_is_walkable(grid, goal_node):
        return False
    if start_node == goal_node:
        return True
    graph = _navigation_graph(grid) if graph is None else graph

    start_point = node_to_world(grid, start_node)
    goal_point = node_to_world(grid, goal_node)
    return _world_segment_is_walkable(
        grid,
        start_point,
        goal_point,
        {start_node},
        {goal_node},
        graph,
    )


def _world_segment_is_walkable(
    grid: NavigationGrid,
    start_point: np.ndarray,
    goal_point: np.ndarray,
    start_nodes: set[GridNode],
    goal_nodes: set[GridNode],
    graph: nx.Graph,
) -> bool:
    xy_cells = np.max(np.abs(goal_point[:2] - start_point[:2])) / grid.config.cell_size
    sample_count = max(1, int(np.ceil(xy_cells * 4)))
    possible = start_nodes.copy()
    previous_cell = world_to_cell(grid, start_point)

    for index in range(1, sample_count + 1):
        fraction = index / sample_count
        point = start_point + fraction * (goal_point - start_point)
        candidates = _candidate_layers_for_point(grid, point)
        if not candidates:
            return False
        cell = (candidates[0][1], candidates[0][2])
        candidate_set = set(candidates)
        if cell == previous_cell:
            possible &= candidate_set
        else:
            possible = {
                candidate
                for candidate in candidates
                if any(graph.has_edge(previous, candidate) for previous in possible)
            }
        if not possible:
            return False
        previous_cell = cell
    return bool(possible & goal_nodes)


def validate_node_path(
    grid: NavigationGrid,
    path: Sequence[Sequence[int]],
    *,
    graph: nx.Graph | None = None,
) -> bool:
    if not path:
        return False
    nodes = [_coerce_node(node) for node in path]
    if any(not node_is_walkable(grid, node) for node in nodes):
        return False
    graph = _navigation_graph(grid) if graph is None else graph
    return all(
        segment_is_walkable(grid, first, second, graph=graph)
        for first, second in zip(nodes, nodes[1:])
    )


def simplify_path(
    grid: NavigationGrid,
    path: Sequence[Sequence[int]],
    *,
    graph: nx.Graph | None = None,
) -> list[GridNode]:
    """Greedily remove waypoints while retaining revalidated line of sight."""

    nodes = [_coerce_node(node) for node in path]
    if not nodes:
        return []
    graph = _navigation_graph(grid) if graph is None else graph
    if not validate_node_path(grid, nodes, graph=graph):
        raise ValueError("path is not traversable")
    if len(nodes) <= 2:
        return nodes

    simplified = [nodes[0]]
    anchor_index = 0
    while anchor_index < len(nodes) - 1:
        for candidate_index in range(len(nodes) - 1, anchor_index, -1):
            if segment_is_walkable(
                grid,
                nodes[anchor_index],
                nodes[candidate_index],
                graph=graph,
            ):
                simplified.append(nodes[candidate_index])
                anchor_index = candidate_index
                break
    return simplified


def validate_world_path(
    grid: NavigationGrid,
    points: Sequence[Sequence[float]] | np.ndarray,
    *,
    graph: nx.Graph | None = None,
) -> bool:
    """Project and revalidate every segment of a world-space path."""

    points_array = np.asarray(points, dtype=float)
    if (
        points_array.ndim != 2
        or points_array.shape[1] != 3
        or len(points_array) == 0
        or not np.all(np.isfinite(points_array))
    ):
        return False

    nodes: list[GridNode] = []
    for point in points_array:
        candidates = _candidate_layers_for_point(grid, point)
        if not candidates:
            return False
        nodes.append(candidates[0])

    graph = _navigation_graph(grid) if graph is None else graph
    return all(
        _world_segment_is_walkable(
            grid,
            first_point,
            second_point,
            {first_node},
            {second_node},
            graph,
        )
        for first_point, second_point, first_node, second_node in zip(
            points_array,
            points_array[1:],
            nodes,
            nodes[1:],
        )
    )


def smooth_path(
    grid: NavigationGrid,
    path: Sequence[Sequence[int]],
    *,
    iterations: int | None = None,
    simplify: bool = True,
    graph: nx.Graph | None = None,
) -> np.ndarray:
    """Apply reprojected Chaikin smoothing, accepting only valid iterations."""

    if iterations is None:
        iterations = grid.config.smoothing_iterations
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    graph = _navigation_graph(grid) if graph is None else graph
    nodes = (
        simplify_path(grid, path, graph=graph)
        if simplify
        else [_coerce_node(node) for node in path]
    )
    if not validate_node_path(grid, nodes, graph=graph):
        raise ValueError("path is not traversable")
    points = nodes_to_world(grid, nodes)
    if len(points) < 3:
        return points

    weight = grid.config.smoothing_weight
    for _ in range(iterations):
        candidate = [points[0]]
        try:
            for first, second in zip(points, points[1:]):
                near_first = (1 - weight) * first + weight * second
                near_second = weight * first + (1 - weight) * second
                candidate.append(project_point_to_surface(grid, near_first))
                candidate.append(project_point_to_surface(grid, near_second))
        except ValueError as error:
            raise ValueError("path smoothing left the navigable surface") from error
        candidate.append(points[-1])
        candidate_array = np.asarray(candidate)
        keep = np.concatenate(
            ([True], np.linalg.norm(np.diff(candidate_array, axis=0), axis=1) > 1e-12)
        )
        candidate_array = candidate_array[keep]
        if not validate_world_path(grid, candidate_array, graph=graph):
            raise ValueError("path smoothing left the collision-free corridor")
        points = candidate_array
    return points


safe_smooth_path = smooth_path
revalidate_path = validate_world_path
