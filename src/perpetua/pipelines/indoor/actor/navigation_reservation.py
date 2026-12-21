"""Route reservation strategies for actor navigation grids."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

import networkx as nx
import numpy as np

from .navigation_geometry import (
    _candidate_layers_for_point,
    _horizontal_polyline_length,
    _minimum_world_path_headroom,
    smooth_path,
    validate_world_path,
)
from .navigation_grid import (
    GridNode,
    NavigationGrid,
    _coerce_node,
    _navigation_graph,
    astar_path,
    node_to_world,
    nodes_to_world,
    turn_angle,
)


@dataclass(frozen=True)
class NavigationReservation:
    """A collision-free direct route reserved within one connected component.

    ``route_nodes`` is the discrete A* result. ``route_xyz`` is its simplified
    and smoothed world-space representation, so the two sequences need not have
    the same length. All sequence fields use tuples to keep reservations
    immutable and safe to persist in actor recipes.
    """

    component_id: int
    component: tuple[GridNode, ...]
    route_nodes: tuple[GridNode, ...]
    route_xyz: tuple[tuple[float, float, float], ...]
    usable_distance: float
    local_anchor: GridNode
    local_anchor_xyz: tuple[float, float, float]
    local_clearance: float
    minimum_route_headroom: float
    route_anchors: tuple[GridNode, ...] = ()

    def to_recipe(self) -> dict[str, object]:
        def finite_or_unbounded(value: float) -> float | None:
            return float(value) if np.isfinite(value) else None

        return {
            "component_id": self.component_id,
            "component": self.component,
            "route_nodes": self.route_nodes,
            "route_xyz": self.route_xyz,
            "usable_distance": self.usable_distance,
            "local_anchor": self.local_anchor,
            "local_anchor_xyz": self.local_anchor_xyz,
            "local_clearance": finite_or_unbounded(self.local_clearance),
            "minimum_route_headroom": finite_or_unbounded(self.minimum_route_headroom),
            "route_anchors": self.route_anchors,
        }


def _connected_components(graph: nx.Graph) -> list[tuple[GridNode, ...]]:
    components = [
        tuple(sorted(component)) for component in nx.connected_components(graph)
    ]
    return sorted(components, key=lambda component: component[0])


def _farthest_pair(
    graph: nx.Graph,
    component: tuple[GridNode, ...],
    *,
    start: GridNode | None,
) -> tuple[GridNode, GridNode]:
    """Return deterministic endpoints of a long direct route in the component.

    A bounded farthest-point sweep avoids the quadratic all-pairs search that
    is prohibitive for large navigation grids.  Route construction
    remains an exact A* search between the selected endpoints.
    """

    if len(component) == 1:
        return component[0], component[0]

    subgraph = graph.subgraph(component)

    def farthest_from(source: GridNode) -> tuple[GridNode, float]:
        distances = nx.single_source_dijkstra_path_length(
            subgraph,
            source,
            weight="horizontal_distance",
        )
        target = min(distances, key=lambda node: (-float(distances[node]), node))
        return target, float(distances[target])

    if start is not None:
        target, distance = farthest_from(start)
        if target == start or distance <= 0.0:
            raise nx.NetworkXNoPath("the component contains no traversable edge")
        return start, target

    current = component[0]
    best_distance = -np.inf
    best_pair: tuple[GridNode, GridNode] | None = None
    for _ in range(2):
        target, distance = farthest_from(current)
        pair = tuple(sorted((current, target)))
        if distance > best_distance + 1e-12 or (
            abs(distance - best_distance) <= 1e-12
            and (best_pair is None or pair < best_pair)
        ):
            best_distance = distance
            best_pair = pair
        current = target

    if best_pair is None or best_pair[0] == best_pair[1]:
        raise nx.NetworkXNoPath("the component contains no traversable edge")
    return best_pair


def _component_local_anchor(
    grid: NavigationGrid, component: tuple[GridNode, ...]
) -> GridNode:
    return min(
        component,
        key=lambda node: (
            -float(grid.normals[node][2]),
            -float(grid.clearance[node]),
            node,
        ),
    )


def _build_reservation(
    grid: NavigationGrid,
    graph: nx.Graph,
    *,
    component_id: int,
    component: tuple[GridNode, ...],
    start: GridNode | None,
    endpoints: tuple[GridNode, GridNode] | None = None,
) -> NavigationReservation:
    route_start, route_goal = (
        _farthest_pair(graph, component, start=start)
        if endpoints is None
        else endpoints
    )
    if route_start not in graph or route_goal not in graph:
        raise nx.NodeNotFound("reservation endpoints must belong to the graph")
    if start is not None and route_start != start:
        raise ValueError("an explicit start must be the first reservation endpoint")
    route_nodes = tuple(
        astar_path(grid, route_start, route_goal, graph=graph)
        if route_start != route_goal
        else [route_start]
    )
    route_xyz_array = smooth_path(grid, route_nodes, graph=graph)
    if not validate_world_path(grid, route_xyz_array, graph=graph):
        raise nx.NetworkXNoPath("reserved route left the collision-free corridor")

    route_xyz = tuple(
        tuple(float(value) for value in point) for point in route_xyz_array
    )
    local_anchor = _component_local_anchor(grid, component)
    anchor_xyz = tuple(float(value) for value in node_to_world(grid, local_anchor))
    minimum_headroom = _minimum_world_path_headroom(grid, route_xyz_array)
    return NavigationReservation(
        component_id=component_id,
        component=component,
        route_nodes=route_nodes,
        route_xyz=route_xyz,
        usable_distance=_horizontal_polyline_length(route_xyz_array),
        local_anchor=local_anchor,
        local_anchor_xyz=anchor_xyz,
        local_clearance=float(grid.clearance[local_anchor]),
        minimum_route_headroom=minimum_headroom,
    )


def _complete_reservation_for_distance(
    grid: NavigationGrid,
    graph: nx.Graph,
    *,
    component_id: int,
    component: tuple[GridNode, ...],
    start: GridNode | None,
    required_distance: float,
) -> NavigationReservation | None:
    """Find a qualifying direct route without making the common case quadratic.

    The bounded sweep is tried first. If smoothing leaves that route too short,
    all remaining shortest-path endpoint pairs are examined deterministically.
    The exhaustive branch is reached only when the scalable sweep cannot prove
    capacity, so large open terrain keeps its fast path while route rejection is
    still complete.
    """

    seen_pairs: set[tuple[GridNode, GridNode]] = set()

    def evaluate(
        route_start: GridNode, route_goal: GridNode
    ) -> NavigationReservation | None:
        pair = (route_start, route_goal)
        identity = tuple(sorted(pair))
        if identity in seen_pairs:
            return None
        seen_pairs.add(identity)
        try:
            reservation = _build_reservation(
                grid,
                graph,
                component_id=component_id,
                component=component,
                start=start,
                endpoints=pair,
            )
        except (nx.NetworkXNoPath, ValueError):
            return None
        if reservation.usable_distance + 1e-12 >= required_distance:
            return reservation
        return None

    try:
        heuristic_start, heuristic_goal = _farthest_pair(graph, component, start=start)
    except nx.NetworkXNoPath:
        return None
    reservation = evaluate(heuristic_start, heuristic_goal)
    if reservation is not None:
        return reservation

    subgraph = graph.subgraph(component)
    sources = (start,) if start is not None else component
    for source in sources:
        distances = nx.single_source_dijkstra_path_length(
            subgraph,
            source,
            weight="horizontal_distance",
        )
        candidates = sorted(
            (
                (float(distance), target)
                for target, distance in distances.items()
                if target != source and float(distance) + 1e-12 >= required_distance
            ),
            key=lambda item: (-item[0], item[1]),
        )
        for _distance, target in candidates:
            reservation = evaluate(source, target)
            if reservation is not None:
                return reservation
    return None


def _seeded_reservation_rank(seed: int, reservation: NavigationReservation) -> bytes:
    identity = {
        "component": reservation.component,
        "route_endpoints": (
            reservation.route_nodes[0],
            reservation.route_nodes[-1],
        ),
        "seed": seed,
    }
    payload = json.dumps(identity, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).digest()


def reserve_route_for_distance(
    grid: NavigationGrid,
    required_distance: float,
    *,
    start: Sequence[int] | None = None,
    seed: int = 0,
    graph: nx.Graph | None = None,
) -> NavigationReservation:
    """Reserve one direct A* route with at least ``required_distance`` capacity.

    Every connected component is evaluated deterministically. Components that
    cannot provide the requested post-smoothing horizontal distance are removed
    before the remaining valid reservations are ranked by a stable seeded hash.
    Supplying ``start`` restricts reservation to that node's component and keeps
    it as the route's first endpoint.
    """

    if not np.isfinite(required_distance) or required_distance < 0:
        raise ValueError("required_distance must be finite and non-negative")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    graph = _navigation_graph(grid) if graph is None else graph
    if graph.number_of_nodes() == 0:
        raise nx.NetworkXNoPath("navigation grid has no walkable nodes")

    all_components = _connected_components(graph)
    components = all_components
    start_node = None if start is None else _coerce_node(start)
    if start_node is not None:
        if start_node not in graph:
            raise nx.NodeNotFound(f"start node {start_node} is not walkable")
        components = [component for component in components if start_node in component]

    valid: list[NavigationReservation] = []
    for component_id, component in enumerate(all_components):
        if component not in components:
            continue
        reservation = _complete_reservation_for_distance(
            grid,
            graph,
            component_id=component_id,
            component=component,
            start=start_node,
            required_distance=required_distance,
        )
        if reservation is not None:
            valid.append(reservation)

    if not valid:
        qualifier = " from the requested start" if start_node is not None else ""
        raise nx.NetworkXNoPath(
            f"no direct route{qualifier} has {required_distance:g} units of capacity"
        )
    return min(
        valid, key=lambda reservation: _seeded_reservation_rank(seed, reservation)
    )


def _seeded_node_order(
    nodes: Sequence[GridNode], seed: int, label: object
) -> list[GridNode]:
    return sorted(
        nodes,
        key=lambda node: hashlib.sha256(
            repr((seed, label, node)).encode("utf-8")
        ).digest(),
    )


def _minimum_world_path_clearance(grid: NavigationGrid, points: np.ndarray) -> float:
    minimum = np.inf
    for start, end in zip(points, points[1:]):
        cells = np.max(np.abs(end[:2] - start[:2])) / grid.config.cell_size
        sample_count = max(1, int(np.ceil(cells * 4)))
        for fraction in np.linspace(0.0, 1.0, sample_count, endpoint=False):
            candidates = _candidate_layers_for_point(
                grid, start + fraction * (end - start)
            )
            if not candidates:
                raise ValueError("route left the walkable surface")
            minimum = min(minimum, float(grid.clearance[candidates[0]]))
    final = _candidate_layers_for_point(grid, points[-1])
    if not final:
        raise ValueError("route endpoint left the walkable surface")
    return min(minimum, float(grid.clearance[final[0]]))


def _smooth_clearance_preserving_leg(
    grid: NavigationGrid,
    leg: Sequence[GridNode],
    *,
    graph: nx.Graph,
) -> np.ndarray:
    smoothed = smooth_path(grid, leg, graph=graph)
    discrete_clearance = min(float(grid.clearance[node]) for node in leg)
    if (
        not validate_world_path(grid, smoothed, graph=graph)
        or _minimum_world_path_clearance(grid, smoothed) + 1e-12 < discrete_clearance
    ):
        raise ValueError("smoothed route leg reduced route clearance")
    return smoothed


def reserve_multiturn_route_for_distance(
    grid: NavigationGrid,
    required_distance: float,
    *,
    start: Sequence[int] | None = None,
    seed: int = 0,
    graph: nx.Graph | None = None,
    minimum_anchor_clearance: float | None = None,
    minimum_turn_degrees: float = 30.0,
    maximum_turn_degrees: float = 150.0,
) -> NavigationReservation:
    """Reserve three seeded high-clearance A* legs with two meaningful turns."""

    if not np.isfinite(required_distance) or required_distance <= 0:
        raise ValueError("required_distance must be finite and positive")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    if not 0.0 < minimum_turn_degrees < maximum_turn_degrees < 180.0:
        raise ValueError("turn limits must satisfy 0 < minimum < maximum < 180")
    if minimum_anchor_clearance is not None and (
        not np.isfinite(minimum_anchor_clearance) or minimum_anchor_clearance < 0.0
    ):
        raise ValueError("minimum_anchor_clearance must be finite and nonnegative")

    graph = _navigation_graph(grid) if graph is None else graph
    start_node = None if start is None else _coerce_node(start)
    if start_node is not None and start_node not in graph:
        raise nx.NodeNotFound(f"start node {start_node} is not walkable")

    components = list(enumerate(_connected_components(graph)))
    if start_node is not None:
        components = [item for item in components if start_node in item[1]]
    components.sort(
        key=lambda item: hashlib.sha256(
            repr((seed, "component", item[0], item[1][0])).encode("utf-8")
        ).digest()
    )

    target_leg = required_distance * 1.1 / 3.0
    minimum_leg = max(grid.config.cell_size, target_leg * 0.65)
    maximum_leg = max(grid.config.cell_size * 1.05, required_distance * 0.49)
    minimum_turn = np.deg2rad(minimum_turn_degrees)
    maximum_turn = np.deg2rad(maximum_turn_degrees)

    for component_id, component in components:
        ranked = sorted(component, key=lambda node: (-float(grid.clearance[node]), node))
        high_clearance = (
            tuple(ranked[: (len(ranked) + 1) // 2])
            if minimum_anchor_clearance is None
            else tuple(
                node
                for node in ranked
                if float(grid.clearance[node]) >= minimum_anchor_clearance
            )
        )
        if len(high_clearance) < 4:
            continue
        if start_node is not None and start_node not in high_clearance:
            continue

        ordered = _seeded_node_order(high_clearance, seed, component_id)
        anchors = [start_node if start_node is not None else ordered[0]]
        used = {anchors[0]}
        node_legs: list[tuple[GridNode, ...]] = []
        world_legs: list[np.ndarray] = []
        route_distance = 0.0

        for leg_index in range(3):
            current = anchors[-1]
            current_xy = node_to_world(grid, current)[:2]
            candidates = []
            for candidate in ordered:
                if candidate in used:
                    continue
                distance = float(
                    np.linalg.norm(node_to_world(grid, candidate)[:2] - current_xy)
                )
                if not minimum_leg <= distance <= maximum_leg:
                    continue
                if len(anchors) >= 2:
                    angle = turn_angle(grid, anchors[-2], current, candidate)
                    if not minimum_turn < angle < maximum_turn:
                        continue
                candidates.append((abs(distance - target_leg), candidate))
            candidates.sort(key=lambda item: item[0])

            available = graph.subgraph(
                [node for node in component if node == current or node not in used]
            )
            selected = None
            for _, candidate in candidates:
                try:
                    leg = tuple(astar_path(grid, current, candidate, graph=available))
                    leg_distance = _horizontal_polyline_length(
                        nodes_to_world(grid, leg)
                    )
                    if not minimum_leg <= leg_distance <= maximum_leg:
                        continue
                    smoothed = _smooth_clearance_preserving_leg(grid, leg, graph=graph)
                except (nx.NetworkXNoPath, ValueError):
                    continue
                smoothed_distance = _horizontal_polyline_length(smoothed)
                if (
                    leg_index < 2
                    and route_distance + smoothed_distance >= required_distance
                ):
                    continue
                selected = candidate, leg, smoothed, smoothed_distance
                break

            if selected is None:
                break
            candidate, leg, smoothed, smoothed_distance = selected
            anchors.append(candidate)
            node_legs.append(leg)
            world_legs.append(smoothed)
            used.update(leg[1:])
            route_distance += smoothed_distance

        if len(node_legs) != 3 or route_distance + 1e-12 < required_distance:
            continue

        route_nodes = tuple(
            node
            for index, leg in enumerate(node_legs)
            for node in (leg if index == 0 else leg[1:])
        )
        route_xyz_array = np.concatenate(
            [leg if index == 0 else leg[1:] for index, leg in enumerate(world_legs)],
            axis=0,
        )
        local_anchor = _component_local_anchor(grid, component)
        return NavigationReservation(
            component_id=component_id,
            component=component,
            route_nodes=route_nodes,
            route_xyz=tuple(
                tuple(float(value) for value in point) for point in route_xyz_array
            ),
            usable_distance=route_distance,
            local_anchor=local_anchor,
            local_anchor_xyz=tuple(
                float(value) for value in node_to_world(grid, local_anchor)
            ),
            local_clearance=float(grid.clearance[local_anchor]),
            minimum_route_headroom=_minimum_world_path_headroom(grid, route_xyz_array),
            route_anchors=tuple(anchors),
        )

    qualifier = " from the requested start" if start_node is not None else ""
    raise nx.NetworkXNoPath(
        f"no high-clearance multi-turn route{qualifier} has "
        f"{required_distance:g} units of capacity"
    )


def navigation_reservations(
    grid: NavigationGrid,
    *,
    graph: nx.Graph | None = None,
) -> tuple[NavigationReservation, ...]:
    """Return every deterministic direct-route reservation in stable order."""

    graph = _navigation_graph(grid) if graph is None else graph
    if graph.number_of_nodes() == 0:
        return ()
    reservations: list[NavigationReservation] = []
    for component_id, component in enumerate(_connected_components(graph)):
        try:
            reservations.append(
                _build_reservation(
                    grid,
                    graph,
                    component_id=component_id,
                    component=component,
                    start=None,
                )
            )
        except (nx.NetworkXNoPath, ValueError):
            continue
    return tuple(reservations)


def generate_route_for_distance(
    grid: NavigationGrid,
    required_distance: float,
    *,
    start: Sequence[int] | None = None,
    seed: int = 0,
    graph: nx.Graph | None = None,
) -> list[GridNode]:
    """Return the nodes from a deterministic direct route reservation."""

    reservation = reserve_route_for_distance(
        grid,
        required_distance,
        start=start,
        seed=seed,
        graph=graph,
    )
    return list(reservation.route_nodes)


generate_route = generate_route_for_distance
