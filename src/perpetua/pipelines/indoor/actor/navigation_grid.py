"""Pure array-based 2.5D navigation primitives.

Grid nodes are represented as ``(layer, row, column)`` tuples.  Each layer is a
sampled height field; edges may connect different layers in adjacent cells when
the height and slope limits permit it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Hashable, Iterator, Sequence

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt

GridNode = tuple[int, int, int]


@dataclass(frozen=True)
class NavigationConfig:
    """Physical limits and path-cost weights for a navigation grid."""

    cell_size: float = 0.25
    origin: tuple[float, float] = (0.0, 0.0)
    max_slope_degrees: float = 35.0
    max_step_height: float = 0.35
    minimum_headroom: float = 1.8
    agent_radius: float = 0.0
    allowed_semantics: tuple[Hashable, ...] | None = None
    blocked_semantics: tuple[Hashable, ...] = ()
    clearance_weight: float = 0.0
    slope_weight: float = 0.0
    turn_weight: float = 0.0
    allow_corner_cutting: bool = False
    surface_tolerance: float | None = None
    smoothing_iterations: int = 2
    smoothing_weight: float = 0.25

    def __post_init__(self) -> None:
        if not np.isfinite(self.cell_size) or self.cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        if len(self.origin) != 2 or not np.all(np.isfinite(self.origin)):
            raise ValueError("origin must contain two finite coordinates")
        if not 0 <= self.max_slope_degrees < 90:
            raise ValueError("max_slope_degrees must be in [0, 90)")
        for name in (
            "max_step_height",
            "minimum_headroom",
            "agent_radius",
            "clearance_weight",
            "slope_weight",
            "turn_weight",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.surface_tolerance is not None and (
            not np.isfinite(self.surface_tolerance) or self.surface_tolerance < 0
        ):
            raise ValueError("surface_tolerance must be finite and non-negative")
        if self.smoothing_iterations < 0:
            raise ValueError("smoothing_iterations must be non-negative")
        if not 0 < self.smoothing_weight < 0.5:
            raise ValueError("smoothing_weight must be between 0 and 0.5")
        if self.allowed_semantics is not None:
            object.__setattr__(self, "allowed_semantics", tuple(self.allowed_semantics))
        object.__setattr__(self, "blocked_semantics", tuple(self.blocked_semantics))

    @property
    def max_slope_radians(self) -> float:
        return float(np.deg2rad(self.max_slope_degrees))

    @property
    def path_surface_tolerance(self) -> float:
        if self.surface_tolerance is not None:
            return self.surface_tolerance
        slope_rise = self.cell_size * np.tan(self.max_slope_radians)
        return float(max(self.max_step_height, slope_rise))


def _layer_array(
    value: np.ndarray | None,
    shape: tuple[int, int, int],
    *,
    name: str,
    dtype: np.dtype | type | None = None,
    fill_value: object | None = None,
) -> np.ndarray:
    if value is None:
        if dtype is None:
            dtype = object
        return np.full(shape, fill_value, dtype=dtype)

    array = np.asarray(value, dtype=dtype)
    if array.shape == shape[1:]:
        array = np.broadcast_to(array, shape)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape} or {shape[1:]}")
    return np.array(array, copy=True)


@dataclass(frozen=True)
class NavigationSamples:
    """Multilayer sampled surface data used to construct a navigation grid."""

    heights: np.ndarray
    normals: np.ndarray
    semantics: np.ndarray | None = None
    headroom: np.ndarray | None = None
    blocked: np.ndarray | None = None

    def __post_init__(self) -> None:
        heights = np.asarray(self.heights, dtype=float)
        if heights.ndim == 2:
            heights = heights[np.newaxis, ...]
        if heights.ndim != 3 or heights.shape[1] == 0 or heights.shape[2] == 0:
            raise ValueError(
                "heights must have shape (rows, cols) or (layers, rows, cols)"
            )

        normals = np.asarray(self.normals, dtype=float)
        if normals.shape == heights.shape[1:] + (3,):
            normals = np.broadcast_to(normals, heights.shape + (3,))
        if normals.shape != heights.shape + (3,):
            raise ValueError(
                "normals must have shape heights.shape + (3,), with an optional "
                "shared 2D layer"
            )

        object.__setattr__(self, "heights", np.array(heights, copy=True))
        object.__setattr__(self, "normals", np.array(normals, copy=True))
        object.__setattr__(
            self,
            "semantics",
            _layer_array(
                self.semantics,
                heights.shape,
                name="semantics",
                fill_value=None,
            ),
        )
        object.__setattr__(
            self,
            "headroom",
            _layer_array(
                self.headroom,
                heights.shape,
                name="headroom",
                dtype=float,
                fill_value=np.inf,
            ),
        )
        object.__setattr__(
            self,
            "blocked",
            _layer_array(
                self.blocked,
                heights.shape,
                name="blocked",
                dtype=bool,
                fill_value=False,
            ),
        )


@dataclass
class NavigationGrid:
    """Derived multilayer navigation fields and their sampling configuration."""

    samples: NavigationSamples
    config: NavigationConfig
    base_walkable: np.ndarray
    walkable: np.ndarray
    clearance: np.ndarray
    components: np.ndarray = field(repr=False)
    _graph: nx.Graph | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _graph_key: bytes | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def heights(self) -> np.ndarray:
        return self.samples.heights

    @property
    def normals(self) -> np.ndarray:
        return self.samples.normals

    @property
    def semantics(self) -> np.ndarray:
        return self.samples.semantics

    @property
    def headroom(self) -> np.ndarray:
        return self.samples.headroom

    @property
    def blocked(self) -> np.ndarray:
        return self.samples.blocked

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.heights.shape

    @property
    def num_layers(self) -> int:
        return self.shape[0]

    def clear_graph_cache(self) -> None:
        """Rebuild graph connectivity after intentional mutation of grid arrays."""

        self._graph = None
        self._graph_key = None
        graph = _navigation_graph(self)
        self.components = label_connected_components(self, graph=graph)

    @classmethod
    def from_samples(
        cls,
        heights: np.ndarray,
        normals: np.ndarray,
        *,
        semantics: np.ndarray | None = None,
        headroom: np.ndarray | None = None,
        blocked: np.ndarray | None = None,
        config: NavigationConfig | None = None,
    ) -> NavigationGrid:
        return build_navigation_grid(
            heights,
            normals,
            semantics=semantics,
            headroom=headroom,
            blocked=blocked,
            config=config,
        )


def compute_walkability(
    samples: NavigationSamples, config: NavigationConfig | None = None
) -> np.ndarray:
    """Classify sampled surfaces before obstacle-radius inflation."""

    config = NavigationConfig() if config is None else config
    normal_length = np.linalg.norm(samples.normals, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        upward_component = samples.normals[..., 2] / normal_length

    walkable = np.isfinite(samples.heights)
    walkable &= np.isfinite(upward_component)
    walkable &= upward_component >= np.cos(config.max_slope_radians)
    walkable &= samples.headroom >= config.minimum_headroom
    walkable &= ~samples.blocked

    if config.allowed_semantics is not None:
        walkable &= np.isin(samples.semantics, config.allowed_semantics)
    if config.blocked_semantics:
        walkable &= ~np.isin(samples.semantics, config.blocked_semantics)
    return walkable


def euclidean_clearance(walkable: np.ndarray, cell_size: float = 1.0) -> np.ndarray:
    """Return per-layer Euclidean distance from each cell to the nearest obstacle face.

    The transform measures to the nearest blocked sample centre, but a blocked sample
    only says the obstacle covers that centre; its face may lie up to a full cell
    nearer. Half a cell places the face midway between the last free and first blocked
    sample, so clearance stops overstating the space an actor actually has.
    """

    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be finite and positive")
    mask = np.asarray(walkable, dtype=bool)
    squeeze = mask.ndim == 2
    if squeeze:
        mask = mask[np.newaxis, ...]
    if mask.ndim != 3:
        raise ValueError("walkable must be a 2D or 3D array")

    clearance = np.empty(mask.shape, dtype=float)
    for layer in range(mask.shape[0]):
        if not np.any(mask[layer]):
            clearance[layer].fill(0.0)
        else:
            padded = np.pad(mask[layer], 1, constant_values=False)
            sampled = distance_transform_edt(
                padded, sampling=(cell_size, cell_size)
            )[1:-1, 1:-1]
            clearance[layer] = np.maximum(sampled - 0.5 * cell_size, 0.0)
    return clearance[0] if squeeze else clearance


def inflate_obstacles(
    walkable: np.ndarray, radius: float, cell_size: float = 1.0
) -> np.ndarray:
    """Inflate non-walkable cells by ``radius`` using an exact Euclidean EDT."""

    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative")
    mask = np.asarray(walkable, dtype=bool)
    clearance = euclidean_clearance(mask, cell_size)
    return mask & (clearance > radius)


def build_navigation_grid(
    heights: np.ndarray | NavigationSamples,
    normals: np.ndarray | None = None,
    *,
    semantics: np.ndarray | None = None,
    headroom: np.ndarray | None = None,
    blocked: np.ndarray | None = None,
    clearance: np.ndarray | None = None,
    config: NavigationConfig | None = None,
) -> NavigationGrid:
    """Construct all walkability, clearance, and connectivity fields.

    ``clearance`` may provide an exact geometric field for sampled surfaces. When it is
    absent, clearance is derived from the sampled walkability mask as before.
    """

    config = NavigationConfig() if config is None else config
    if isinstance(heights, NavigationSamples):
        if any(value is not None for value in (normals, semantics, headroom, blocked)):
            raise ValueError("array arguments cannot accompany NavigationSamples")
        samples = heights
    else:
        if normals is None:
            raise ValueError("normals are required")
        samples = NavigationSamples(
            heights=heights,
            normals=normals,
            semantics=semantics,
            headroom=headroom,
            blocked=blocked,
        )

    base_walkable = compute_walkability(samples, config)
    if clearance is None:
        clearance_field = euclidean_clearance(base_walkable, config.cell_size)
    else:
        clearance_field = np.asarray(clearance, dtype=float)
        if clearance_field.shape == samples.heights.shape[1:]:
            clearance_field = np.broadcast_to(
                clearance_field, samples.heights.shape
            ).copy()
        if clearance_field.shape != samples.heights.shape:
            raise ValueError("clearance must match the navigation sample shape")
        if not np.all(np.isfinite(clearance_field)) or np.any(clearance_field < 0.0):
            raise ValueError("clearance must contain finite non-negative values")
        clearance_field = np.array(clearance_field, copy=True)
    walkable = base_walkable & (clearance_field > config.agent_radius)
    grid = NavigationGrid(
        samples=samples,
        config=config,
        base_walkable=base_walkable,
        walkable=walkable,
        clearance=clearance_field,
        components=np.full(samples.heights.shape, -1, dtype=np.int32),
    )
    graph = _navigation_graph(grid)
    grid.components = label_connected_components(grid, graph=graph)
    return grid


def _coerce_node(node: Sequence[int]) -> GridNode:
    if len(node) != 3:
        raise ValueError("grid nodes must contain (layer, row, column)")
    values = tuple(int(value) for value in node)
    if any(original != converted for original, converted in zip(node, values)):
        raise ValueError("grid node indices must be integers")
    return values


def node_is_walkable(grid: NavigationGrid, node: Sequence[int]) -> bool:
    layer, row, col = _coerce_node(node)
    layers, rows, cols = grid.shape
    return (
        0 <= layer < layers
        and 0 <= row < rows
        and 0 <= col < cols
        and bool(grid.walkable[layer, row, col])
    )


def iter_walkable_nodes(grid: NavigationGrid) -> Iterator[GridNode]:
    for layer, row, col in np.argwhere(grid.walkable):
        yield int(layer), int(row), int(col)


def node_to_world(grid: NavigationGrid, node: Sequence[int]) -> np.ndarray:
    layer, row, col = _coerce_node(node)
    if not node_is_walkable(grid, (layer, row, col)):
        raise ValueError(f"node {(layer, row, col)} is not walkable")
    x = grid.config.origin[0] + col * grid.config.cell_size
    y = grid.config.origin[1] + row * grid.config.cell_size
    return np.array([x, y, grid.heights[layer, row, col]], dtype=float)


def nodes_to_world(grid: NavigationGrid, path: Sequence[Sequence[int]]) -> np.ndarray:
    if not path:
        return np.empty((0, 3), dtype=float)
    return np.stack([node_to_world(grid, node) for node in path])


def world_to_cell(grid: NavigationGrid, point: Sequence[float]) -> tuple[int, int]:
    if len(point) < 2:
        raise ValueError("world points must contain at least x and y")
    col = int(
        np.floor((point[0] - grid.config.origin[0]) / grid.config.cell_size + 0.5)
    )
    row = int(
        np.floor((point[1] - grid.config.origin[1]) / grid.config.cell_size + 0.5)
    )
    return row, col


def _height_transition_is_valid(
    grid: NavigationGrid, first: GridNode, second: GridNode
) -> bool:
    dz = abs(float(grid.heights[second] - grid.heights[first]))
    if dz > grid.config.max_step_height + 1e-12:
        return False
    row_delta = second[1] - first[1]
    col_delta = second[2] - first[2]
    horizontal = grid.config.cell_size * np.hypot(row_delta, col_delta)
    slope = np.arctan2(dz, horizontal)
    return bool(slope <= grid.config.max_slope_radians + 1e-12)


def _diagonal_sides_are_clear(
    grid: NavigationGrid, first: GridNode, second: GridNode
) -> bool:
    if grid.config.allow_corner_cutting:
        return True
    if first[1] == second[1] or first[2] == second[2]:
        return True

    for row, col in ((first[1], second[2]), (second[1], first[2])):
        side_is_clear = False
        for layer in range(grid.num_layers):
            side = (layer, row, col)
            if (
                node_is_walkable(grid, side)
                and _height_transition_is_valid(grid, first, side)
                and _height_transition_is_valid(grid, side, second)
            ):
                side_is_clear = True
                break
        if not side_is_clear:
            return False
    return True


def iter_neighbors(grid: NavigationGrid, node: Sequence[int]) -> Iterator[GridNode]:
    """Yield traversable 8-neighbors in deterministic order."""

    current = _coerce_node(node)
    if not node_is_walkable(grid, current):
        return
    _, row, col = current
    rows, cols = grid.shape[1:]
    for row_delta, col_delta in (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ):
        neighbor_row = row + row_delta
        neighbor_col = col + col_delta
        if not (0 <= neighbor_row < rows and 0 <= neighbor_col < cols):
            continue
        for layer in range(grid.num_layers):
            neighbor = (layer, neighbor_row, neighbor_col)
            if not node_is_walkable(grid, neighbor):
                continue
            if not _height_transition_is_valid(grid, current, neighbor):
                continue
            if not _diagonal_sides_are_clear(grid, current, neighbor):
                continue
            yield neighbor


def edge_traversal_cost(
    grid: NavigationGrid, first: Sequence[int], second: Sequence[int]
) -> float:
    """Return distance plus configured clearance and slope penalties."""

    first_node = _coerce_node(first)
    second_node = _coerce_node(second)
    first_point = node_to_world(grid, first_node)
    second_point = node_to_world(grid, second_node)
    distance = float(np.linalg.norm(second_point - first_point))
    horizontal = float(np.linalg.norm(second_point[:2] - first_point[:2]))
    slope = float(np.arctan2(abs(second_point[2] - first_point[2]), horizontal))

    slope_scale = max(grid.config.max_slope_radians, np.finfo(float).eps)
    slope_penalty = grid.config.slope_weight * distance * slope / slope_scale
    clearance = min(grid.clearance[first_node], grid.clearance[second_node])
    clearance_penalty = 0.0
    if np.isfinite(clearance):
        clearance_penalty = (
            grid.config.clearance_weight
            * distance
            / max(float(clearance), np.finfo(float).eps)
        )
    return distance + slope_penalty + clearance_penalty


def turn_angle(
    grid: NavigationGrid,
    previous: Sequence[int],
    current: Sequence[int],
    following: Sequence[int],
) -> float:
    incoming = node_to_world(grid, current)[:2] - node_to_world(grid, previous)[:2]
    outgoing = node_to_world(grid, following)[:2] - node_to_world(grid, current)[:2]
    denominator = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
    if denominator == 0:
        return 0.0
    cosine = np.clip(np.dot(incoming, outgoing) / denominator, -1.0, 1.0)
    return float(np.arccos(cosine))


def _build_navigation_graph_uncached(grid: NavigationGrid) -> nx.Graph:
    """Construct the deterministic weighted graph backing one grid."""

    graph = nx.Graph()
    nodes = list(iter_walkable_nodes(grid))
    graph.add_nodes_from(nodes)
    for node in nodes:
        for neighbor in iter_neighbors(grid, node):
            if neighbor <= node:
                continue
            first_point = node_to_world(grid, node)
            second_point = node_to_world(grid, neighbor)
            horizontal = float(np.linalg.norm(second_point[:2] - first_point[:2]))
            graph.add_edge(
                node,
                neighbor,
                weight=edge_traversal_cost(grid, node, neighbor),
                distance=float(np.linalg.norm(second_point - first_point)),
                horizontal_distance=float(
                    np.linalg.norm(second_point[:2] - first_point[:2])
                ),
                slope=float(
                    np.arctan2(abs(second_point[2] - first_point[2]), horizontal)
                ),
                clearance=float(min(grid.clearance[node], grid.clearance[neighbor])),
            )
    return graph


def _navigation_graph_key(grid: NavigationGrid) -> bytes:
    """Fingerprint every mutable field that affects graph nodes or edge costs."""

    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr(grid.config).encode("utf-8"))
    for array in (grid.walkable, grid.heights, grid.clearance):
        contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(repr(contiguous.shape).encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.digest()


def _component_labels(grid: NavigationGrid, graph: nx.Graph) -> np.ndarray:
    labels = np.full(grid.shape, -1, dtype=np.int32)
    components = [sorted(component) for component in nx.connected_components(graph)]
    components.sort(key=lambda component: component[0])
    for label, component in enumerate(components):
        for node in component:
            labels[node] = label
    return labels


def _navigation_graph(grid: NavigationGrid) -> nx.Graph:
    key = _navigation_graph_key(grid)
    graph = grid._graph
    if graph is None or grid._graph_key != key:
        graph = _build_navigation_graph_uncached(grid)
        grid._graph = graph
        grid._graph_key = key
        grid.components = _component_labels(grid, graph)
    return graph


def build_navigation_graph(grid: NavigationGrid) -> nx.Graph:
    """Return an independent copy of the grid's cached deterministic graph."""

    return _navigation_graph(grid).copy(as_view=False)


def label_connected_components(
    grid: NavigationGrid,
    *,
    graph: nx.Graph | None = None,
) -> np.ndarray:
    """Label graph-connected walkable regions, leaving blocked cells at -1."""

    graph = _navigation_graph(grid) if graph is None else graph
    return _component_labels(grid, graph)


def _heuristic(grid: NavigationGrid, first: GridNode, second: GridNode) -> float:
    return float(
        np.linalg.norm(node_to_world(grid, second) - node_to_world(grid, first))
    )


def _astar_with_turn_cost(
    grid: NavigationGrid,
    graph: nx.Graph,
    start: GridNode,
    goal: GridNode,
    previous: GridNode | None = None,
) -> list[GridNode]:
    source_state: tuple[GridNode | None, GridNode | None] = (previous, start)
    sink_state: tuple[GridNode | None, GridNode | None] = (goal, None)
    state_graph = nx.DiGraph()

    if previous is None:
        for neighbor in graph.neighbors(start):
            state_graph.add_edge(
                source_state,
                (start, neighbor),
                weight=graph[start][neighbor]["weight"],
            )

    for previous in graph.nodes:
        for current in graph.neighbors(previous):
            state = (previous, current)
            if current == goal:
                state_graph.add_edge(state, sink_state, weight=0.0)
            for following in graph.neighbors(current):
                angle_penalty = (
                    grid.config.turn_weight
                    * turn_angle(grid, previous, current, following)
                    / np.pi
                )
                state_graph.add_edge(
                    state,
                    (current, following),
                    weight=graph[current][following]["weight"] + angle_penalty,
                )

    def state_heuristic(
        state: tuple[GridNode | None, GridNode | None],
        _target: tuple[GridNode | None, GridNode | None],
    ) -> float:
        if state == sink_state:
            return 0.0
        current = state[1]
        if current is None:
            return 0.0
        return _heuristic(grid, current, goal)

    states = nx.astar_path(
        state_graph,
        source_state,
        sink_state,
        heuristic=state_heuristic,
        weight="weight",
    )
    path = [start]
    path.extend(state[1] for state in states[1:-1] if state[1] is not None)
    return path


def astar_path(
    grid: NavigationGrid,
    start: Sequence[int],
    goal: Sequence[int],
    *,
    graph: nx.Graph | None = None,
    previous: Sequence[int] | None = None,
) -> list[GridNode]:
    """Find a costed 8-neighbor path between two multilayer grid nodes."""

    start_node = _coerce_node(start)
    goal_node = _coerce_node(goal)
    previous_node = None if previous is None else _coerce_node(previous)
    graph = _navigation_graph(grid) if graph is None else graph
    if start_node not in graph:
        raise nx.NodeNotFound(f"start node {start_node} is not walkable")
    if goal_node not in graph:
        raise nx.NodeNotFound(f"goal node {goal_node} is not walkable")
    if start_node == goal_node:
        return [start_node]
    if previous_node is not None and not graph.has_edge(previous_node, start_node):
        raise ValueError("previous must be a traversable neighbor of start")
    if grid.config.turn_weight > 0:
        return _astar_with_turn_cost(
            grid,
            graph,
            start_node,
            goal_node,
            previous=previous_node,
        )
    return nx.astar_path(
        graph,
        start_node,
        goal_node,
        heuristic=lambda first, second: _heuristic(grid, first, second),
        weight="weight",
    )


find_path = astar_path
