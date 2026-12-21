# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Pure BVH sampling for layered actor-navigation grids."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Hashable, Sequence

import numpy as np

from .navigation import (
    NavigationConfig,
    NavigationGrid,
    NavigationSamples,
    build_navigation_grid,
)

ObstacleProbe = Callable[[np.ndarray, np.ndarray], bool]
ObstacleNamesProbe = Callable[[np.ndarray, np.ndarray], frozenset[str]]
FaceClassifier = Callable[[int], tuple[Hashable, bool]]


@dataclass(frozen=True)
class SamplingBounds:
    """Axis-aligned region sampled by downward rays."""

    minimum: np.ndarray
    maximum: np.ndarray

    def __post_init__(self) -> None:
        minimum = np.asarray(self.minimum, dtype=float)
        maximum = np.asarray(self.maximum, dtype=float)
        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("sampling bounds must contain two 3D points")
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("sampling bounds must be finite")
        if np.any(maximum <= minimum):
            raise ValueError("sampling bounds maximum must exceed minimum")
        object.__setattr__(self, "minimum", minimum.copy())
        object.__setattr__(self, "maximum", maximum.copy())


@dataclass(frozen=True)
class SurfaceHit:
    location: np.ndarray
    normal: np.ndarray
    face_index: int
    semantic: Hashable = "surface"
    blocked: bool = False

    def __post_init__(self) -> None:
        location = np.asarray(self.location, dtype=float)
        normal = np.asarray(self.normal, dtype=float)
        if location.shape != (3,) or normal.shape != (3,):
            raise ValueError("surface hits require 3D locations and normals")
        if not np.all(np.isfinite(location)) or not np.all(np.isfinite(normal)):
            raise ValueError("surface hits must be finite")
        if np.linalg.norm(normal) == 0.0:
            raise ValueError("surface-hit normals must be nonzero")
        object.__setattr__(self, "location", location.copy())
        object.__setattr__(self, "normal", normal.copy())
        object.__setattr__(self, "face_index", int(self.face_index))


@dataclass(frozen=True)
class NavigationBuild:
    bounds: SamplingBounds
    samples: NavigationSamples
    grid: NavigationGrid
    environment_manager: Any | None = None
    support_height: Callable[[float, float, float], float] | None = None
    support_manager: Any | None = None
    obstacle_probe: ObstacleProbe | None = None
    obstacle_names_probe: ObstacleNamesProbe | None = None


def _sample_axis(lower: float, upper: float, step: float) -> np.ndarray:
    count = int(np.floor((upper - lower) / step + 1e-12)) + 1
    return lower + np.arange(count, dtype=float) * step


def _bvh_column_hits(
    bvh: Any,
    x: float,
    y: float,
    bounds: SamplingBounds,
    *,
    max_hits: int,
    ray_epsilon: float,
    face_classifier: FaceClassifier,
    vector_factory: Callable[[Sequence[float]], Any],
) -> list[SurfaceHit]:
    origin = np.array((x, y, bounds.maximum[2]), dtype=float)
    direction = np.array((0.0, 0.0, -1.0), dtype=float)
    hits: list[SurfaceHit] = []
    for _ in range(max_hits):
        distance = float(origin[2] - bounds.minimum[2])
        if distance <= 0.0:
            break
        location, normal, face_index, _distance = bvh.ray_cast(
            vector_factory(origin),
            vector_factory(direction),
            distance,
        )
        if location is None or face_index is None:
            break
        location_array = np.asarray(location, dtype=float)
        if location_array[2] < bounds.minimum[2] - ray_epsilon:
            break
        semantic, blocked = face_classifier(int(face_index))
        hits.append(
            SurfaceHit(
                location=location_array,
                normal=np.asarray(normal, dtype=float),
                face_index=int(face_index),
                semantic=semantic,
                blocked=blocked,
            )
        )
        origin[2] = location_array[2] - ray_epsilon
    return hits


def _columns_to_samples(
    columns: Sequence[Sequence[Sequence[SurfaceHit]]],
    config: NavigationConfig,
    *,
    max_layers: int,
    obstacle_probe: ObstacleProbe | None,
) -> NavigationSamples:
    rows = len(columns)
    cols = len(columns[0]) if rows else 0
    if rows == 0 or cols == 0 or any(len(row) != cols for row in columns):
        raise ValueError("surface-hit columns must form a nonempty rectangular grid")
    support_columns = [
        [
            [
                hit
                for hit in sorted(raw_hits, key=lambda item: -item.location[2])
                if not hit.blocked and hit.normal[2] > 0.0
            ]
            for raw_hits in row
        ]
        for row in columns
    ]
    layer_count = min(
        max_layers,
        max((len(column) for row in support_columns for column in row), default=0),
    )
    if layer_count == 0:
        raise ValueError("no support surfaces were found inside the sampling bounds")

    shape = (layer_count, rows, cols)
    heights = np.full(shape, np.nan, dtype=float)
    normals = np.full(shape + (3,), np.nan, dtype=float)
    semantics = np.full(shape, None, dtype=object)
    headroom = np.full(shape, np.inf, dtype=float)
    blocked = np.ones(shape, dtype=bool)
    probe_size = np.array(
        (
            max(config.cell_size, 0.05),
            max(config.cell_size, 0.05),
            max(config.minimum_headroom - 1e-4, 1e-4),
        ),
        dtype=float,
    )

    for row_index, row in enumerate(support_columns):
        for col_index, hits in enumerate(row):
            raw_hits = columns[row_index][col_index]
            for layer, hit in enumerate(hits[:layer_count]):
                heights[layer, row_index, col_index] = hit.location[2]
                normals[layer, row_index, col_index] = hit.normal
                semantics[layer, row_index, col_index] = hit.semantic
                higher_hits = [
                    other.location[2]
                    for other in raw_hits
                    if other.location[2] > hit.location[2] + 1e-8
                ]
                if higher_hits:
                    headroom[layer, row_index, col_index] = max(
                        0.0, min(higher_hits) - hit.location[2]
                    )
                is_blocked = False
                if obstacle_probe is not None:
                    center = hit.location.copy()
                    center[2] += probe_size[2] * 0.5 + 1e-4
                    is_blocked |= bool(obstacle_probe(center, probe_size))
                blocked[layer, row_index, col_index] = is_blocked
    return NavigationSamples(heights, normals, semantics, headroom, blocked)


def sample_bvh_navigation(
    bvh: Any,
    bounds: SamplingBounds,
    config: NavigationConfig,
    *,
    face_classifier: FaceClassifier | None = None,
    obstacle_probe: ObstacleProbe | None = None,
    max_layers: int = 8,
    ray_epsilon: float = 1e-4,
    vector_factory: Callable[[Sequence[float]], Any] = np.asarray,
) -> NavigationBuild:
    """Sample a layered 2.5D grid from a Blender-compatible BVH."""

    if max_layers < 1:
        raise ValueError("max_layers must be positive")
    if not np.isfinite(ray_epsilon) or ray_epsilon <= 0.0:
        raise ValueError("ray_epsilon must be finite and positive")
    if face_classifier is None:

        def face_classifier(_face: int) -> tuple[Hashable, bool]:
            return "surface", False

    x_values = _sample_axis(bounds.minimum[0], bounds.maximum[0], config.cell_size)
    y_values = _sample_axis(bounds.minimum[1], bounds.maximum[1], config.cell_size)
    columns = [
        [
            _bvh_column_hits(
                bvh,
                float(x),
                float(y),
                bounds,
                max_hits=max_layers * 4,
                ray_epsilon=ray_epsilon,
                face_classifier=face_classifier,
                vector_factory=vector_factory,
            )
            for x in x_values
        ]
        for y in y_values
    ]
    samples = _columns_to_samples(
        columns,
        config,
        max_layers=max_layers,
        obstacle_probe=obstacle_probe,
    )
    grid_config = replace(
        config,
        origin=(float(bounds.minimum[0]), float(bounds.minimum[1])),
    )
    return NavigationBuild(
        bounds,
        samples,
        build_navigation_grid(samples, config=grid_config),
        obstacle_probe=obstacle_probe,
    )
