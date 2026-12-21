# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Scene adapter contracts independent of Blender imports."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Mapping

__all__ = [
    "InfinigenSceneAdapter",
    "SceneAdaptationError",
    "SceneCapability",
]

INDOOR_FLOOR_COLLECTION = "unique_assets:room_floor"
INDOOR_CEILING_COLLECTION = "unique_assets:room_ceiling"
INDOOR_EXTERIOR_COLLECTION = "unique_assets:room_exterior"
TERRAIN_COLLECTION = "terrain"
MASK_TAG_ATTRIBUTE = "MaskTag"
TAG_ATTRIBUTE_PREFIX = "TAG_"

_SEMANTIC_PROPERTY_KEYS = (
    "infinigen_semantics",
    "semantic_tags",
    "semantics",
    "semantic",
)
_VISUAL_ONLY_SEMANTICS = frozenset(
    {
        "animhelper",
        "atmosphere",
        "camera",
        "clouds",
        "cutter",
        "lighting",
        "no-collision",
        "out_of_view",
    }
)
_VISUAL_ONLY_COLLECTION_ROOTS = frozenset(
    {"animhelper", "assets", "cameras", "placeholders"}
)

_CAPABILITY_SEMANTICS = {
    "interaction-furniture": frozenset({"chair", "lounge-seating", "seating"}),
    "interaction-ledge": frozenset({"ledge"}),
    "interaction-special-landing": frozenset(
        {"landing", "special-landing", "special_landing"}
    ),
    "interaction-stairs": frozenset({"stair", "staircase", "staircase-room", "stairs"}),
}
_CAPABILITY_COLLECTIONS = {
    "interaction-stairs": frozenset({"unique_assets:staircases"}),
}


class SceneAdaptationError(ValueError):
    """A completed scene does not provide one unambiguous support semantic."""


class SceneCapability(str, Enum):
    NAVIGATION = "navigation"
    STATIC_COLLISION = "static-collision"
    INDOOR_FLOORS = "indoor-floor"
    FURNITURE = "interaction-furniture"
    LEDGE = "interaction-ledge"
    SPECIAL_LANDING = "interaction-special-landing"
    STAIRS = "interaction-stairs"


@dataclass
class _NavigationRequestCache:
    """Static scene state and exact navigation builds for one adapter request."""

    enabled: bool = False
    compilation: Any | None = None
    builds: OrderedDict[tuple[Any, ...], Any] = field(default_factory=OrderedDict)


@dataclass(frozen=True)
class InfinigenSceneAdapter:
    """Semantic view of a completed Infinigen Blender scene."""

    support_objects: tuple[Any, ...]
    obstacle_objects: tuple[Any, ...]
    support_semantic: str
    support_collection: str
    capabilities: frozenset[SceneCapability]
    ceiling_objects: tuple[Any, ...] = ()
    _navigation_cache: _NavigationRequestCache = field(
        default_factory=_NavigationRequestCache,
        init=False,
        repr=False,
        compare=False,
        hash=False,
    )

    def __post_init__(self) -> None:
        if not self.support_objects:
            raise ValueError("support_objects must not be empty")
        if not self.support_semantic:
            raise ValueError("support_semantic must not be empty")
        if not self.support_collection:
            raise ValueError("support_collection must not be empty")
        overlap = {id(obj) for obj in self.support_objects} & {
            id(obj) for obj in self.obstacle_objects
        }
        if overlap:
            raise ValueError("support objects must not also be obstacles")
        ceiling_overlap = {id(obj) for obj in self.ceiling_objects} & (
            {id(obj) for obj in self.support_objects}
        )
        if ceiling_overlap:
            raise ValueError("ceiling objects must be separate from support geometry")

    @property
    def capability_names(self) -> frozenset[str]:
        return frozenset(capability.value for capability in self.capabilities)

    def build_navigation(
        self,
        config: Any,
        *,
        bounds: Any | None = None,
        max_layers: int = 8,
    ) -> Any:
        """Build layered navigation directly from evaluated support meshes.

        Blender and mathutils are imported only when this method is called.
        The resulting static collision manager contains obstacles, not the
        support mesh, so floor contact is handled by the dedicated support
        validation checks. Static geometry is compiled once for this adapter;
        complete builds are reused only for an exactly equal request.
        """

        from . import scene_navigation

        cache = self._navigation_cache
        if not cache.enabled:
            compilation = scene_navigation._compile_navigation_scene(self)
            return scene_navigation._build_navigation_from_compilation(
                compilation,
                config,
                bounds=bounds,
                max_layers=max_layers,
            )
        if cache.compilation is None:
            cache.compilation = scene_navigation._compile_navigation_scene(self)
        key = _navigation_build_key(config, bounds, max_layers)
        build = cache.builds.get(key)
        if build is None:
            build = scene_navigation._build_navigation_from_compilation(
                cache.compilation,
                config,
                bounds=bounds,
                max_layers=max_layers,
            )
            cache.builds[key] = build
            cache.builds.move_to_end(key)
            while len(cache.builds) > 2:
                cache.builds.popitem(last=False)
        else:
            cache.builds.move_to_end(key)
        return build

    def enable_navigation_cache(self) -> None:
        """Reuse static geometry during one explicitly immutable pipeline run."""

        if self._navigation_cache.enabled:
            return
        self.clear_navigation_cache()
        self._navigation_cache.enabled = True

    def disable_navigation_cache(self) -> None:
        """Return to mutation-safe builds and release cached scene state."""

        self.clear_navigation_cache()
        self._navigation_cache.enabled = False

    def clear_navigation_cache(self) -> None:
        """Discard all request-scoped geometry and derived grids."""

        self._navigation_cache.compilation = None
        self._navigation_cache.builds.clear()


def _cache_token(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                (
                    (_cache_token(key), _cache_token(item))
                    for key, item in value.items()
                ),
                key=repr,
            )
        )
    if isinstance(value, (tuple, list)):
        return tuple(_cache_token(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_cache_token(item) for item in value), key=repr))
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(
            (item.name, _cache_token(getattr(value, item.name)))
            for item in fields(value)
            if item.compare
        )
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return (value.dtype.str, value.shape, value.tobytes())
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    try:
        hash(value)
    except TypeError as error:
        raise TypeError(
            f"navigation cache input is not stable: {type(value)!r}"
        ) from error
    return value


def _navigation_build_key(
    config: Any,
    bounds: Any | None,
    max_layers: int,
) -> tuple[Any, ...]:
    bounds_key = None
    if bounds is not None:
        bounds_key = (
            _cache_token(bounds.minimum),
            _cache_token(bounds.maximum),
        )
    return (_cache_token(config), bounds_key, int(max_layers))
