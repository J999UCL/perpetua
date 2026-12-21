"""Compatibility facade for procedural scene discovery and navigation."""

# ruff: noqa: F401

from .scene_contracts import (
    INDOOR_CEILING_COLLECTION,
    INDOOR_EXTERIOR_COLLECTION,
    INDOOR_FLOOR_COLLECTION,
    MASK_TAG_ATTRIBUTE,
    TAG_ATTRIBUTE_PREFIX,
    TERRAIN_COLLECTION,
    InfinigenSceneAdapter,
    SceneAdaptationError,
    SceneCapability,
)
from .scene_discovery import (
    adapt_blender_scene,
    adapt_infinigen_scene,
    load_solve_state_rug_object_names,
    load_tag_mapping,
    object_semantics,
)
from .scene_navigation import (
    _build_navigation_from_compilation,
    _compile_navigation_scene,
    _CompiledNavigationScene,
)

__all__ = [
    "InfinigenSceneAdapter",
    "SceneAdaptationError",
    "SceneCapability",
    "adapt_blender_scene",
    "adapt_infinigen_scene",
    "load_solve_state_rug_object_names",
    "load_tag_mapping",
]
