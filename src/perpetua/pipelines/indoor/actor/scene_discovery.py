# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Strict semantic discovery for completed procedural scenes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .scene_contracts import (
    _CAPABILITY_COLLECTIONS,
    _CAPABILITY_SEMANTICS,
    _SEMANTIC_PROPERTY_KEYS,
    _VISUAL_ONLY_COLLECTION_ROOTS,
    _VISUAL_ONLY_SEMANTICS,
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

__all__ = [
    "adapt_blender_scene",
    "adapt_infinigen_scene",
    "load_solve_state_rug_object_names",
    "load_tag_mapping",
]


def _validated_tag_mapping(
    raw: Mapping[str, Any],
    *,
    source: str,
) -> dict[str, int]:
    result: dict[str, int] = {}
    seen_values: set[int] = set()
    for name, value in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"tag mapping {source} contains an invalid tag name")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"tag mapping value for {name!r} must be a positive integer"
            )
        if value in seen_values:
            raise ValueError(f"tag mapping {source} contains duplicate value {value}")
        result[name] = value
        seen_values.add(value)
    return result


def load_tag_mapping(path: str | Path) -> dict[str, int]:
    """Load the Infinigen ``MaskTag.json`` mapping used by a saved scene."""

    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"tag mapping {path} must contain a JSON object")
    return _validated_tag_mapping(raw, source=str(path))


def load_solve_state_rug_object_names(path: str | Path) -> tuple[str, ...]:
    """Load rug object names from explicit Infinigen solve-state metadata."""

    path = Path(path)

    def reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"Infinigen solve state {path} contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(raw, dict):
        raise ValueError(f"Infinigen solve state {path} must contain a JSON object")
    raw_objects = raw.get("objs")
    if not isinstance(raw_objects, dict):
        raise ValueError(
            f"Infinigen solve state {path} must contain an 'objs' JSON object"
        )

    object_names: set[str] = set()
    rug_names: list[str] = []
    for state_name, entry in raw_objects.items():
        if not isinstance(state_name, str) or not state_name:
            raise ValueError(
                f"Infinigen solve state {path} contains an invalid object entry name"
            )
        if not isinstance(entry, dict):
            raise ValueError(
                f"Infinigen solve state entry {state_name!r} must be a JSON object"
            )
        object_name = entry.get("obj")
        if not isinstance(object_name, str) or not object_name:
            raise ValueError(
                f"Infinigen solve state entry {state_name!r} has an invalid 'obj' name"
            )
        if object_name in object_names:
            raise ValueError(
                f"Infinigen solve state {path} contains duplicate object name "
                f"{object_name!r}"
            )
        object_names.add(object_name)

        raw_tags = entry.get("tags")
        if not isinstance(raw_tags, list):
            raise ValueError(
                f"Infinigen solve state entry {state_name!r} must contain a 'tags' list"
            )
        tags: set[str] = set()
        for tag in raw_tags:
            if not isinstance(tag, str) or not tag:
                raise ValueError(
                    f"Infinigen solve state entry {state_name!r} contains an invalid tag"
                )
            if tag in tags:
                raise ValueError(
                    f"Infinigen solve state entry {state_name!r} contains duplicate "
                    f"tag {tag!r}"
                )
            tags.add(tag)
        if {
            "FromGenerator(RugFactory)",
            "Semantics(no-collision)",
        }.issubset(tags):
            rug_names.append(object_name)
    return tuple(sorted(rug_names))


def _collection_objects(collection: Any) -> tuple[Any, ...]:
    objects = getattr(collection, "all_objects", None)
    if objects is None:
        objects = getattr(collection, "objects", ())
    return tuple(objects)


def _collection_by_name(collections: Sequence[Any], name: str) -> Any | None:
    matches = [collection for collection in collections if collection.name == name]
    if len(matches) > 1:
        raise SceneAdaptationError(f"scene contains multiple {name!r} collections")
    return matches[0] if matches else None


def _property_value(owner: Any, key: str) -> Any | None:
    getter = getattr(owner, "get", None)
    if getter is None:
        return None
    return getter(key)


def _split_semantics(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {part for part in re.split(r"[,.\s]+", value.strip().lower()) if part}
    if isinstance(value, Mapping):
        return {
            str(key).strip().lower()
            for key, enabled in value.items()
            if enabled and str(key).strip()
        }
    if isinstance(value, Iterable):
        return {str(item).strip().lower() for item in value if str(item).strip()}
    raise SceneAdaptationError(
        f"semantic metadata must be a string, collection, or mapping; got {type(value).__name__}"
    )


def _attribute_names(obj: Any) -> tuple[str, ...]:
    data = getattr(obj, "data", None)
    attributes = getattr(data, "attributes", None)
    if attributes is None:
        return ()
    keys = getattr(attributes, "keys", None)
    if keys is not None:
        return tuple(str(name) for name in keys())
    return tuple(str(attribute.name) for attribute in attributes)


def _attribute(attributes: Any, name: str) -> Any | None:
    getter = getattr(attributes, "get", None)
    if getter is not None:
        return getter(name)
    try:
        return attributes[name]
    except (KeyError, TypeError):
        return None


def _attribute_int_values(attribute: Any) -> set[int]:
    if attribute is None:
        return set()
    data = getattr(attribute, "data", ())
    try:
        return {int(item.value) for item in data}
    except (AttributeError, TypeError):
        foreach_get = getattr(data, "foreach_get", None)
        if foreach_get is None:
            return set()
        values = [0] * len(data)
        foreach_get("value", values)
        return {int(value) for value in values}


def _attribute_values(attribute: Any, *, name: str) -> tuple[int, ...]:
    if attribute is None:
        return ()
    domain = getattr(attribute, "domain", "FACE")
    if domain != "FACE":
        raise SceneAdaptationError(
            f"semantic attribute {name!r} has domain {domain!r}; expected 'FACE'"
        )
    data = getattr(attribute, "data", ())
    try:
        return tuple(int(item.value) for item in data)
    except (AttributeError, TypeError):
        foreach_get = getattr(data, "foreach_get", None)
        if foreach_get is None:
            raise SceneAdaptationError(
                f"semantic attribute {name!r} has unreadable face values"
            )
        values = [0] * len(data)
        foreach_get("value", values)
        return tuple(int(value) for value in values)


def _triangulate_polygon(indices: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    if len(indices) < 3:
        raise SceneAdaptationError("support geometry contains a degenerate polygon")
    return tuple(
        (int(indices[0]), int(indices[index]), int(indices[index + 1]))
        for index in range(1, len(indices) - 1)
    )


def object_semantics(obj: Any, tag_mapping: Mapping[str, int]) -> frozenset[str]:
    """Return explicit Infinigen semantics attached to an object or its mesh."""

    semantics: set[str] = set()
    for key in _SEMANTIC_PROPERTY_KEYS:
        semantics.update(_split_semantics(_property_value(obj, key)))

    data = getattr(obj, "data", None)
    for key in _SEMANTIC_PROPERTY_KEYS:
        semantics.update(_split_semantics(_property_value(data, key)))

    attribute_names = _attribute_names(obj)
    for name in attribute_names:
        normalized_name = name.strip().lower()
        if normalized_name in _VISUAL_ONLY_SEMANTICS:
            semantics.add(normalized_name)
        if name.startswith(TAG_ATTRIBUTE_PREFIX) and len(name) > len(
            TAG_ATTRIBUTE_PREFIX
        ):
            attribute = _attribute(data.attributes, name)
            if any(_attribute_values(attribute, name=name)):
                semantics.update(_split_semantics(name[len(TAG_ATTRIBUTE_PREFIX) :]))
    if MASK_TAG_ATTRIBUTE in attribute_names and tag_mapping:
        attributes = data.attributes
        present_values = _attribute_int_values(
            _attribute(attributes, MASK_TAG_ATTRIBUTE)
        )
        for compound_name, value in tag_mapping.items():
            if value in present_values:
                semantics.update(_split_semantics(compound_name))
    return frozenset(semantics)


def _collection_names(obj: Any) -> frozenset[str]:
    return frozenset(
        str(collection.name) for collection in getattr(obj, "users_collection", ())
    )


def _has_dynamic_ancestor(obj: Any, dynamic_ids: set[int]) -> bool:
    current = obj
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        if id(current) in dynamic_ids:
            return True
        visited.add(id(current))
        current = getattr(current, "parent", None)
    return False


def _is_visual_only(obj: Any, semantics: frozenset[str]) -> bool:
    if bool(getattr(obj, "hide_render", False)):
        return True
    if any(
        bool(getattr(collection, "hide_render", False))
        for collection in getattr(obj, "users_collection", ())
    ):
        return True
    if semantics & _VISUAL_ONLY_SEMANTICS:
        return True
    collection_roots = {
        name.partition(":")[0].lower() for name in _collection_names(obj)
    }
    return bool(collection_roots & _VISUAL_ONLY_COLLECTION_ROOTS)


def _deduplicate(objects: Iterable[Any]) -> tuple[Any, ...]:
    result = []
    seen: set[int] = set()
    for obj in objects:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        result.append(obj)
    return tuple(result)


def _is_indoor_exterior_shell(obj: Any) -> bool:
    """Return whether ``obj`` is Infinigen's outward-facing room shell."""

    return INDOOR_EXTERIOR_COLLECTION in _collection_names(obj)


def _detected_capabilities(
    objects: Sequence[Any],
    collections: Sequence[Any],
    semantics: Mapping[int, frozenset[str]],
) -> frozenset[SceneCapability]:
    collection_names = {
        collection.name
        for collection in collections
        if any(
            getattr(obj, "type", None) == "MESH"
            and not _is_visual_only(obj, semantics.get(id(obj), frozenset()))
            for obj in _collection_objects(collection)
        )
    }
    detected_names: set[str] = set()
    for capability, required_collections in _CAPABILITY_COLLECTIONS.items():
        if collection_names & required_collections:
            detected_names.add(capability)
    for capability, required_semantics in _CAPABILITY_SEMANTICS.items():
        if any(
            getattr(obj, "type", None) == "MESH"
            and not _is_visual_only(obj, semantics[id(obj)])
            and bool(semantics[id(obj)] & required_semantics)
            for obj in objects
        ):
            detected_names.add(capability)
    return frozenset(SceneCapability(name) for name in detected_names)


def adapt_infinigen_scene(
    objects: Sequence[Any],
    collections: Sequence[Any],
    *,
    tag_mapping: Mapping[str, int] | None = None,
    dynamic_objects: Sequence[Any] = (),
    ignored_static_object_names: Sequence[str] = (),
) -> InfinigenSceneAdapter:
    """Discover support and obstacle geometry from explicit Infinigen metadata."""

    objects = _deduplicate(objects)
    collections = tuple(collections)
    ignored_names: set[str] = set()
    for name in ignored_static_object_names:
        if not isinstance(name, str) or not name:
            raise SceneAdaptationError(
                "ignored static object names must be non-empty strings"
            )
        if name in ignored_names:
            raise SceneAdaptationError(
                f"ignored static object name {name!r} is declared more than once"
            )
        ignored_names.add(name)
    ignored_ids: set[int] = set()
    for name in sorted(ignored_names):
        matches = [obj for obj in objects if getattr(obj, "name", None) == name]
        if not matches:
            raise SceneAdaptationError(
                f"ignored static object {name!r} is absent from the Blender scene"
            )
        if len(matches) > 1:
            raise SceneAdaptationError(
                f"ignored static object {name!r} is ambiguous in the Blender scene"
            )
        ignored_ids.add(id(matches[0]))
    tag_mapping = _validated_tag_mapping(
        {} if tag_mapping is None else dict(tag_mapping),
        source="argument",
    )
    semantics = {id(obj): object_semantics(obj, tag_mapping) for obj in objects}

    indoor_collection = _collection_by_name(collections, INDOOR_FLOOR_COLLECTION)
    ceiling_collection = _collection_by_name(collections, INDOOR_CEILING_COLLECTION)
    if indoor_collection is None:
        raise SceneAdaptationError(
            "scene has no supported Infinigen floor declaration; expected "
            f"{INDOOR_FLOOR_COLLECTION!r}"
        )
    support = _deduplicate(
        obj
        for obj in _collection_objects(indoor_collection)
        if getattr(obj, "type", None) == "MESH"
    )
    if not support:
        raise SceneAdaptationError(
            f"semantic floor collection {INDOOR_FLOOR_COLLECTION!r} contains no mesh objects"
        )
    ceilings = (
        ()
        if ceiling_collection is None
        else _deduplicate(
            obj
            for obj in _collection_objects(ceiling_collection)
            if getattr(obj, "type", None) == "MESH"
        )
    )

    support_ids = {id(obj) for obj in support}
    dynamic_ids = {id(obj) for obj in dynamic_objects}
    obstacles = tuple(
        obj
        for obj in objects
        if id(obj) not in support_ids
        and id(obj) not in ignored_ids
        and getattr(obj, "type", None) == "MESH"
        and not _has_dynamic_ancestor(obj, dynamic_ids)
        and not _is_visual_only(obj, semantics[id(obj)])
        and not _is_indoor_exterior_shell(obj)
        and TERRAIN_COLLECTION not in _collection_names(obj)
    )
    capabilities = {
        SceneCapability.NAVIGATION,
        SceneCapability.STATIC_COLLISION,
        SceneCapability.INDOOR_FLOORS,
    }
    capabilities.update(_detected_capabilities(objects, collections, semantics))
    return InfinigenSceneAdapter(
        support_objects=support,
        obstacle_objects=obstacles,
        support_semantic="support",
        support_collection=INDOOR_FLOOR_COLLECTION,
        capabilities=frozenset(capabilities),
        ceiling_objects=ceilings,
    )


def adapt_blender_scene(
    scene: Any | None = None,
    *,
    tag_mapping: Mapping[str, int] | None = None,
    dynamic_objects: Sequence[Any] = (),
    ignored_static_object_names: Sequence[str] = (),
) -> InfinigenSceneAdapter:
    """Adapt the active Blender scene without importing ``bpy`` at module load."""

    import bpy

    scene = bpy.context.scene if scene is None else scene
    if tag_mapping is None:
        from infinigen.core.tagging import tag_system

        tag_mapping = tag_system.tag_dict
    return adapt_infinigen_scene(
        tuple(scene.objects),
        tuple(bpy.data.collections),
        tag_mapping=tag_mapping,
        dynamic_objects=dynamic_objects,
        ignored_static_object_names=ignored_static_object_names,
    )
