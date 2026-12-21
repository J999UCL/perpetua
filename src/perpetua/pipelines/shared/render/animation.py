"""Identify geometry that cannot be cached as a static render mesh."""

from __future__ import annotations

_TIME_MODIFIERS = {
    "BUILD", "CLOTH", "DYNAMIC_PAINT", "FLUID", "MESH_CACHE",
    "MESH_SEQUENCE_CACHE", "PARTICLE_SYSTEM", "SOFT_BODY", "WAVE",
}
_TIME_NODES = {
    "GeometryNodeInputSceneTime", "GeometryNodeSimulationInput",
    "GeometryNodeSimulationOutput",
}


def animation_reason(obj, protected_names: frozenset[str] = frozenset()) -> str | None:
    """Follow render geometry dependencies, including unparented modifier targets.

    A node modifier alone does not imply animation. Follow its referenced IDs and
    node groups, and detect nodes that consume scene time. Cyclic object or node
    dependencies are visited once per classification.
    """
    import bpy

    visited = set()

    def pointers(value):
        for prop in value.bl_rna.properties:
            if prop.type == "POINTER":
                target = getattr(value, prop.identifier)
                if isinstance(target, bpy.types.ID):
                    yield target

    def reason(value):
        if value is None or not isinstance(value, bpy.types.ID):
            return None
        key = value.as_pointer()
        if key in visited:
            return None
        visited.add(key)
        if getattr(value, "animation_data", None) is not None:
            return "animated geometry dependency"

        if isinstance(value, bpy.types.Object):
            if value.name in protected_names or value.type in {"ARMATURE", "CAMERA", "LIGHT"}:
                return "protected animated object"
            if value.constraints:
                return "constrained object or dependency"
            if value.rigid_body is not None and value.rigid_body.type == "ACTIVE":
                return "rigid body animation"
            for target in (value.parent, value.data, getattr(value.data, "shape_keys", None)):
                found = reason(target)
                if found:
                    return found
            for modifier in value.modifiers:
                if not modifier.show_render:
                    continue
                if modifier.type in _TIME_MODIFIERS:
                    return f"time-dependent {modifier.type} modifier"
                for target in pointers(modifier):
                    found = reason(target)
                    if found:
                        return found
                # Geometry Nodes object/collection inputs live in ID properties.
                if modifier.type == "NODES":
                    for target in modifier.values():
                        found = reason(target)
                        if found:
                            return found
        elif isinstance(value, bpy.types.Collection):
            for member in value.all_objects:
                found = reason(member)
                if found:
                    return found
        elif isinstance(value, bpy.types.NodeTree):
            for node in value.nodes:
                if node.bl_idname in _TIME_NODES:
                    return "time-dependent geometry nodes"
                for target in pointers(node):
                    found = reason(target)
                    if found:
                        return found
                for socket in (*node.inputs, *node.outputs):
                    found = reason(getattr(socket, "default_value", None))
                    if found:
                        return found
        return None

    return reason(obj)
