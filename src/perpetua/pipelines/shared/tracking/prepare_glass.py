"""Extract known Infinigen window panes from a saved scene without rendering."""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

GLASS_MATERIAL = re.compile(r"shader_window_glass(?:\.[0-9]+)?")


def is_glass_material(name: str) -> bool:
    return GLASS_MATERIAL.fullmatch(name) is not None


def _render_objects(layer_collection, allowed: set[str]) -> None:
    collection = layer_collection.collection
    if layer_collection.exclude or collection.hide_render:
        return
    allowed.update(obj.name for obj in collection.objects if not obj.hide_render)
    for child in layer_collection.children:
        _render_objects(child, allowed)


@contextmanager
def _render_visible_depsgraph():
    """Include viewport-hidden render geometry without changing the saved scene."""
    import bpy

    collections = [(c, c.hide_viewport) for c in bpy.data.collections]
    objects = [(o, o.hide_viewport, o.hide_get()) for o in bpy.context.view_layer.objects]
    layers = []

    def show_layer(layer):
        layers.append((layer, layer.hide_viewport))
        layer.hide_viewport = False
        for child in layer.children:
            show_layer(child)

    try:
        for collection, _hidden in collections:
            collection.hide_viewport = False
        for obj, _disabled, _hidden in objects:
            obj.hide_viewport = False
            obj.hide_set(False)
        show_layer(bpy.context.view_layer.layer_collection)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        yield depsgraph
    finally:
        for layer, hidden in layers:
            layer.hide_viewport = hidden
        for obj, disabled, hidden in objects:
            obj.hide_set(hidden)
            obj.hide_viewport = disabled
        for collection, hidden in collections:
            collection.hide_viewport = hidden


def extract_glass_geometry() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    import bpy

    allowed: set[str] = set()
    _render_objects(bpy.context.view_layer.layer_collection, allowed)
    with _render_visible_depsgraph() as depsgraph:
        return _extract_instances(depsgraph, allowed)


def _extract_instances(depsgraph, allowed):
    vertices, triangles, records = [], [], []
    vertex_offset = 0
    for instance in depsgraph.object_instances:
        obj = instance.object
        original = obj.original
        owner = instance.parent.original if instance.is_instance else original
        if owner.name not in allowed or original.hide_render or not obj.visible_camera:
            continue
        if obj.type != "MESH" or not instance.show_self:
            continue
        glass_slots = {
            index for index, slot in enumerate(obj.material_slots)
            if slot.material is not None and is_glass_material(slot.material.name)
        }
        if "window" in original.name.lower() and not glass_slots:
            print(json.dumps({"phase": "window without known glass material", "object": original.name,
                              "materials": [slot.material.name for slot in obj.material_slots
                                            if slot.material is not None]}), flush=True)
        if not glass_slots:
            continue
        for source in (owner, original):
            current = source
            while current is not None:
                if current.animation_data is not None:
                    raise ValueError(f"animated window geometry is unsupported: {current.name}")
                current = current.parent
        if original.data.animation_data is not None:
            raise ValueError(f"animated window mesh is unsupported: {original.name}")
        mesh = obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        try:
            mesh.calc_loop_triangles()
            selected = [tuple(t.vertices) for t in mesh.loop_triangles if t.material_index in glass_slots]
            if not selected:
                continue
            local = np.empty((len(mesh.vertices), 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", local.reshape(-1))
            matrix = np.asarray(instance.matrix_world, dtype=np.float32)
            world = local @ matrix[:3, :3].T + matrix[:3, 3]
            indices, inverse = np.unique(np.asarray(selected, dtype=np.int32), return_inverse=True)
            vertices.append(world[indices])
            triangles.append(inverse.reshape(-1, 3).astype(np.int32) + vertex_offset)
            vertex_offset += len(indices)
            record = {
                "object": original.name,
                "instance_owner": owner.name,
                "materials": sorted(obj.material_slots[i].material.name for i in glass_slots),
                "triangles": len(selected),
            }
            records.append(record)
            print(json.dumps({"phase": "glass object", **record}), flush=True)
        finally:
            obj.to_mesh_clear()
    return (
        np.concatenate(vertices) if vertices else np.empty((0, 3), dtype=np.float32),
        np.concatenate(triangles) if triangles else np.empty((0, 3), dtype=np.int32),
        records,
    )


def write_glass_geometry(output: Path) -> Path:
    """Write panes from the currently open scene to a new tracking artifact."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    print(json.dumps({"phase": "glass preparation start", "output": str(output)}), flush=True)
    try:
        vertices, triangles, records = extract_glass_geometry()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez(stream, vertices=vertices, triangles=triangles, metadata_json=json.dumps(records))
        print(json.dumps({"phase": "glass preparation complete", "output": str(output),
                          "vertices": len(vertices), "triangles": len(triangles)}), flush=True)
        return output
    except BaseException as exc:
        print(json.dumps({"phase": "glass preparation failure", "error": str(exc)}), flush=True)
        raise


def main(argv: list[str] | None = None) -> None:
    import bpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    print(json.dumps({"phase": "opening glass source scene", "scene": str(args.scene)}), flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(args.scene), load_ui=False)
    write_glass_geometry(args.output)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
