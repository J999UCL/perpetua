"""Capture missing legacy actor geometry without rendering images."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np


def prepare_actor_surfaces(
    scene_path: Path,
    root: Path,
    actor_meshes: list[tuple[int, str]],
    static_mesh_names: list[str],
    start_frame: int,
    end_frame: int,
    *,
    progress,
) -> dict:
    """Evaluate actors in an isolated preparation process and save local arrays."""
    import bpy

    from perpetua.pipelines.shared.render.actor_surfaces import evaluate_actor_surface

    records = [{"actor_index": index, "object_name": name, "vertex_count": 0,
                "triangle_count": 0, "chunks": []} for index, name in actor_meshes]
    unavailable = set()
    with tempfile.TemporaryDirectory(prefix="actor-scene-", dir=root.parent) as scratch:
        local_scene = Path(scratch) / scene_path.name
        progress("copying actor scene", source=str(scene_path))
        with scene_path.open("rb") as source, local_scene.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024**2)
        progress("copied actor scene", bytes=local_scene.stat().st_size)
        progress("opening actor scene", path=str(local_scene))
        bpy.ops.wm.open_mainfile(filepath=str(local_scene), load_ui=False)
        progress("opened actor scene")
        from ..render.geometry_settings import use_render_geometry

        use_render_geometry(bpy.data.objects[name] for _, name in actor_meshes)
        scene = bpy.context.scene
        total = end_frame - start_frame + 1
        for first in range(start_frame, end_frame + 1, 120):
            last = min(first + 119, end_frame)
            directory = root / "actor_surfaces" / f"{first:06d}-{last:06d}"
            directory.mkdir(parents=True)
            arrays = {}
            for mesh_index, record in enumerate(records):
                record["chunks"].append({
                    "start_frame": first, "end_frame": last,
                    "vertices": str((directory / f"mesh_{mesh_index:04d}_vertices.npy").relative_to(root)),
                    "triangles": str((directory / f"mesh_{mesh_index:04d}_triangles.npy").relative_to(root)),
                })
            for frame in range(first, last + 1):
                scene.frame_set(frame)
                for record in records:
                    name = record["object_name"]
                    if name in unavailable:
                        continue
                    chunk = record["chunks"][-1]
                    try:
                        surface = evaluate_actor_surface(name, include_triangles=frame == first)
                        if frame == first:
                            record["vertex_count"] = len(surface.vertices_world)
                            record["triangle_count"] = len(surface.triangles)
                            np.save(root / chunk["triangles"], surface.triangles, allow_pickle=False)
                            arrays[name] = np.lib.format.open_memmap(
                                root / chunk["vertices"], mode="w+", dtype=np.float32,
                                shape=(last - first + 1, record["vertex_count"], 3),
                            )
                        arrays[name][frame - first] = surface.vertices_world
                    except (ValueError, RuntimeError, KeyError, IndexError) as error:
                        unavailable.add(name)
                        arrays.pop(name, None)
                        (root / chunk["vertices"]).unlink(missing_ok=True)
                        (root / chunk["triangles"]).unlink(missing_ok=True)
                        progress("unavailable actor surface", actor=name, frame=frame, error=str(error))
                completed = frame - start_frame + 1
                if completed % 16 == 0 or frame == last:
                    progress("capturing actor surfaces", completed=completed, total=total,
                             frame=frame, unavailable_actors=len(unavailable))
            for array in arrays.values():
                array.flush()
            arrays.clear()
            progress("saved actor surface chunk", start_frame=first, end_frame=last)
    return {"actors": [record for record in records if record["vertex_count"]],
            "static_mesh_names": static_mesh_names}
