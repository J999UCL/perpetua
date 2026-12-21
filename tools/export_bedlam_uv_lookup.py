"""Export fixed front/side/back UV lookup grids from a neutral mannequin file."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from perpetua.pipelines.shared.wardrobe_uv_lookup import (
    WardrobeUvLookup,
    write_uv_lookup,
)
from perpetua.pipelines.shared.wardrobe_uv_rasterizer import (
    rasterize_orthographic_uvs,
)

_VIEWS = {
    "front": (0.0, -1.0, 0.0),
    "side": (1.0, 0.0, 0.0),
    "back": (0.0, 1.0, 0.0),
}


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-name", required=True)
    parser.add_argument("--uv-map", default="UVMap")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--source-label", type=Path)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mesh_arrays(mesh: object, uv_map: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = mesh.data
    data.calc_loop_triangles()
    vertices = np.asarray(
        [mesh.matrix_world @ vertex.co for vertex in data.vertices], dtype=np.float32
    )
    triangles = np.asarray([triangle.vertices[:] for triangle in data.loop_triangles], dtype=np.int32)
    layer = data.uv_layers[uv_map]
    uv_corners = np.asarray(
        [[layer.data[loop].uv[:] for loop in triangle.loops] for triangle in data.loop_triangles],
        dtype=np.float32,
    )
    return vertices, triangles, uv_corners


def export_uv_lookup(args: argparse.Namespace, *, bpy_module: object | None = None) -> WardrobeUvLookup:
    """Render UV-valued pixels once and store them as static classifier input."""

    if args.resolution <= 0:
        raise ValueError("--resolution must be positive")
    bpy = bpy_module
    if bpy is None:
        import bpy as blender_bpy

        bpy = blender_bpy
    mesh = bpy.data.objects.get(args.mesh_name)
    if mesh is None or mesh.type != "MESH":
        raise ValueError(f"--mesh-name must name a mesh: {args.mesh_name}")
    if mesh.data.uv_layers.get(args.uv_map) is None:
        raise ValueError(f"mesh does not contain UV map: {args.uv_map}")
    vertices, triangles, uv_corners = _mesh_arrays(mesh, args.uv_map)
    grids: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for view in _VIEWS:
        grid, visible = rasterize_orthographic_uvs(
            vertices, triangles, uv_corners, view=view, resolution=args.resolution
        )
        grids.append(grid)
        masks.append(visible)
    source = args.source_label.resolve() if args.source_label is not None else Path(bpy.data.filepath).resolve()
    lookup = WardrobeUvLookup(
        version="bedlam-uv-lookup-v1",
        uv_grid=np.stack(grids).astype(np.float32, copy=False),
        visible=np.stack(masks),
        metadata={
            "mesh_name": args.mesh_name,
            "source_mesh_sha256": _sha256(source),
            "source_mesh": str(source),
            "uv_map": args.uv_map,
            "views": list(_VIEWS),
            "resolution": [args.resolution, args.resolution],
            "exporter": "export_bedlam_uv_lookup-v2",
        },
    )
    write_uv_lookup(args.output, lookup)
    return lookup


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else ()
    args = _arguments(argv)
    lookup = export_uv_lookup(args)
    print(
        {
            "output": str(args.output.resolve()),
            "resolution": lookup.metadata["resolution"],
            "visible_pixels": [int(mask.sum()) for mask in lookup.visible],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
