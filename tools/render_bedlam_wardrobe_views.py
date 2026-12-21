"""Render front, side, and back Workbench mannequin views for BEDLAM overlays.

Run this script through Blender, against a scene containing one UV-mapped SMPL-X
mesh.  It deliberately renders only that mesh, so environmental lighting and
scene assets cannot influence the zero-shot wardrobe classifier.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from perpetua.pipelines.shared.appearance import (
    BEDLAM_CLOTHING_DIRECTORY,
    apply_bedlam_appearance,
)


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-name", required=True)
    parser.add_argument("--body-texture", type=Path, required=True)
    parser.add_argument("--texture-root", type=Path, required=True)
    parser.add_argument(
        "--clothing-directory",
        type=Path,
        default=Path(BEDLAM_CLOTHING_DIRECTORY)
        / "smplx_textures_clothing_2048_20220905a",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def _look_at(camera: object, target: object) -> None:
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _bounds(mesh: object) -> tuple[object, float]:
    from mathutils import Vector

    points = [mesh.matrix_world @ Vector(point) for point in mesh.bound_box]
    center = sum(points, Vector()) / len(points)
    radius = max((point - center).length for point in points) * 2.4
    return center, max(radius, 1.0)


def render_views(args: argparse.Namespace, *, bpy_module: object | None = None) -> int:
    """Render all discovered clothing PNGs, preserving their texture-relative paths."""

    if args.resolution <= 0:
        raise ValueError("--resolution must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    bpy = bpy_module
    if bpy is None:
        import bpy as blender_bpy

        bpy = blender_bpy
    texture_root = args.texture_root.expanduser().resolve()
    clothing_root = (texture_root / args.clothing_directory).resolve()
    try:
        clothing_root.relative_to(texture_root)
    except ValueError as error:
        raise ValueError("--clothing-directory must be inside --texture-root") from error
    overlays = sorted(path for path in clothing_root.rglob("*.png") if path.is_file())
    if args.limit is not None:
        overlays = overlays[: args.limit]
    if not overlays:
        raise FileNotFoundError(f"no clothing overlays found under {clothing_root}")
    mesh = bpy.data.objects.get(args.mesh_name)
    if mesh is None or mesh.type != "MESH":
        raise ValueError(f"--mesh-name must name a mesh: {args.mesh_name}")
    for obj in bpy.context.scene.objects:
        obj.hide_render = obj is not mesh
    center, radius = _bounds(mesh)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    camera_data = bpy.data.cameras.new("PERPETUA_BEDLAM_WARDROBE_CAMERA")
    camera = bpy.data.objects.new("PERPETUA_BEDLAM_WARDROBE_CAMERA", camera_data)
    bpy.context.collection.objects.link(camera)
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = radius * 1.15
    scene.camera = camera
    views = {
        "front": (0.0, -radius, 0.0),
        "side": (radius, 0.0, 0.0),
        "back": (0.0, radius, 0.0),
    }
    for overlay in overlays:
        apply_bedlam_appearance(
            mesh,
            args.body_texture.expanduser().resolve(),
            overlay,
            bpy_module=bpy,
        )
        for name, offset in views.items():
            from mathutils import Vector

            camera.location = center + Vector(offset)
            _look_at(camera, center)
            destination = (
                args.output_dir.expanduser().resolve()
                / overlay.relative_to(texture_root).with_suffix("")
                / f"{name}.png"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(destination)
            bpy.ops.render.render(write_still=True)
    return len(overlays)


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else ()
    render_views(_arguments(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
