"""Audit an indoor single-room camera scene without rendering frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Blender executes tools with its embedded interpreter, which does not inherit
# the live checkout's PYTHONPATH.
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
RUNTIME_SITE_PACKAGES = Path("/opt/perpetua/lib/python3.11/site-packages")
if RUNTIME_SITE_PACKAGES.is_dir() and str(RUNTIME_SITE_PACKAGES) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SITE_PACKAGES))

from perpetua.contracts.scene_layout import load_scene_layout


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    values = list(sys.argv[1:] if argv is None else argv)
    if "--" in values:
        values = values[values.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--sdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    return parser.parse_args(values)


def _sample(values: np.ndarray, origin: np.ndarray, voxel: float, positions: np.ndarray) -> np.ndarray:
    local = np.rint((positions - origin) / voxel).astype(int)
    local[:, 0] = np.clip(local[:, 0], 0, values.shape[2] - 1)
    local[:, 1] = np.clip(local[:, 1], 0, values.shape[1] - 1)
    local[:, 2] = np.clip(local[:, 2], 0, values.shape[0] - 1)
    return values[local[:, 2], local[:, 1], local[:, 0]]


def main(argv: list[str] | None = None) -> int:
    import bpy

    args = _arguments(argv)
    layout = load_scene_layout(args.layout)
    archive = np.load(args.sdf)
    room_id = str(archive["room_id"].item())
    room = layout.room_by_id(room_id)
    frames = np.arange(args.start_frame, args.end_frame + 1)
    positions: list[np.ndarray] = []
    for view in range(4):
        camera = bpy.data.objects.get(f"Camera_View{view}")
        if camera is None:
            raise ValueError(f"missing Camera_View{view}")
        samples = []
        for frame in frames:
            bpy.context.scene.frame_set(int(frame))
            samples.append(np.asarray(camera.matrix_world.translation, dtype=np.float64))
        positions.append(np.asarray(samples))
    samples = np.concatenate(positions, axis=0)
    room_membership = layout.actor_room_membership(samples)
    sdf = _sample(archive["values"], archive["origin"], float(archive["voxel_size"]), samples)
    report = {
        "room_id": room_id,
        "frames": [int(args.start_frame), int(args.end_frame)],
        "camera_count": 4,
        "inside_room": all(item == room_id for item in room_membership),
        "minimum_sdf_clearance_metres": float(np.min(sdf)),
        "finite_positions": bool(np.all(np.isfinite(samples))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report["inside_room"] and report["finite_positions"] and report["minimum_sdf_clearance_metres"] >= 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
