"""Assemble complete TAPVid datasets separately from tracking calculations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .tracking.inputs import load_tracking_inputs
from .tracking.manifest import _write_json
from .tracking.render_data import RenderSequence


def _depth_frames(view, frames):
    for frame in frames:
        depth = view.load_depth(frame)
        yield np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32, copy=False)


def _foreground_mask_frames(view, frames, actor_object_names):
    actor_ids = [i for i, name in enumerate(view.object_names) if name in actor_object_names]
    for frame in frames:
        yield np.isin(view.load_object_ids(frame), actor_ids)


def package_dataset(annotations_root, output_root, *, inputs_root=None,
                    render_root=None, media_root=None, progress_callback=None):
    """Link local annotations and pack generated media once, without decoding RGB.

    Use explicit render+inputs roots for fresh output, or an existing local
    TAPVid media root. All destinations must be on the same local filesystem.
    """
    annotations_root, output = Path(annotations_root), Path(output_root)
    manifest = json.loads((annotations_root / "tracking_manifest.json").read_text())
    annotations = annotations_root / manifest["annotations"]
    sequence = output / "sequence"
    sequence.mkdir(parents=True, exist_ok=False)
    for name in ("tracks_xyz.npy", "queries_xytv.npy"):
        os.link(annotations / name, sequence / name)
    inputs = None if inputs_root is None else load_tracking_inputs(inputs_root)
    frames = tuple(range(manifest["timeline"]["start_frame"], manifest["timeline"]["end_frame"] + 1))
    if media_root is None:
        if inputs is None or render_root is None:
            raise ValueError("fresh packaging requires render_root and inputs_root")
        render = RenderSequence.load(inputs.root, inputs.camera_names, frames)
        actor_names = frozenset((*inputs.actor_mesh_names, *inputs.actor_render_only_names))
    for index, camera in enumerate(manifest["camera_names"]):
        event = {"kind": "packaging", "phase": "packaging media", "completed": index, "total": len(manifest["camera_names"]), "camera": camera}
        print(json.dumps(event), flush=True)
        if progress_callback:
            progress_callback(event)
        destination = sequence / str(index)
        destination.mkdir()
        for name in ("intrinsics.npy", "extrinsics_w2c.npy", "visibility.npy"):
            os.link(annotations / str(index) / name, destination / name)
        if media_root is not None:
            for name in ("images_jpeg_bytes.npy", "depth.npy", "foreground_mask.npy"):
                os.link(Path(media_root) / str(index) / name, destination / name)
            continue
        images = np.empty(len(frames), dtype=object)
        view = render.views[index]
        height, width = view.image_hw
        depth = np.lib.format.open_memmap(destination / "depth.npy", mode="w+", dtype=np.float32,
                                         shape=(len(frames), height, width))
        foreground = np.lib.format.open_memmap(destination / "foreground_mask.npy", mode="w+", dtype=bool,
                                              shape=(len(frames), height, width))
        actor_ids = [i for i, name in enumerate(view.object_names) if name in actor_names]
        for t, frame in enumerate(frames):
            images[t] = np.fromfile(Path(render_root) / camera / f"{frame:04d}.jpg", dtype=np.uint8)
            values = view.load_depth(frame)
            depth[t] = np.where(np.isfinite(values) & (values > 0), values, 0)
            foreground[t] = np.isin(view.load_object_ids(frame), actor_ids)
            if t % 32 == 0:
                print(json.dumps({**event, "frame": frame}), flush=True)
        np.save(destination / "images_jpeg_bytes.npy", images, allow_pickle=True)
        depth.flush()
        foreground.flush()
        del depth, foreground, images
    _write_json(output / "dataset_manifest.json", {
        "schema_version": 1, "status": "complete", "format": "tapvid-3d",
        "sequence": "sequence", "annotations": str(annotations_root),
        "source": manifest.get("source", {}), "timeline": manifest["timeline"],
        "camera_names": manifest["camera_names"], "points": manifest["points"],
    })
    print(json.dumps({"kind": "packaging", "phase": "package complete", "output": str(output)}), flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--render-package", type=Path)
    source.add_argument("--media-root", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args(argv)
    package_dataset(args.annotations, args.output_root, inputs_root=args.inputs,
                    render_root=args.render_package, media_root=args.media_root)
    return 0
