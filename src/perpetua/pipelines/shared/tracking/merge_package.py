"""Select usable tracks and write annotation arrays without touching media."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .geometry import c2w_to_w2c
from .manifest import SHARD_SCHEMA_VERSION, _load_candidate_context, _write_json
from .render_data import RenderSequence
from .tapvid_types import _queries_from_camera_arrays
from .types import PointCategory

MERGE_FRAME_CHUNK = 32


def _selected_candidate_indices(table, ever_visible, actor_target):
    environment = np.flatnonzero((table.categories != PointCategory.ACTOR) & ever_visible)
    actors = np.flatnonzero((table.categories == PointCategory.ACTOR) & ever_visible)[:actor_target]
    return np.sort(np.concatenate((environment, actors)))


def _load_shards(root, config, candidate_id):
    shards = []
    for path in sorted((root / "shards").iterdir()):
        if path.is_dir() and path.name.isdigit():
            document = json.loads((path / "manifest.json").read_text())
            if document["schema_version"] != SHARD_SCHEMA_VERSION or document["candidate_id"] != candidate_id:
                raise ValueError(f"shard belongs to different tracking inputs: {path}")
            shards.append((path, document))
    frames = tuple(frame for _, record in shards for frame in record["frames"])
    if frames != config.frames:
        raise ValueError("tracking shards do not cover the requested frames")
    return shards


def merge_and_package(work_root, output_root, *, cleanup_work_arrays=True,
                      progress_callback=None, render=None):
    """Publish annotations only; full TAPVid assembly is a separate package stage."""
    root, table, metadata, config, layout = _load_candidate_context(work_root)
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    annotations = output / "annotations"
    annotations.mkdir()
    shards = _load_shards(root, config, metadata["candidate_id"])
    views = len(config.camera_names)
    invalid = np.zeros(len(table), dtype=bool)
    ever_visible = np.zeros(len(table), dtype=bool)
    loaded = []
    for path, record in shards:
        invalid |= np.load(path / "invalid_tracks.npy", allow_pickle=False)
        visibility = [np.load(path / f"visibility_{v}.npy", mmap_mode="r") for v in range(views)]
        for values in visibility:
            ever_visible |= values.any(axis=0)
        loaded.append((record, np.load(path / "tracks_xyz.npy", mmap_mode="r"), visibility))
    selected = _selected_candidate_indices(table, ever_visible & ~invalid, metadata["actor_target_count"])
    selected_table = table.take(selected)
    selected_table.save(output / "descriptors.npz", {"candidate_id": metadata["candidate_id"], "selected_count": len(selected)})
    np.save(output / "selected_indices.npy", selected, allow_pickle=False)
    tracks = np.lib.format.open_memmap(annotations / "tracks_xyz.npy", mode="w+", dtype=np.float32,
                                      shape=(config.frame_count, len(selected), 3))
    merged_visibility = []
    for view in range(views):
        (annotations / str(view)).mkdir()
        merged_visibility.append(np.lib.format.open_memmap(
            annotations / str(view) / "visibility.npy", mode="w+", dtype=bool,
            shape=(config.frame_count, len(selected))))
    if progress_callback:
        progress_callback({"kind": "tracking", "phase": "merging annotations", "completed": 0, "total": config.frame_count})
    offset = 0
    for record, source_tracks, source_visibility in loaded:
        count = len(record["frames"])
        for start in range(0, count, MERGE_FRAME_CHUNK):
            stop = min(count, start + MERGE_FRAME_CHUNK)
            target = slice(offset + start, offset + stop)
            tracks[target] = source_tracks[start:stop][:, selected]
            for view in range(views):
                merged_visibility[view][target] = source_visibility[view][start:stop][:, selected]
            if progress_callback:
                progress_callback({"kind": "tracking", "phase": "merging annotations", "completed": offset + stop, "total": config.frame_count})
        offset += count
    if render is None:
        render = RenderSequence.load(metadata["paths"]["render_root"], config.camera_names, config.frames, layout)
    intrinsics, extrinsics = [], []
    for view, camera in enumerate(render.views):
        k = camera.intrinsics
        intrinsics.append(np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=np.float32))
        extrinsics.append(np.stack([c2w_to_w2c(t) for t in camera.camera_to_world]).astype(np.float32))
        np.save(annotations / str(view) / "intrinsics.npy", intrinsics[-1])
        np.save(annotations / str(view) / "extrinsics_w2c.npy", extrinsics[-1])
    if progress_callback:
        progress_callback({"kind": "tracking", "phase": "selecting queries"})
    height, width = render.views[0].image_hw
    queries = _queries_from_camera_arrays(tracks, merged_visibility, intrinsics, extrinsics,
                                         (width, height), config.seed)
    np.save(annotations / "queries_xytv.npy", queries, allow_pickle=False)
    tracks.flush()
    for values in merged_visibility:
        values.flush()
    audit = {
        "status": "complete", "visibility_method": metadata["visibility_method"],
        "candidate_id": metadata["candidate_id"], "points": len(selected),
        "frames": config.frame_count, "views": views,
        "actor_points": int(np.count_nonzero(selected_table.categories == PointCategory.ACTOR)),
        "environment_points": int(np.count_nonzero(selected_table.categories != PointCategory.ACTOR)),
        "invalid_tracks": int(invalid.sum()),
        "never_visible_tracks": int(np.count_nonzero(~ever_visible & ~invalid)),
        "window_rejections": sum(r.get("window_rejections", 0) for _, r in shards),
        "timings": {key: sum(r.get("timings_seconds", {}).get(key, 0) for _, r in shards)
                    for key in {k for _, r in shards for k in r.get("timings_seconds", {})}},
    }
    _write_json(output / "tracking_manifest.json", {
        "schema_version": 2, "format": "perpetua-tracking-annotations-v1", "status": "complete",
        "annotations": "annotations", "source": metadata.get("source", {}),
        "timeline": {"start_frame": config.start_frame, "end_frame": config.end_frame, "fps": config.fps},
        "camera_names": list(config.camera_names), "image_hw": [height, width], **audit,
    })
    _write_json(output / "audit.json", audit)
    _write_json(root / "audit" / "final_export.json", audit)
    # Release local memory maps before removing optional stage checkpoints.
    del tracks, merged_visibility, loaded, source_tracks, source_visibility
    if cleanup_work_arrays:
        shutil.rmtree(root / "shards")
    return output
