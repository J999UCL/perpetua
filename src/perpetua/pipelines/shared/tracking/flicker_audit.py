"""Read-only temporal diagnostics and visibility checks at suspected flicker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .visibility import evaluate_visibility, project_visibility_points


def _log(phase: str, **fields) -> None:
    print(json.dumps({"phase": phase, **fields}), flush=True)


def _save(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")


def _counts() -> dict:
    return {"transitions": 0, "visible_flashes": {str(n): 0 for n in (1, 2, 3)},
            "hidden_gaps": {str(n): 0 for n in (1, 2, 3)}}


def _short_runs(visible: np.ndarray, length: int):
    changes = visible[1:] != visible[:-1]
    if len(changes) <= length:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    runs = changes[:-length] & changes[length:]
    for offset in range(1, length):
        runs &= ~changes[offset:len(changes) - length + offset]
    before, tracks = np.nonzero(runs)
    return before + 1, tracks


def plan_flicker_audit(tracking_root: Path, output_root: Path) -> dict:
    """Select short-run contexts and all frames of 64 changing tracks per view."""
    tracking_root, output_root = Path(tracking_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((tracking_root / "tracking_manifest.json").read_text())
    annotations = tracking_root / manifest["annotations"]
    with np.load(tracking_root / "descriptors.npz", allow_pickle=False) as descriptors:
        object_names = descriptors["object_names"]
        categories = descriptors["categories"]
    tracks = np.load(annotations / "tracks_xyz.npy", mmap_mode="r", allow_pickle=False)
    frames, points = tracks.shape[:2]
    selection = np.zeros((len(manifest["camera_names"]), frames, points), dtype=bool)
    total, views, required = _counts(), [], {}
    _log("planning flicker checks", frames=frames, tracks=points)
    for view, camera in enumerate(manifest["camera_names"]):
        visible = np.load(annotations / str(view) / "visibility.npy", mmap_mode="r", allow_pickle=False)
        transitions = np.count_nonzero(visible[1:] != visible[:-1], axis=0)
        ranked = np.argsort(-transitions, kind="stable")
        ranked = ranked[transitions[ranked] > 0][:64]
        selection[view, :, ranked] = True
        counts = _counts()
        counts["transitions"] = int(transitions.sum())
        examples = []
        for length in (1, 2, 3):
            starts, ids = _short_runs(visible, length)
            states = visible[starts, ids]
            counts["visible_flashes"][str(length)] = int(states.sum())
            counts["hidden_gaps"][str(length)] = int(len(states) - states.sum())
            for offset in range(-1, length + 1):
                selection[view, starts + offset, ids] = True
            order = np.lexsort((starts, ids, -transitions[ids]))[:64]
            for index in order:
                track, start = int(ids[index]), int(starts[index])
                examples.append({
                    "track": track, "object_name": str(object_names[track]),
                    "category": int(categories[track]), "transitions": int(transitions[track]),
                    "start_frame": start, "end_frame": start + length - 1,
                    "length": length, "visible": bool(states[index]),
                })
        examples.sort(key=lambda item: (-item["transitions"], item["track"], item["start_frame"]))
        total["transitions"] += counts["transitions"]
        for kind in ("visible_flashes", "hidden_gaps"):
            for length in ("1", "2", "3"):
                total[kind][length] += counts[kind][length]
        required[camera] = np.flatnonzero(selection[view].any(axis=1)).tolist()
        views.append({
            "view": view, "camera": camera, "counts": counts,
            "selected_observations": int(selection[view].sum()),
            "ranked_tracks": [{"track": int(track), "object_name": str(object_names[track]),
                               "category": int(categories[track]), "transitions": int(transitions[track])}
                              for track in ranked],
            "short_run_examples": examples[:64],
        })
        _log("planned view", view=view, camera=camera, selected_observations=int(selection[view].sum()),
             transitions=counts["transitions"])
    plan = {
        "frames": frames, "tracks": points, "camera_names": manifest["camera_names"],
        "frame_indexing": "zero-based annotation frames", "counts": total, "views": views,
        "required_frames": required, "selected_observations": int(selection.sum()),
        "total_observations": int(selection.size),
        "selection_rule": "All internal runs of 1, 2, or 3 frames with previous/next context; all frames of the 64 highest-transition tracks per view with at least one transition.",
        "interpretation": "Short runs and frequent transitions are review flags, including possible genuine occlusions.",
    }
    np.savez(output_root / "selection.npz", selection=selection)
    _save(output_root / "temporal.json", plan)
    return plan


def _check_counts() -> dict:
    return {name: 0 for name in ("checked_observations", "saved_visible_expected_hidden",
                                "saved_hidden_expected_visible", "invalid_observations",
                                "depth_supported_observations", "window_excluded_observations")}


def _finite_numbers(values) -> list:
    return [float(value) if np.isfinite(value) else None for value in values]


def analyse_flicker_audit(
    tracking_root: Path, render_root: Path, layout_path: Path | None,
    plan_root: Path, output_root: Path,
) -> dict:
    """Compare selected exported labels against the fixed CPU visibility rule."""
    tracking_root, render_root = Path(tracking_root), Path(render_root)
    plan_root, output_root = Path(plan_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((tracking_root / "tracking_manifest.json").read_text())
    plan = json.loads((plan_root / "temporal.json").read_text())
    with np.load(plan_root / "selection.npz", allow_pickle=False) as archive:
        selection = archive["selection"]
    with np.load(tracking_root / "descriptors.npz", allow_pickle=False) as archive:
        object_names = archive["object_names"]
    annotations = tracking_root / manifest["annotations"]
    tracks = np.load(annotations / "tracks_xyz.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(annotations / "queries_xytv.npy", allow_pickle=False)
    windows = None
    if layout_path is not None:
        from .windows import WindowOcclusion
        windows = WindowOcclusion(Path(layout_path))
    frame_count, point_count = tracks.shape[:2]
    ever_visible = np.zeros(point_count, dtype=bool)
    query_visible = np.zeros(point_count, dtype=bool)
    totals, views, examples = _check_counts(), [], []
    _log("checking flicker candidates", selected_observations=plan["selected_observations"])
    for view, camera in enumerate(manifest["camera_names"]):
        visible = np.load(annotations / str(view) / "visibility.npy", mmap_mode="r", allow_pickle=False)
        ever_visible |= visible.any(axis=0)
        query_ids = np.flatnonzero(queries[:, 3] == view)
        query_frames = queries[query_ids, 2]
        usable_queries = np.isfinite(query_frames) & (query_frames >= 0) & (query_frames < frame_count)
        usable_queries &= query_frames == np.floor(query_frames)
        query_ids = query_ids[usable_queries]
        query_visible[query_ids] = visible[queries[query_ids, 2].astype(int), query_ids]
        counts = _check_counts()
        required = np.flatnonzero(selection[view].any(axis=1))
        if len(required):
            with np.load(render_root / camera / "camera.npz", allow_pickle=False) as archive:
                origins = archive["T"][:, :3, 3].astype(np.float32)
            object_table = json.loads((render_root / camera / "object-index-table.json").read_text())
            lookup = {name: index for index, name in enumerate(object_table)}
            expected_ids = np.asarray([lookup.get(str(name), 0) for name in object_names], dtype=np.uint32)
            fx, fy, cx, cy = np.load(annotations / str(view) / "intrinsics.npy", allow_pickle=False)
            intrinsics = np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            extrinsics = np.load(annotations / str(view) / "extrinsics_w2c.npy", mmap_mode="r", allow_pickle=False)
            for index, frame in enumerate(required):
                ids = np.flatnonzero(selection[view, frame])
                world = tracks[frame, ids]
                xy, z = project_visibility_points(world, intrinsics, extrinsics[frame])
                render_frame = manifest["timeline"]["start_frame"] + int(frame)
                depth = np.load(render_root / camera / f"depth_{render_frame:04d}.npy", mmap_mode="r", allow_pickle=False)
                objects = np.load(render_root / camera / f"object_{render_frame:04d}.npy", mmap_mode="r", allow_pickle=False)
                supported, valid = evaluate_visibility(xy, z, expected_ids[ids], depth, objects)
                valid &= np.isfinite(world).all(axis=1)
                blocked = np.zeros(len(ids), dtype=bool)
                if windows is not None:
                    active = np.flatnonzero(supported)
                    if len(active):
                        blocked[active] = windows.blocked(world[active], origins[frame])
                expected = supported & ~blocked
                saved = visible[frame, ids]
                false_visible = saved & ~expected & valid
                false_hidden = ~saved & expected & valid
                counts["checked_observations"] += len(ids)
                counts["saved_visible_expected_hidden"] += int(false_visible.sum())
                counts["saved_hidden_expected_visible"] += int(false_hidden.sum())
                counts["invalid_observations"] += int((~valid).sum())
                counts["depth_supported_observations"] += int(supported.sum())
                counts["window_excluded_observations"] += int(blocked.sum())
                for item in np.flatnonzero(false_visible | false_hidden | ~valid)[:max(0, 200 - len(examples))]:
                    neighbor_depth, neighbor_ids = [], []
                    if np.isfinite(xy[item]).all() and z[item] > 0:
                        column, row = np.floor(xy[item]).astype(int)
                        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                            x, y = np.clip(column + dx, 0, depth.shape[1] - 1), np.clip(row + dy, 0, depth.shape[0] - 1)
                            neighbor_depth.append(depth[y, x])
                            neighbor_ids.append(int(objects[y, x]))
                    examples.append({
                        "view": view, "camera": camera, "frame": int(frame), "render_frame": render_frame,
                        "track": int(ids[item]), "object_name": str(object_names[ids[item]]),
                        "saved_visible": bool(saved[item]), "expected_visible": bool(expected[item]),
                        "valid": bool(valid[item]), "depth_supported": bool(supported[item]),
                        "window_blocked": bool(blocked[item]), "world_xyz": _finite_numbers(world[item]),
                        "pixel_xy": _finite_numbers(xy[item]), "camera_z": _finite_numbers([z[item]])[0],
                        "expected_object_id": int(expected_ids[ids[item]]),
                        "neighbor_depths": _finite_numbers(neighbor_depth), "neighbor_object_ids": neighbor_ids,
                    })
                if (index + 1) % 30 == 0 or index + 1 == len(required):
                    _log("checked flicker frames", view=view, camera=camera, frame=int(frame),
                         completed=index + 1, total=len(required), **counts)
        for key, value in counts.items():
            totals[key] += value
        views.append({**plan["views"][view], "checks": counts})
    totals["query_not_visible"] = int((~query_visible).sum())
    totals["never_visible_tracks"] = int((~ever_visible).sum())
    failures = sum(totals[key] for key in (
        "saved_visible_expected_hidden", "saved_hidden_expected_visible", "invalid_observations",
        "query_not_visible", "never_visible_tracks",
    ))
    report = {
        "status": "failed" if failures else "passed", "frames": frame_count, "tracks": point_count,
        "temporal_counts": plan["counts"], "checks": totals, "views": views,
        "mismatch_examples": examples, "window_layout_provided": layout_path is not None,
        "coverage": {"selected_observations": totals["checked_observations"],
                     "total_observations": int(selection.size),
                     "fraction": totals["checked_observations"] / selection.size if selection.size else 0.0},
        "selection_rule": plan["selection_rule"],
        "interpretation": "Short runs are diagnostic. Consistency checks cover selected observations only and do not establish visual ground truth.",
        "visibility_rule": "Four surrounding pixels; matching object and finite positive depth in the same pixel; z <= depth + 0.005 + 0.001*z; exclude full window openings.",
    }
    _save(output_root / "report.json", report)
    _log("flicker audit complete", status=report["status"], **totals)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("tracking", "render", "plan", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args(argv)
    report = analyse_flicker_audit(args.tracking, args.render, args.layout, args.plan, args.output)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
