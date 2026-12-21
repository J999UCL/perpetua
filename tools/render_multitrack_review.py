#!/usr/bin/env python3
"""Save all tracks using the TAPVid reviewer's depth clouds and camera layout."""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-tool-dir", type=Path, required=True)
    parser.add_argument("--depth-stride", type=int, default=1)
    parser.add_argument("--highlight-track", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.review_tool_dir.resolve()))
    from track_review_data import camera_centers, jpeg_bytes, load_source, project
    from track_review_rerun import (
        INVISIBLE,
        MAGENTA,
        PAINT,
        SCENE_RADIUS_M,
        TRACK_RADIUS_M,
        VISIBLE,
        blueprint,
        depth_file,
        load_depth,
        sample_cloud,
        sdk,
    )

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.depth_stride < 1:
        raise ValueError("Depth stride must be positive")
    started = time.monotonic()
    print(f"Loading {args.sequence_dir}", flush=True)
    data = load_source(args.sequence_dir)
    selected = args.highlight_track
    if selected is not None and not 0 <= selected < data.num_tracks:
        raise ValueError(f"Highlight track must be in [0, {data.num_tracks})")
    rr = sdk()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("perpetua_multitrack_review")
    rec.save(args.output, default_blueprint=blueprint(data, 30, selected or 0))
    print(f"Writing {data.num_tracks} tracks, {data.num_frames} frames, "
          f"{data.num_views} views to {args.output}", flush=True)
    try:
        rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rec.log("/legend", rr.TextDocument(
            "All tracks: blue in 3D. RGB overlays: green = visible, red = occluded.\n"
            "Pick a point to inspect its track_id. Visibility is read from the annotations.\n"
            "Depth clouds use the TAPVid reviewer settings; no visibility rays are drawn."
        ), static=True)
        for t, points in enumerate(data.tracks):
            if t % 25 == 0:
                print(f"3D tracks: frame {t}/{data.num_frames}", flush=True)
            rec.set_time("frame", sequence=t)
            valid = np.isfinite(points).all(axis=1)
            rec.log("/tracks/points", rr.Points3D(
                points[valid], colors=PAINT[None], radii=TRACK_RADIUS_M,
            ), rr.AnyValues(track_id=np.flatnonzero(valid)))
            if selected is not None:
                point = points[selected:selected + 1]
                rec.log("/tracked", rr.Points3D(
                    point if valid[selected] else np.empty((0, 3)),
                    colors=MAGENTA, radii=TRACK_RADIUS_M,
                ))

        for v in range(data.num_views):
            view = args.sequence_dir / str(v)
            print(f"Loading camera {v} RGB and depth", flush=True)
            images = np.load(view / "images_jpeg_bytes.npy", allow_pickle=True)
            depth = load_depth(depth_file(view))
            rec.log(f"/cameras/{v}/pose/image", rr.Pinhole(
                focal_length=data.intrinsics[v, :2],
                principal_point=data.intrinsics[v, 2:] + .5,
                resolution=data.image_wh[v], camera_xyz=rr.ViewCoordinates.RDF,
                image_plane_distance=.08,
            ), static=True)
            for t, raw in enumerate(images):
                if t % 25 == 0:
                    print(f"Camera {v}: frame {t}/{data.num_frames}; "
                          f"elapsed {time.monotonic() - started:.1f}s", flush=True)
                rec.set_time("frame", sequence=t)
                encoded = jpeg_bytes(raw)
                rec.log(f"/views/{v}/rgb", rr.EncodedImage(
                    contents=encoded, media_type="image/jpeg"))
                pose = data.w2c[v, t]
                rec.log(f"/cameras/{v}/pose", rr.Transform3D(
                    translation=camera_centers(pose), mat3x3=pose[:3, :3].T))
                with Image.open(io.BytesIO(encoded)) as image:
                    rgb = np.asarray(image.convert("RGB"))
                cloud, colors = sample_cloud(
                    depth[t], rgb, data.intrinsics[v], pose, args.depth_stride,
                    2.0 if args.sequence_dir.parent.name == "droid" else 20.0,
                )
                rec.log(f"/scene/{v}", rr.Points3D(
                    cloud, colors=colors, radii=SCENE_RADIUS_M))
                xy, _, inside = project(
                    data.tracks[t], np.broadcast_to(pose, (data.num_tracks, 4, 4)),
                    data.intrinsics[v], data.image_wh[v],
                )
                for name, mask, color in (
                    ("visible", inside & data.visibility[v, t], VISIBLE),
                    ("occluded", inside & ~data.visibility[v, t], INVISIBLE),
                ):
                    rec.log(f"/views/{v}/{name}", rr.Points2D(
                        xy[mask] + .5, colors=color, radii=rr.Radius.ui_points(1.5),
                        draw_order=10,
                    ), rr.AnyValues(track_id=np.flatnonzero(mask)))
                if selected is not None:
                    marker = xy[selected:selected + 1] + .5 if inside[selected] else np.empty((0, 2))
                    rec.log(f"/views/{v}/highlight_outline", rr.Points2D(
                        marker, colors=[255, 255, 255], radii=rr.Radius.ui_points(5), draw_order=20))
                    rec.log(f"/views/{v}/highlight", rr.Points2D(
                        marker, colors=VISIBLE if data.visibility[v, t, selected] else INVISIBLE,
                        radii=rr.Radius.ui_points(3.5), draw_order=21,
                    ), rr.AnyValues(track_id=[selected] if inside[selected] else []))
            del images, depth
            rec.flush(timeout_sec=120)
            print(f"Camera {v} complete", flush=True)
        rec.flush(timeout_sec=120)
    finally:
        rec.disconnect()
    print(f"Complete: {args.output} ({args.output.stat().st_size / 1024**3:.2f} GiB), "
          f"{time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Render failed: {exc}", file=sys.stderr, flush=True)
        raise
