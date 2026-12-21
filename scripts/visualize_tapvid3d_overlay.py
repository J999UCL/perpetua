#!/usr/bin/env python3
"""Render point-only overlays from a raw TAPVid-3D sequence."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

CATEGORY_COLORS_BGR = {
    0: np.array((0, 255, 255), dtype=np.uint8),
    1: np.array((255, 255, 0), dtype=np.uint8),
    2: np.array((0, 255, 0), dtype=np.uint8),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_root", type=Path)
    parser.add_argument("descriptor_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--view-id", default="0")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--point-radius", type=int, default=1)
    parser.add_argument("--encoder", default="h264_nvenc")
    return parser.parse_args()


def _point_offsets(radius: int) -> tuple[tuple[int, int], ...]:
    if radius < 0:
        raise ValueError("point radius must be non-negative")
    return tuple(
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    )


def main() -> int:
    args = parse_args()
    root = args.sequence_root.resolve()
    view_root = root / args.view_id
    output = args.output_path.resolve()
    temporary = output.with_name(f".{output.stem}.tmp{output.suffix}")
    if output.exists() or temporary.exists():
        raise FileExistsError(output if output.exists() else temporary)

    tracks = np.load(root / "tracks_xyz.npy", mmap_mode="r", allow_pickle=False)
    visibility = np.load(
        view_root / "visibility.npy", mmap_mode="r", allow_pickle=False
    )
    intrinsics = np.load(view_root / "intrinsics.npy", allow_pickle=False)
    extrinsics = np.load(
        view_root / "extrinsics_w2c.npy", mmap_mode="r", allow_pickle=False
    )
    images = np.load(view_root / "images_jpeg_bytes.npy", allow_pickle=True)
    with np.load(args.descriptor_path, allow_pickle=False) as archive:
        categories = np.asarray(archive["categories"])

    frame_count, point_count = visibility.shape
    if tracks.shape != (frame_count, point_count, 3):
        raise ValueError(f"track shape mismatch: {tracks.shape}")
    if extrinsics.shape != (frame_count, 4, 4):
        raise ValueError(f"camera shape mismatch: {extrinsics.shape}")
    if images.shape != (frame_count,) or categories.shape != (point_count,):
        raise ValueError("image or category shape mismatch")

    first_image = cv2.imdecode(
        np.asarray(images[0], dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if first_image is None:
        raise ValueError("could not decode the first JPEG frame")
    height, width = first_image.shape[:2]
    fx, fy, cx, cy = (float(value) for value in intrinsics)
    offsets = _point_offsets(args.point_radius)
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        args.encoder,
        "-preset",
        "p6",
        "-tune",
        "hq",
        "-rc",
        "vbr",
        "-cq",
        "18",
        "-b:v",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    if encoder.stdin is None:
        raise RuntimeError("ffmpeg stdin was not created")

    try:
        for frame_index in range(frame_count):
            frame = cv2.imdecode(
                np.asarray(images[frame_index], dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if frame is None or frame.shape != (height, width, 3):
                raise ValueError(f"could not decode frame {frame_index}")

            world = np.asarray(tracks[frame_index], dtype=np.float64)
            transform = np.asarray(extrinsics[frame_index], dtype=np.float64)
            camera = world @ transform[:3, :3].T + transform[:3, 3]
            depth = camera[:, 2]
            divisor = np.where(np.abs(depth) > 1e-12, depth, 1.0)
            projected_x = fx * camera[:, 0] / divisor + cx
            projected_y = fy * camera[:, 1] / divisor + cy
            visible = np.array(visibility[frame_index], dtype=bool, copy=True)
            visible &= depth > 0
            visible &= (projected_x >= -0.5) & (projected_x < width - 0.5)
            visible &= (projected_y >= -0.5) & (projected_y < height - 0.5)
            pixels_x = np.floor(projected_x + 0.5).astype(np.int32)
            pixels_y = np.floor(projected_y + 0.5).astype(np.int32)

            for category, color in CATEGORY_COLORS_BGR.items():
                selected = visible & (categories == category)
                if not np.any(selected):
                    continue
                base_x = pixels_x[selected]
                base_y = pixels_y[selected]
                for offset_x, offset_y in offsets:
                    target_x = base_x + offset_x
                    target_y = base_y + offset_y
                    valid = (
                        (target_x >= 0)
                        & (target_x < width)
                        & (target_y >= 0)
                        & (target_y < height)
                    )
                    frame[target_y[valid], target_x[valid]] = color

            encoder.stdin.write(frame.tobytes())
            if (frame_index + 1) % 300 == 0:
                print(f"overlay {frame_index + 1}/{frame_count}", flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
        os.replace(temporary, output)
    except BaseException:
        if encoder.stdin and not encoder.stdin.closed:
            encoder.stdin.close()
        encoder.wait()
        temporary.unlink(missing_ok=True)
        raise

    print(f"overlay complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
