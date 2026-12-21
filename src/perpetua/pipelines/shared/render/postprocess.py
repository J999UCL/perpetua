"""Convert deferred Infinigen ground-truth EXRs outside Blender."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import OpenEXR

from perpetua.pipelines.shared.render.postprocess_protocol import (
    SCHEMA_VERSION,
)


def _load_single_channel(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = OpenEXR.InputFile(str(path))
    try:
        channel, channel_type = next(iter(image.header()["channels"].items()))
        dtype = np.float32 if str(channel_type.type) == "FLOAT" else np.uint8
        data = np.frombuffer(image.channel(channel, channel_type.type), dtype)
        window = image.header()["dataWindow"]
        shape = (
            window.max.y - window.min.y + 1,
            window.max.x - window.min.x + 1,
        )
        return data.reshape(shape)
    finally:
        image.close()


def _clean_camera_z_depth(
    camera_z: np.ndarray,
    clip_end: float,
) -> np.ndarray:
    result = np.asarray(camera_z, dtype=np.float32).copy()
    if result.ndim != 2:
        raise ValueError(f"depth must be 2D, got {result.shape}")
    if not np.isfinite(clip_end) or clip_end <= 0:
        raise ValueError("clip_end must be finite and positive")
    result[~np.isfinite(result) | (result >= clip_end)] = np.inf
    return result


def _atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def process_request(request_path: Path) -> None:
    request = json.loads(request_path.read_text())
    expected_keys = {
        "schema_version",
        "chunk_root",
        "camera_names",
        "start_frame",
        "end_frame",
        "width",
        "height",
        "clip_ends",
        "output_passes",
    }
    if set(request) != expected_keys:
        raise ValueError(f"postprocess request keys do not match the schema: {request}")
    if request.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported postprocess request schema: {request}")
    root = Path(request["chunk_root"]).resolve()
    camera_names = tuple(request["camera_names"])
    start_frame = int(request["start_frame"])
    end_frame = int(request["end_frame"])
    expected_shape = (int(request["height"]), int(request["width"]))
    clip_ends = request["clip_ends"]
    output_passes = tuple(request["output_passes"])
    if not camera_names or end_frame < start_frame:
        raise ValueError("postprocess request has an invalid camera or frame range")
    if not isinstance(clip_ends, dict) or set(clip_ends) != set(camera_names):
        raise ValueError("postprocess clip_ends must exactly match camera_names")
    if (
        not output_passes
        or len(set(output_passes)) != len(output_passes)
        or not set(output_passes).issubset({"depth", "object_index"})
    ):
        raise ValueError("postprocess output_passes must select depth or object_index")

    raw_paths = []
    output_paths = []
    for camera_name in camera_names:
        directory = root / camera_name
        with np.load(directory / "camera.npz", allow_pickle=False) as archive:
            intrinsics = np.asarray(archive["K"])
            hw = np.asarray(archive["HW"])
        frame_count = end_frame - start_frame + 1
        if intrinsics.shape != (frame_count, 3, 3):
            raise ValueError(
                f"{directory / 'camera.npz'} has invalid K shape {intrinsics.shape}"
            )
        if hw.shape != (frame_count, 2) or not np.all(hw == expected_shape):
            raise ValueError(
                f"{directory / 'camera.npz'} has invalid HW values or shape"
            )
        clip_end = float(clip_ends[camera_name])
        for frame in range(start_frame, end_frame + 1):
            depth_exr = directory / f"depth_{frame:04d}.exr"
            object_exr = directory / f"object_{frame:04d}.exr"
            if "depth" in output_passes:
                depth = _load_single_channel(depth_exr)
                if depth.shape != expected_shape:
                    raise ValueError(
                        f"raw depth EXR shape mismatch at {camera_name} frame {frame}: "
                        f"got {depth.shape}, expected {expected_shape}"
                    )
                depth_output = directory / f"depth_{frame:04d}.npy"
                _atomic_save(
                    depth_output,
                    _clean_camera_z_depth(depth, clip_end),
                )
                raw_paths.append(depth_exr)
                output_paths.append(depth_output)
            if "object_index" in output_passes:
                objects = _load_single_channel(object_exr)
                if objects.shape != expected_shape:
                    raise ValueError(
                        f"raw object EXR shape mismatch at {camera_name} frame {frame}: "
                        f"got {objects.shape}, expected {expected_shape}"
                    )
                object_output = directory / f"object_{frame:04d}.npy"
                _atomic_save(object_output, np.round(objects).astype(np.uint32))
                raw_paths.append(object_exr)
                output_paths.append(object_output)

    for path in output_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"postprocessing did not produce {path}")
    for path in raw_paths:
        path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    process_request(args.request.resolve())


if __name__ == "__main__":
    main()
