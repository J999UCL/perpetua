"""Validation and assembly of chunked render outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import RenderConfig
from .metadata import chunk_config, read_json, remove_path
from .video import VideoProgressCallback, encode_mpeg4

OBJECT_TABLE_NAME = "object-index-table.json"


def expected_camera_files(config: RenderConfig) -> set[str]:
    names = {"camera.npz"}
    if "object_index" in config.output_passes:
        names.add(OBJECT_TABLE_NAME)
    if config.encode_mpeg4:
        names.add("video.mp4")
    for frame in range(config.start_frame, config.end_frame + 1):
        if "rgb" in config.output_passes:
            names.add(f"{frame:04d}.jpg")
        if "depth" in config.output_passes:
            names.add(f"depth_{frame:04d}.npy")
        if "object_index" in config.output_passes:
            names.add(f"object_{frame:04d}.npy")
    return names


def validate_camera_directory(
    config: RenderConfig,
    camera_name: str,
    directory: Path,
    *,
    exact: bool = True,
) -> None:
    del camera_name
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    expected_shape = (config.height, config.width)
    for frame in range(config.start_frame, config.end_frame + 1):
        if "rgb" in config.output_passes:
            rgb_path = directory / f"{frame:04d}.jpg"
            if not rgb_path.is_file() or rgb_path.stat().st_size == 0:
                raise FileNotFoundError(rgb_path)
        arrays = []
        if "depth" in config.output_passes:
            arrays.append(
                (directory / f"depth_{frame:04d}.npy", np.dtype(np.float32))
            )
        if "object_index" in config.output_passes:
            arrays.append(
                (directory / f"object_{frame:04d}.npy", np.dtype(np.uint32))
            )
        for path, dtype in arrays:
            if not path.is_file():
                raise FileNotFoundError(path)
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != expected_shape or array.dtype != dtype:
                raise ValueError(
                    f"{path} must have shape {expected_shape} and dtype {dtype}; "
                    f"got {array.shape} {array.dtype}"
                )

    camera_path = directory / "camera.npz"
    if not camera_path.is_file():
        raise FileNotFoundError(camera_path)
    with np.load(camera_path, allow_pickle=False) as archive:
        expected = {
            "K": (config.frame_count, 3, 3),
            "T": (config.frame_count, 4, 4),
            "HW": (config.frame_count, 2),
        }
        if not set(expected).issubset(archive.files):
            raise ValueError(f"{camera_path} must contain K, T, and HW")
        for name, shape in expected.items():
            if archive[name].shape != shape:
                raise ValueError(
                    f"{camera_path}:{name} must have shape {shape}; "
                    f"got {archive[name].shape}"
                )
        intrinsics = np.asarray(archive["K"], dtype=np.float64)
        if not np.allclose(intrinsics, intrinsics[0], rtol=1e-7, atol=1e-7):
            raise ValueError(f"{camera_path} contains animated intrinsics")
        if not np.all(np.asarray(archive["HW"]) == (config.height, config.width)):
            raise ValueError(f"{camera_path} has inconsistent image dimensions")

    if "object_index" in config.output_passes:
        table_path = directory / OBJECT_TABLE_NAME
        if not table_path.is_file():
            raise FileNotFoundError(table_path)
        table = json.loads(table_path.read_text())
        if not isinstance(table, list) or not table or table[0] != "none":
            raise ValueError(
                f"{table_path} must be a non-empty list beginning with 'none'"
            )
    if config.encode_mpeg4:
        video_path = directory / "video.mp4"
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise FileNotFoundError(video_path)

    if exact:
        actual = {path.name for path in directory.iterdir()}
        expected = expected_camera_files(config)
        if actual != expected:
            raise ValueError(
                f"{directory} does not exactly match the render layout; "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )


def validate_camera_output(config: RenderConfig, camera_name: str) -> None:
    validate_camera_directory(
        config,
        camera_name,
        config.output_root / camera_name,
    )


def _load_camera_arrays(directory: Path) -> dict[str, np.ndarray]:
    with np.load(directory / "camera.npz", allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in ("K", "T", "HW")}


def _hardlink(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError as exc:
        raise RuntimeError(
            f"failed to hard-link accepted chunk output {source} to {destination}: {exc}"
        ) from exc


def assemble_camera(
    config: RenderConfig,
    camera_name: str,
    video_progress_callback: VideoProgressCallback | None = None,
) -> None:
    destination = config.output_root / camera_name
    if destination.exists():
        validate_camera_output(config, camera_name)
        return

    staging = config.output_root / f".{camera_name}.finalizing"
    remove_path(staging)
    staging.mkdir(parents=True)
    arrays: dict[str, list[np.ndarray]] = {"K": [], "T": [], "HW": []}
    object_table = None
    for start_frame, end_frame in config.chunks:
        chunk = chunk_config(config, start_frame, end_frame)
        source = chunk.output_root / camera_name
        if "object_index" in config.output_passes:
            current_table = read_json(source / OBJECT_TABLE_NAME)
            if object_table is None:
                object_table = current_table
            elif current_table != object_table:
                raise ValueError(
                    f"object index table changed between chunks for {camera_name}"
                )
        camera_arrays = _load_camera_arrays(source)
        for name, array in camera_arrays.items():
            arrays[name].append(array)
        for frame in range(start_frame, end_frame + 1):
            filenames = []
            if "rgb" in config.output_passes:
                filenames.append(f"{frame:04d}.jpg")
            if "depth" in config.output_passes:
                filenames.append(f"depth_{frame:04d}.npy")
            if "object_index" in config.output_passes:
                filenames.append(f"object_{frame:04d}.npy")
            for filename in filenames:
                _hardlink(source / filename, staging / filename)

    np.savez(
        staging / "camera.npz",
        **{name: np.concatenate(parts, axis=0) for name, parts in arrays.items()},
    )
    if "object_index" in config.output_passes:
        assert object_table is not None
        (staging / OBJECT_TABLE_NAME).write_text(
            json.dumps(object_table, indent=2) + "\n"
        )
    if config.encode_mpeg4:
        encode_mpeg4(
            ffmpeg_path=config.ffmpeg_path,
            directory=staging,
            camera_name=camera_name,
            start_frame=config.start_frame,
            frame_count=config.frame_count,
            fps=config.output_fps,
            quality=config.mpeg4_quality,
            progress_callback=video_progress_callback,
        )
    os.replace(staging, destination)


__all__ = [
    "OBJECT_TABLE_NAME",
    "assemble_camera",
    "expected_camera_files",
    "validate_camera_directory",
    "validate_camera_output",
]
