# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Readers for local depth, object IDs, and synchronized render cameras."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["RenderLayout", "RenderSequence", "RenderView"]


@dataclass(frozen=True)
class RenderLayout:
    """Explicit filenames within each camera directory."""

    rgb_template: str = "{frame:04d}.jpg"
    depth_template: str = "depth_{frame:04d}.npy"
    object_template: str = "object_{frame:04d}.npy"
    camera_mode: Literal["per_frame", "stacked"] = "stacked"
    camera_template: str = "camera_{frame:04d}.npz"
    camera_filename: str = "camera.npz"
    object_table_filename: str = "object-index-table.json"

    def __post_init__(self) -> None:
        for name in (
            "rgb_template",
            "depth_template",
            "object_template",
            "camera_template",
        ):
            value = getattr(self, name)
            if "{frame" not in value:
                raise ValueError(f"{name} must contain a frame format field")
            try:
                value.format(frame=1)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"invalid {name}: {value!r}") from exc
        for name in ("camera_filename", "object_table_filename"):
            value = getattr(self, name)
            if not value or Path(value).name != value:
                raise ValueError(f"{name} must be a plain filename")
        if self.camera_mode not in ("per_frame", "stacked"):
            raise ValueError("camera_mode must be 'per_frame' or 'stacked'")


def _load_camera_archive(
    path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.integer]]:
    with np.load(path, allow_pickle=False) as archive:
        return (
            np.asarray(archive["K"], dtype=np.float64),
            np.asarray(archive["T"], dtype=np.float64),
            np.asarray(archive["HW"]),
        )


def _load_cameras(
    directory: Path,
    frames: tuple[int, ...],
    layout: RenderLayout,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.integer], str]:
    frame_count = len(frames)
    if layout.camera_mode == "per_frame":
        camera_paths = tuple(
            directory / layout.camera_template.format(frame=frame) for frame in frames
        )
        records = [_load_camera_archive(path) for path in camera_paths]
        intrinsics_stack = np.stack([record[0] for record in records])
        c2w = np.stack([record[1] for record in records])
        hw = np.stack([record[2] for record in records])
        source = f"per-frame camera files under {directory}"
    else:
        camera_path = directory / layout.camera_filename
        intrinsics_stack, c2w, hw = _load_camera_archive(camera_path)
        source = str(camera_path)

    if intrinsics_stack.shape != (frame_count, 3, 3):
        raise ValueError(
            f"{source} K must have shape {(frame_count, 3, 3)}; "
            f"got {intrinsics_stack.shape}"
        )
    if c2w.shape != (frame_count, 4, 4):
        raise ValueError(
            f"{source} T must have shape {(frame_count, 4, 4)}; got {c2w.shape}"
        )
    if hw.shape != (frame_count, 2):
        raise ValueError(
            f"{source} HW must have shape {(frame_count, 2)}; got {hw.shape}"
        )
    return intrinsics_stack, c2w, hw, source


@dataclass(frozen=True)
class RenderView:
    name: str
    directory: Path
    frames: tuple[int, ...]
    rgb_paths: tuple[Path, ...]
    depth_paths: tuple[Path, ...]
    object_paths: tuple[Path, ...]
    intrinsics: NDArray[np.float64]
    camera_to_world: NDArray[np.float64]
    image_hw: tuple[int, int]
    object_names: tuple[str, ...]

    @classmethod
    def load(
        cls,
        render_root: str | Path,
        name: str,
        frames: tuple[int, ...],
        layout: RenderLayout,
        *,
        require_object_maps: bool = True,
        include_rgb: bool = False,
    ) -> "RenderView":
        directory = Path(render_root).expanduser().resolve() / name
        rgb_paths = tuple(
            directory / layout.rgb_template.format(frame=f) for f in frames
        ) if include_rgb else ()
        depth_paths = tuple(
            directory / layout.depth_template.format(frame=f) for f in frames
        )
        object_paths = tuple(
            directory / layout.object_template.format(frame=f) for f in frames
        )
        intrinsics_stack, c2w, hw, _ = _load_cameras(
            directory, frames, layout
        )
        image_hw = (int(hw[0, 0]), int(hw[0, 1]))

        object_names: tuple[str, ...] = ()
        if require_object_maps:
            table_path = directory / layout.object_table_filename
            document = json.loads(table_path.read_text(encoding="utf-8"))
            object_names = tuple(document)

        # Infinigen's K uses image-boundary coordinates: an unshifted principal point
        # is (W / 2, H / 2). TAPVid uses integer pixel centres, so ingest it once as
        # ((W - 1) / 2, (H - 1) / 2). All downstream code uses this converted K.
        intrinsics = intrinsics_stack[0].copy()
        intrinsics[0, 2] -= 0.5
        intrinsics[1, 2] -= 0.5

        return cls(
            name=name,
            directory=directory,
            frames=frames,
            rgb_paths=rgb_paths,
            depth_paths=depth_paths,
            object_paths=object_paths,
            intrinsics=intrinsics,
            camera_to_world=c2w,
            image_hw=image_hw,
            object_names=object_names,
        )

    def frame_index(self, frame: int) -> int:
        index = frame - self.frames[0]
        if index < 0 or index >= len(self.frames) or self.frames[index] != frame:
            raise IndexError(f"frame {frame} is outside this render view")
        return index

    def object_id(self, object_name: str) -> int:
        try:
            return self.object_names.index(object_name)
        except ValueError as exc:
            raise KeyError(
                f"object {object_name!r} is absent from {self.name}'s object table"
            ) from exc

    def load_depth(self, frame: int) -> NDArray[np.float32]:
        result = np.load(self.depth_paths[self.frame_index(frame)], mmap_mode="r")
        if result.shape != self.image_hw or result.dtype != np.float32:
            raise ValueError(
                f"depth frame must be {self.image_hw} float32; got {result.shape} {result.dtype}"
            )
        return result

    def load_object_ids(self, frame: int) -> NDArray[np.integer]:
        result = np.load(self.object_paths[self.frame_index(frame)], mmap_mode="r")
        if result.shape != self.image_hw or result.dtype.kind not in "iu":
            raise ValueError(
                f"object frame must be {self.image_hw} integer; got {result.shape} {result.dtype}"
            )
        return result


@dataclass(frozen=True)
class RenderSequence:
    views: tuple[RenderView, ...]

    @classmethod
    def load(
        cls,
        render_root: str | Path,
        camera_names: tuple[str, ...],
        frames: tuple[int, ...],
        layout: RenderLayout | None = None,
        *,
        require_object_maps: bool = True,
        include_rgb: bool = False,
    ) -> "RenderSequence":
        resolved_layout = RenderLayout() if layout is None else layout
        views = tuple(
            RenderView.load(
                render_root,
                name,
                frames,
                resolved_layout,
                require_object_maps=require_object_maps,
                include_rgb=include_rgb,
            )
            for name in camera_names
        )
        if not views:
            raise ValueError("render sequence must contain at least one view")
        if len({view.image_hw for view in views}) != 1:
            raise ValueError("all views must have the same image dimensions")
        return cls(views)
