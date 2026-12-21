# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Transactional one-view-at-a-time TAPVid sequence publication."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from perpetua.pipelines.shared.tracking.tapvid_media import (
    _write_depth,
    _write_foreground_mask,
    write_jpeg_bytes_array,
)
from perpetua.pipelines.shared.tracking.tapvid_types import (
    QUERY_SELECTION_SEED,
    TAPVidValidationError,
    TAPVidView,
    _image_size,
    _integer,
    _queries_from_camera_arrays,
    _validate_extrinsics,
    _validate_intrinsics,
    _validate_tracks,
    _validate_visibility,
)

__all__ = ["TAPVidSequenceWriter", "write_tapvid_sequence"]


class TAPVidSequenceWriter:
    """Transactionally assemble a raw sequence, one numeric view at a time."""

    def __init__(
        self,
        sequence_root: str | Path,
        tracks_xyz: np.ndarray,
        *,
        view_count: int,
        image_size: tuple[int, int],
        query_seed: int = QUERY_SELECTION_SEED,
    ) -> None:
        tracks, frame_count, point_count = _validate_tracks(tracks_xyz)
        self.sequence_root = Path(sequence_root)
        self.view_count = _integer(view_count, "view_count")
        self.width, self.height = _image_size(image_size)
        self.query_seed = _integer(query_seed, "query_seed", minimum=0)
        self.frame_count = frame_count
        self.point_count = point_count
        if os.path.lexists(self.sequence_root):
            raise FileExistsError(self.sequence_root)
        self.sequence_root.parent.mkdir(parents=True, exist_ok=True)
        self._staging_root = self.sequence_root.parent / (
            f".{self.sequence_root.name}.tapvid-staging"
        )
        if os.path.lexists(self._staging_root):
            raise FileExistsError(
                f"incomplete TAPVid staging tree already exists: {self._staging_root}"
            )
        self._staging_root.mkdir(parents=False)
        self._next_view = 0
        self._closed = False
        np.save(
            self._staging_root / "tracks_xyz.npy",
            np.ascontiguousarray(tracks),
            allow_pickle=False,
        )

    def __enter__(self) -> TAPVidSequenceWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None and not self._closed:
            self.finalize()
        elif not self._closed:
            self.abort()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("TAPVid sequence writer is closed")

    def add_view(
        self,
        view_index: int,
        *,
        jpeg_paths: Iterable[str | Path],
        intrinsics: np.ndarray,
        extrinsics_w2c: np.ndarray,
        visibility: np.ndarray,
        depth: Any,
        foreground_mask: Any,
        prebuilt_depth_path: str | Path | None = None,
        prebuilt_foreground_mask_path: str | Path | None = None,
    ) -> None:
        """Validate and persist exactly one view before accepting the next."""

        self._require_open()
        index = _integer(view_index, "view_index", minimum=0)
        if index != self._next_view:
            raise TAPVidValidationError(
                f"views must be added in numeric order; expected {self._next_view}, "
                f"got {index}"
            )
        if index >= self.view_count:
            raise TAPVidValidationError(
                f"view_index {index} is outside configured view_count {self.view_count}"
            )
        label = f"view {index}"
        try:
            camera_intrinsics = _validate_intrinsics(intrinsics, label)
            camera_extrinsics = _validate_extrinsics(
                extrinsics_w2c, self.frame_count, label
            )
            visible = _validate_visibility(
                visibility, self.frame_count, self.point_count, label
            )
            view_root = self._staging_root / str(index)
            view_root.mkdir(parents=False, exist_ok=False)
            write_jpeg_bytes_array(
                view_root / "images_jpeg_bytes.npy",
                jpeg_paths,
                self.frame_count,
                image_size=(self.width, self.height),
            )
            np.save(
                view_root / "intrinsics.npy",
                np.ascontiguousarray(camera_intrinsics),
                allow_pickle=False,
            )
            np.save(
                view_root / "extrinsics_w2c.npy",
                np.ascontiguousarray(camera_extrinsics),
                allow_pickle=False,
            )
            np.save(
                view_root / "visibility.npy",
                np.ascontiguousarray(visible),
                allow_pickle=False,
            )
            if prebuilt_depth_path is None:
                _write_depth(
                    view_root / "depth.npy",
                    depth,
                    self.frame_count,
                    self.height,
                    self.width,
                )
            else:
                self._copy_array(
                    prebuilt_depth_path,
                    view_root / "depth.npy",
                    np.float32,
                    (self.frame_count, self.height, self.width),
                )
            if prebuilt_foreground_mask_path is None:
                _write_foreground_mask(
                    view_root / "foreground_mask.npy",
                    foreground_mask,
                    self.frame_count,
                    self.height,
                    self.width,
                )
            else:
                self._copy_array(
                    prebuilt_foreground_mask_path,
                    view_root / "foreground_mask.npy",
                    np.bool_,
                    (self.frame_count, self.height, self.width),
                )
        except BaseException:
            self.abort()
            raise
        self._next_view += 1

    @staticmethod
    def _copy_array(
        source: str | Path,
        destination: Path,
        dtype: np.dtype[Any] | type[Any],
        shape: tuple[int, ...],
    ) -> None:
        path = Path(source).expanduser().resolve()
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.dtype(dtype) or array.shape != shape:
            raise TAPVidValidationError(
                f"prebuilt array {path} must have shape {shape} and dtype "
                f"{np.dtype(dtype)}; got {array.shape} {array.dtype}"
            )
        del array
        shutil.copyfile(path, destination)

    def finalize(self) -> Path:
        """Generate seeded queries and publish the completed tree."""

        self._require_open()
        if self._next_view != self.view_count:
            self.abort()
            raise TAPVidValidationError(
                f"expected {self.view_count} views; received {self._next_view}"
            )
        try:
            tracks = np.load(
                self._staging_root / "tracks_xyz.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            intrinsics = []
            extrinsics = []
            visibilities = []
            for view_index in range(self.view_count):
                view_root = self._staging_root / str(view_index)
                intrinsics.append(
                    np.load(view_root / "intrinsics.npy", allow_pickle=False)
                )
                extrinsics.append(
                    np.load(
                        view_root / "extrinsics_w2c.npy",
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                )
                visibilities.append(
                    np.load(
                        view_root / "visibility.npy",
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                )
            queries = _queries_from_camera_arrays(
                tracks,
                visibilities,
                intrinsics,
                extrinsics,
                (self.width, self.height),
                self.query_seed,
            )
            np.save(
                self._staging_root / "queries_xytv.npy",
                queries,
                allow_pickle=False,
            )
            os.replace(self._staging_root, self.sequence_root)
        except BaseException:
            self.abort()
            raise
        self._closed = True
        return self.sequence_root

    def abort(self) -> None:
        """Remove the unpublished staging tree."""

        if not self._closed:
            shutil.rmtree(self._staging_root, ignore_errors=True)
            self._closed = True


def write_tapvid_sequence(
    sequence_root: str | Path,
    tracks_xyz: np.ndarray,
    views: Iterable[TAPVidView],
    *,
    view_count: int,
    image_size: tuple[int, int],
    query_seed: int = QUERY_SELECTION_SEED,
) -> Path:
    """Write an iterable of views without retaining more than one view's inputs."""

    writer = TAPVidSequenceWriter(
        sequence_root,
        tracks_xyz,
        view_count=view_count,
        image_size=image_size,
        query_seed=query_seed,
    )
    try:
        view_iterator = iter(views)
        for view_index in range(writer.view_count):
            try:
                view = next(view_iterator)
            except StopIteration as exc:
                raise TAPVidValidationError(
                    f"views contains fewer than {writer.view_count} entries"
                ) from exc
            if not isinstance(view, TAPVidView):
                raise TypeError("views must contain TAPVidView instances")
            writer.add_view(
                view_index,
                jpeg_paths=view.jpeg_paths,
                intrinsics=view.intrinsics,
                extrinsics_w2c=view.extrinsics_w2c,
                visibility=view.visibility,
                depth=view.depth,
                foreground_mask=view.foreground_mask,
            )
        try:
            next(view_iterator)
        except StopIteration:
            pass
        else:
            raise TAPVidValidationError(
                f"views contains more than {writer.view_count} entries"
            )
        return writer.finalize()
    except BaseException:
        writer.abort()
        raise
