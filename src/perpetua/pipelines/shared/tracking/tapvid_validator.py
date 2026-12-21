# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Strict validation for published raw multi-view TAPVid sequence trees."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from perpetua.pipelines.shared.tracking.tapvid_media import (
    _validate_jpeg_entry,
)
from perpetua.pipelines.shared.tracking.tapvid_types import (
    FORBIDDEN_RAW_NAME_TOKENS,
    FORBIDDEN_RAW_SUFFIXES,
    QUERY_SELECTION_SEED,
    ROOT_ARRAY_FILES,
    VIEW_ARRAY_FILES,
    TAPVidSequenceInfo,
    TAPVidValidationError,
    _image_size,
    _integer,
    _queries_from_camera_arrays,
    _require_ndarray,
    _validate_extrinsics,
    _validate_intrinsics,
    _validate_tracks,
    _validate_visibility,
)

__all__ = ["validate_tapvid_sequence"]


def _require_plain_file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise TAPVidValidationError(f"expected a regular file: {path}")


def _require_plain_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise TAPVidValidationError(f"expected a regular directory: {path}")


def _require_exact_entries(path: Path, expected: set[str], label: str) -> None:
    actual = {entry.name for entry in path.iterdir()}
    if actual != expected:
        missing = sorted(expected - actual)
        extras = sorted(actual - expected)
        raise TAPVidValidationError(
            f"{label} layout mismatch; missing={missing}, extras={extras}"
        )


def _assert_no_forbidden_files(sequence_root: Path) -> None:
    offenders = []
    for path in sequence_root.rglob("*"):
        if not path.is_file():
            continue
        lowered = path.name.lower()
        if path.suffix.lower() in FORBIDDEN_RAW_SUFFIXES or any(
            token in lowered for token in FORBIDDEN_RAW_NAME_TOKENS
        ):
            offenders.append(str(path.relative_to(sequence_root)))
    if offenders:
        raise TAPVidValidationError(
            f"forbidden files in raw TAPVid tree: {sorted(offenders)}"
        )


def _load_npy(path: Path, *, mmap: bool = False, pickle: bool = False) -> np.ndarray:
    _require_plain_file(path)
    try:
        return np.load(
            path,
            mmap_mode="r" if mmap else None,
            allow_pickle=pickle,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise TAPVidValidationError(f"could not load NPY array {path}: {exc}") from exc


def _validate_jpeg_array_file(
    path: Path,
    *,
    frame_count: int,
    image_size: tuple[int, int],
    validate_payloads: bool,
    label: str,
) -> None:
    _require_plain_file(path)
    if not isinstance(validate_payloads, (bool, np.bool_)):
        raise TypeError("validate_jpeg_payloads must be a boolean")
    if validate_payloads:
        images = _load_npy(path, pickle=True)
        if images.dtype != np.dtype(object) or images.shape != (frame_count,):
            raise TAPVidValidationError(
                f"{label} images_jpeg_bytes must have shape {(frame_count,)} "
                f"and dtype object; got {images.shape}, {images.dtype}"
            )
        for frame_index, image in enumerate(images):
            _validate_jpeg_entry(
                image,
                f"{label} JPEG frame {frame_index}",
                image_size,
            )
        return

    try:
        with path.open("rb") as file:
            version = np.lib.format.read_magic(file)
            shape, _, dtype = np.lib.format._read_array_header(file, version)
    except (OSError, TypeError, ValueError) as exc:
        raise TAPVidValidationError(f"could not read NPY header {path}: {exc}") from exc
    if np.dtype(dtype) != np.dtype(object) or shape != (frame_count,):
        raise TAPVidValidationError(
            f"{label} images_jpeg_bytes must have shape {(frame_count,)} "
            f"and dtype object; got {shape}, {dtype}"
        )


def _validate_queries(
    queries_xytv: object,
    *,
    frame_count: int,
    point_count: int,
    view_count: int,
    image_size: tuple[int, int],
    visibilities: Sequence[np.ndarray],
    expected_queries: np.ndarray,
) -> None:
    queries = _require_ndarray(
        queries_xytv,
        "queries_xytv",
        dtype=np.float32,
        shape=(point_count, 4),
    )
    if not np.isfinite(queries).all():
        raise TAPVidValidationError("queries_xytv must contain only finite values")
    width, height = image_size
    for point_index, query in enumerate(queries):
        x, y, frame_value, view_value = query
        frame_index = int(frame_value)
        view_index = int(view_value)
        if frame_value != frame_index or view_value != view_index:
            raise TAPVidValidationError(
                f"query {point_index} has non-integer frame/view values"
            )
        if not (0 <= frame_index < frame_count and 0 <= view_index < view_count):
            raise TAPVidValidationError(
                f"query {point_index} is outside the frame/view range"
            )
        if not (-0.5 <= x < width - 0.5 and -0.5 <= y < height - 0.5):
            raise TAPVidValidationError(
                f"query {point_index} is outside TAPVid pixel bounds"
            )
        if not visibilities[view_index][frame_index, point_index]:
            raise TAPVidValidationError(
                f"query {point_index} does not select a visible frame/view pair"
            )
    if not np.array_equal(queries[:, 2:], expected_queries[:, 2:]):
        raise TAPVidValidationError(
            "queries_xytv frame/view choices do not match deterministic query selection"
        )
    if not np.allclose(queries[:, :2], expected_queries[:, :2], rtol=1e-6, atol=1e-4):
        raise TAPVidValidationError(
            "queries_xytv pixel coordinates do not match saved tracks and cameras"
        )


def validate_tapvid_sequence(
    sequence_root: str | Path,
    *,
    frame_count: int | None = None,
    point_count: int | None = None,
    view_count: int | None = None,
    image_size: tuple[int, int] | None = None,
    query_seed: int = QUERY_SELECTION_SEED,
    validate_jpeg_payloads: bool = True,
) -> TAPVidSequenceInfo:
    """Validate arrays, JPEG payloads, queries, and the exact numeric-view tree."""

    root = Path(sequence_root)
    _require_plain_directory(root)
    _assert_no_forbidden_files(root)

    if view_count is None:
        numeric_views = sorted(
            int(entry.name)
            for entry in root.iterdir()
            if entry.is_dir()
            and entry.name.isdigit()
            and str(int(entry.name)) == entry.name
        )
        if not numeric_views or numeric_views != list(range(len(numeric_views))):
            raise TAPVidValidationError(
                "view directories must be contiguous canonical integers starting at 0"
            )
        expected_view_count = len(numeric_views)
    else:
        expected_view_count = _integer(view_count, "view_count")
    expected_views = {str(index) for index in range(expected_view_count)}
    _require_exact_entries(
        root,
        set(ROOT_ARRAY_FILES) | expected_views,
        "sequence root",
    )
    for view_name in expected_views:
        _require_plain_directory(root / view_name)

    tracks = _load_npy(root / "tracks_xyz.npy", mmap=True)
    tracks, actual_frames, actual_points = _validate_tracks(tracks)
    if frame_count is not None and actual_frames != _integer(
        frame_count, "frame_count"
    ):
        raise TAPVidValidationError(
            f"tracks_xyz has {actual_frames} frames, expected {frame_count}"
        )
    if point_count is not None and actual_points != _integer(
        point_count, "point_count"
    ):
        raise TAPVidValidationError(
            f"tracks_xyz has {actual_points} points, expected {point_count}"
        )

    requested_size = _image_size(image_size) if image_size is not None else None
    resolved_size: tuple[int, int] | None = None
    intrinsics: list[np.ndarray] = []
    extrinsics: list[np.ndarray] = []
    visibilities: list[np.ndarray] = []
    visible_any = np.zeros(actual_points, dtype=bool)

    for view_index in range(expected_view_count):
        view_root = root / str(view_index)
        _require_exact_entries(view_root, set(VIEW_ARRAY_FILES), f"view {view_index}")
        camera_intrinsics = _validate_intrinsics(
            _load_npy(view_root / "intrinsics.npy"), f"view {view_index}"
        )
        camera_extrinsics = _validate_extrinsics(
            _load_npy(view_root / "extrinsics_w2c.npy", mmap=True),
            actual_frames,
            f"view {view_index}",
        )
        visible = _validate_visibility(
            _load_npy(view_root / "visibility.npy", mmap=True),
            actual_frames,
            actual_points,
            f"view {view_index}",
        )
        depth = _load_npy(view_root / "depth.npy", mmap=True)
        if depth.dtype != np.dtype(np.float32) or depth.ndim != 3:
            raise TAPVidValidationError(
                f"view {view_index} depth must be a 3D float32 array"
            )
        if (
            depth.shape[0] != actual_frames
            or depth.shape[1] == 0
            or depth.shape[2] == 0
        ):
            raise TAPVidValidationError(
                f"view {view_index} depth has invalid shape {depth.shape}"
            )
        current_size = (depth.shape[2], depth.shape[1])
        if requested_size is not None and current_size != requested_size:
            raise TAPVidValidationError(
                f"view {view_index} depth image size is {current_size}, "
                f"expected {requested_size}"
            )
        if resolved_size is None:
            resolved_size = current_size
        elif current_size != resolved_size:
            raise TAPVidValidationError("all views must use the same depth image size")
        _validate_jpeg_array_file(
            view_root / "images_jpeg_bytes.npy",
            frame_count=actual_frames,
            image_size=current_size,
            validate_payloads=validate_jpeg_payloads,
            label=f"view {view_index}",
        )
        for frame_index in range(actual_frames):
            frame = depth[frame_index]
            if not np.isfinite(frame).all():
                raise TAPVidValidationError(
                    f"view {view_index} depth frame {frame_index} is non-finite"
                )
            if np.any(frame < 0.0):
                raise TAPVidValidationError(
                    f"view {view_index} depth frame {frame_index} is negative"
                )

        foreground_mask = _load_npy(view_root / "foreground_mask.npy", mmap=True)
        if (
            foreground_mask.dtype != np.dtype(np.bool_)
            or foreground_mask.shape != depth.shape
        ):
            raise TAPVidValidationError(
                f"view {view_index} foreground_mask must have shape {depth.shape} "
                f"and dtype bool; got {foreground_mask.shape}, {foreground_mask.dtype}"
            )

        visible_any |= np.any(visible, axis=0)
        intrinsics.append(camera_intrinsics)
        extrinsics.append(camera_extrinsics)
        visibilities.append(visible)

    if not visible_any.all():
        raise TAPVidValidationError(
            f"{int((~visible_any).sum())} tracks are never visible"
        )
    if resolved_size is None:  # pragma: no cover - view_count is positive
        raise AssertionError("image size was not resolved")
    rng_seed = _integer(query_seed, "query_seed", minimum=0)
    expected_queries = _queries_from_camera_arrays(
        tracks,
        visibilities,
        intrinsics,
        extrinsics,
        resolved_size,
        rng_seed,
    )
    queries = _load_npy(root / "queries_xytv.npy")
    _validate_queries(
        queries,
        frame_count=actual_frames,
        point_count=actual_points,
        view_count=expected_view_count,
        image_size=resolved_size,
        visibilities=visibilities,
        expected_queries=expected_queries,
    )
    return TAPVidSequenceInfo(
        path=root,
        frame_count=actual_frames,
        point_count=actual_points,
        view_count=expected_view_count,
        width=resolved_size[0],
        height=resolved_size[1],
    )
