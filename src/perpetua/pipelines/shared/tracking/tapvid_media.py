# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

"""Lossless JPEG-byte and streamed float32 depth helpers for TAPVid."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from perpetua.pipelines.shared.tracking.tapvid_types import (
    TAPVidValidationError,
    _image_size,
    _integer,
    _require_ndarray,
)

__all__ = ["pack_jpeg_bytes", "write_jpeg_bytes_array"]


def _validate_decoded_jpeg(
    image: Image.Image,
    label: str,
    image_size: tuple[int, int] | None,
) -> None:
    if image.format != "JPEG":
        raise TAPVidValidationError(f"{label} is not a JPEG image")
    if image.mode != "RGB":
        raise TAPVidValidationError(f"{label} must decode as RGB; got {image.mode}")
    if image_size is not None and image.size != image_size:
        raise TAPVidValidationError(
            f"{label} must decode to {image_size}; got {image.size}"
        )
    try:
        image.load()
    except (OSError, SyntaxError, ValueError) as exc:
        raise TAPVidValidationError(f"{label} could not be decoded: {exc}") from exc


def _validate_jpeg_file(
    path: Path,
    label: str,
    image_size: tuple[int, int] | None,
) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            _validate_decoded_jpeg(image, label, image_size)
            return image.size
    except TAPVidValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise TAPVidValidationError(f"{label} could not be decoded: {exc}") from exc


def _validate_jpeg_entry(
    value: object,
    label: str,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    array = _require_ndarray(value, label, dtype=np.uint8, ndim=1)
    if (
        array.size < 4
        or bytes(array[:2]) != b"\xff\xd8"
        or bytes(array[-2:]) != b"\xff\xd9"
    ):
        raise TAPVidValidationError(f"{label} is not a complete JPEG byte stream")
    try:
        with Image.open(io.BytesIO(array)) as image:
            _validate_decoded_jpeg(image, label, image_size)
    except TAPVidValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise TAPVidValidationError(f"{label} could not be decoded: {exc}") from exc
    return array


def pack_jpeg_bytes(
    jpeg_paths: Iterable[str | Path],
    frame_count: int,
    *,
    image_size: tuple[int, int] | None = None,
) -> NDArray[np.object_]:
    """Read exact JPEG bytes into a ``(F,)`` object array."""

    count = _integer(frame_count, "frame_count")
    expected_size = _image_size(image_size) if image_size is not None else None
    try:
        paths = iter(jpeg_paths)
    except TypeError as exc:
        raise TypeError("jpeg_paths must be iterable") from exc
    validated_paths: list[Path] = []
    lengths: list[int] = []
    inferred_size = expected_size
    for frame_index in range(count):
        try:
            path = Path(next(paths))
        except StopIteration as exc:
            raise TAPVidValidationError(
                f"jpeg_paths contains fewer than {count} files"
            ) from exc
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            raise TAPVidValidationError(
                f"JPEG source must end in .jpg or .jpeg: {path}"
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        current_size = _validate_jpeg_file(
            path,
            f"JPEG frame {frame_index} ({path})",
            inferred_size,
        )
        if inferred_size is None:
            inferred_size = current_size
        validated_paths.append(path)
        lengths.append(path.stat().st_size)
    try:
        next(paths)
    except StopIteration:
        pass
    else:
        raise TAPVidValidationError(f"jpeg_paths contains more than {count} files")

    images = np.empty(count, dtype=object)
    for frame_index, (path, length) in enumerate(
        zip(validated_paths, lengths, strict=True)
    ):
        payload = np.fromfile(path, dtype=np.uint8, count=length)
        if payload.size != length:
            raise TAPVidValidationError(
                f"JPEG frame {frame_index} changed while being read: {path}"
            )
        images[frame_index] = payload
    return images


def write_jpeg_bytes_array(
    output_path: str | Path,
    jpeg_paths: Iterable[str | Path],
    frame_count: int,
    *,
    image_size: tuple[int, int] | None = None,
) -> Path:
    """Persist JPEG file bytes without image decoding or re-encoding."""

    path = Path(output_path)
    if path.suffix != ".npy":
        raise ValueError("output_path must end in .npy")
    images = pack_jpeg_bytes(jpeg_paths, frame_count, image_size=image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, images, allow_pickle=True)
    return path


def _depth_frames(
    depth: Any, expected_shape: tuple[int, int, int]
) -> tuple[Iterator[Any], bool]:
    has_array_protocol = all(
        hasattr(depth, attribute) for attribute in ("shape", "dtype", "__getitem__")
    )
    if has_array_protocol:
        try:
            shape = tuple(depth.shape)
            dtype = np.dtype(depth.dtype)
        except (TypeError, ValueError) as exc:
            raise TypeError("depth has invalid shape/dtype metadata") from exc
        if shape != expected_shape:
            raise TAPVidValidationError(
                f"depth must have shape {expected_shape}; got {shape}"
            )
        if dtype != np.dtype(np.float32):
            raise TypeError(f"depth must have dtype float32; got {dtype}")
        return (depth[index] for index in range(expected_shape[0])), False
    try:
        return iter(depth), True
    except TypeError as exc:
        raise TypeError("depth must be an array-like object or frame iterable") from exc


def _write_depth(
    path: Path,
    depth: Any,
    frame_count: int,
    height: int,
    width: int,
) -> None:
    expected_shape = (frame_count, height, width)
    frames, check_exhausted = _depth_frames(depth, expected_shape)
    output = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=expected_shape
    )
    try:
        for frame_index in range(frame_count):
            try:
                value = next(frames)
            except StopIteration as exc:
                raise TAPVidValidationError(
                    f"depth contains fewer than {frame_count} frames"
                ) from exc
            frame = np.asarray(value)
            if frame.dtype != np.dtype(np.float32):
                raise TypeError(
                    f"depth frame {frame_index} must have dtype float32; "
                    f"got {frame.dtype}"
                )
            if frame.shape != (height, width):
                raise TAPVidValidationError(
                    f"depth frame {frame_index} must have shape {(height, width)}; "
                    f"got {frame.shape}"
                )
            if not np.isfinite(frame).all():
                raise TAPVidValidationError(
                    f"depth frame {frame_index} contains non-finite values"
                )
            if np.any(frame < 0.0):
                raise TAPVidValidationError(
                    f"depth frame {frame_index} contains negative values"
                )
            output[frame_index] = frame
        if check_exhausted:
            try:
                next(frames)
            except StopIteration:
                pass
            else:
                raise TAPVidValidationError(
                    f"depth contains more than {frame_count} frames"
                )
        output.flush()
    finally:
        del output


def _write_foreground_mask(
    path: Path,
    foreground_mask: Any,
    frame_count: int,
    height: int,
    width: int,
) -> None:
    expected_shape = (frame_count, height, width)
    has_array_protocol = all(
        hasattr(foreground_mask, attribute)
        for attribute in ("shape", "dtype", "__getitem__")
    )
    if has_array_protocol:
        shape = tuple(foreground_mask.shape)
        dtype = np.dtype(foreground_mask.dtype)
        if shape != expected_shape:
            raise TAPVidValidationError(
                f"foreground_mask must have shape {expected_shape}; got {shape}"
            )
        if dtype != np.dtype(np.bool_):
            raise TypeError(f"foreground_mask must have dtype bool; got {dtype}")
        frames = (foreground_mask[index] for index in range(frame_count))
        check_exhausted = False
    else:
        try:
            frames = iter(foreground_mask)
        except TypeError as exc:
            raise TypeError(
                "foreground_mask must be an array-like object or frame iterable"
            ) from exc
        check_exhausted = True

    output = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.bool_, shape=expected_shape
    )
    try:
        for frame_index in range(frame_count):
            try:
                frame = np.asarray(next(frames))
            except StopIteration as exc:
                raise TAPVidValidationError(
                    f"foreground_mask contains fewer than {frame_count} frames"
                ) from exc
            if frame.dtype != np.dtype(np.bool_):
                raise TypeError(
                    f"foreground_mask frame {frame_index} must have dtype bool; "
                    f"got {frame.dtype}"
                )
            if frame.shape != (height, width):
                raise TAPVidValidationError(
                    f"foreground_mask frame {frame_index} must have shape "
                    f"{(height, width)}; got {frame.shape}"
                )
            output[frame_index] = frame
        if check_exhausted:
            try:
                next(frames)
            except StopIteration:
                pass
            else:
                raise TAPVidValidationError(
                    f"foreground_mask contains more than {frame_count} frames"
                )
        output.flush()
    finally:
        del output
