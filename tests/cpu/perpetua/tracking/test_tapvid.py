# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from perpetua.pipelines.shared.tracking.tapvid import (
    QUERY_SELECTION_SEED,
    TAPVidSequenceWriter,
    TAPVidValidationError,
    TAPVidView,
    pack_jpeg_bytes,
    select_queries_xytv,
    validate_tapvid_sequence,
    write_tapvid_sequence,
)
from perpetua.pipelines.shared.tracking.tapvid_media import (
    pack_jpeg_bytes as pack_jpeg_bytes_impl,
)
from perpetua.pipelines.shared.tracking.tapvid_types import (
    TAPVidValidationError as TAPVidValidationErrorImpl,
)
from perpetua.pipelines.shared.tracking.tapvid_types import (
    _queries_from_camera_arrays,
)
from perpetua.pipelines.shared.tracking.tapvid_validator import (
    validate_tapvid_sequence as validate_tapvid_sequence_impl,
)
from perpetua.pipelines.shared.tracking.tapvid_writer import (
    TAPVidSequenceWriter as TAPVidSequenceWriterImpl,
)

FRAME_COUNT = 3
POINT_COUNT = 2
VIEW_COUNT = 2
WIDTH = 4
HEIGHT = 3


def test_public_tapvid_facade_reexports_decomposed_implementation() -> None:
    assert TAPVidValidationError is TAPVidValidationErrorImpl
    assert TAPVidSequenceWriter is TAPVidSequenceWriterImpl
    assert pack_jpeg_bytes is pack_jpeg_bytes_impl
    assert validate_tapvid_sequence is validate_tapvid_sequence_impl


class StreamingDepth:
    def __init__(self, value: float) -> None:
        self.shape = (FRAME_COUNT, HEIGHT, WIDTH)
        self.dtype = np.dtype(np.float32)
        self.value = value
        self.requested_frames: list[int] = []

    def __getitem__(self, frame_index: int) -> np.ndarray:
        self.requested_frames.append(frame_index)
        return np.full((HEIGHT, WIDTH), self.value + frame_index, dtype=np.float32)

    def __array__(self) -> np.ndarray:
        raise AssertionError("the complete depth source must not be materialized")


def _tracks() -> np.ndarray:
    tracks = np.empty((FRAME_COUNT, POINT_COUNT, 3), dtype=np.float32)
    tracks[:, 0] = (0.0, 0.0, 2.0)
    tracks[:, 1] = (2.0, 0.0, 2.0)
    return tracks


def _intrinsics() -> np.ndarray:
    return np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)


def _extrinsics() -> np.ndarray:
    return np.repeat(np.eye(4, dtype=np.float32)[None], FRAME_COUNT, axis=0)


def _visibilities() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([[True, False], [False, True], [True, False]], dtype=bool),
        np.array([[False, True], [True, False], [True, True]], dtype=bool),
    )


def _jpeg_paths(root: Path, view_index: int) -> tuple[list[Path], list[bytes]]:
    paths = []
    payloads = []
    for frame_index in range(FRAME_COUNT):
        pixels = np.full(
            (HEIGHT, WIDTH, 3),
            (view_index * 80 + frame_index * 20) % 256,
            dtype=np.uint8,
        )
        path = root / f"view_{view_index}_{frame_index}.jpg"
        Image.fromarray(pixels, mode="RGB").save(path, format="JPEG", quality=95)
        paths.append(path)
        payloads.append(path.read_bytes())
    return paths, payloads


def _jpeg_bytes(size: tuple[int, int], *, mode: str = "RGB") -> bytes:
    from io import BytesIO

    channel_count = 3 if mode == "RGB" else 1
    shape = (size[1], size[0], channel_count)
    pixels = np.full(shape, 127, dtype=np.uint8)
    if channel_count == 1:
        pixels = pixels[..., 0]
    output = BytesIO()
    Image.fromarray(pixels, mode=mode).save(output, format="JPEG", quality=95)
    return output.getvalue()


def _write_valid_sequence(
    tmp_path: Path,
) -> tuple[Path, list[list[bytes]], StreamingDepth]:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    paths_0, payloads_0 = _jpeg_paths(jpeg_root, 0)
    paths_1, payloads_1 = _jpeg_paths(jpeg_root, 1)
    visibility_0, visibility_1 = _visibilities()
    streaming_depth = StreamingDepth(1.0)

    memmap_path = tmp_path / "source_depth.npy"
    memmap_depth = np.lib.format.open_memmap(
        memmap_path,
        mode="w+",
        dtype=np.float32,
        shape=(FRAME_COUNT, HEIGHT, WIDTH),
    )
    memmap_depth[:] = 7.0
    memmap_depth.flush()

    def views():
        yield TAPVidView(
            jpeg_paths=paths_0,
            intrinsics=_intrinsics(),
            extrinsics_w2c=_extrinsics(),
            visibility=visibility_0,
            depth=streaming_depth,
            foreground_mask=np.zeros(
                (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
            ),
        )
        assert streaming_depth.requested_frames == [0, 1, 2]
        yield TAPVidView(
            jpeg_paths=paths_1,
            intrinsics=_intrinsics(),
            extrinsics_w2c=_extrinsics(),
            visibility=visibility_1,
            depth=memmap_depth,
            foreground_mask=np.ones(
                (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
            ),
        )

    sequence_root = tmp_path / "sequence"
    write_tapvid_sequence(
        sequence_root,
        _tracks(),
        views(),
        view_count=VIEW_COUNT,
        image_size=(WIDTH, HEIGHT),
    )
    return sequence_root, [payloads_0, payloads_1], streaming_depth


def test_writer_copies_prebuilt_depth_and_foreground_arrays(tmp_path) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    jpeg_paths, _ = _jpeg_paths(jpeg_root, 0)
    depth_path = tmp_path / "depth.npy"
    foreground_path = tmp_path / "foreground.npy"
    np.save(
        depth_path,
        np.full((FRAME_COUNT, HEIGHT, WIDTH), 2.0, dtype=np.float32),
        allow_pickle=False,
    )
    np.save(
        foreground_path,
        np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=bool),
        allow_pickle=False,
    )
    visibility = np.ones((FRAME_COUNT, POINT_COUNT), dtype=bool)
    sequence = tmp_path / "sequence"

    with TAPVidSequenceWriter(
        sequence,
        _tracks(),
        view_count=1,
        image_size=(WIDTH, HEIGHT),
    ) as writer:
        writer.add_view(
            0,
            jpeg_paths=jpeg_paths,
            intrinsics=_intrinsics(),
            extrinsics_w2c=_extrinsics(),
            visibility=visibility,
            depth=None,
            foreground_mask=None,
            prebuilt_depth_path=depth_path,
            prebuilt_foreground_mask_path=foreground_path,
        )

    assert (sequence / "0" / "depth.npy").stat().st_ino != depth_path.stat().st_ino
    assert (
        sequence / "0" / "foreground_mask.npy"
    ).stat().st_ino != foreground_path.stat().st_ino
    np.testing.assert_array_equal(np.load(sequence / "0" / "depth.npy"), np.load(depth_path))
    np.testing.assert_array_equal(np.load(sequence / "0" / "foreground_mask.npy"), np.load(foreground_path))


def test_select_queries_uses_seed_42_and_visible_view_frame_pairs() -> None:
    visibility = np.stack(_visibilities())
    projected = np.empty((*visibility.shape, 2), dtype=np.float32)
    for view_index in range(VIEW_COUNT):
        for frame_index in range(FRAME_COUNT):
            for point_index in range(POINT_COUNT):
                projected[view_index, frame_index, point_index] = (
                    view_index + point_index + 0.25,
                    frame_index + 0.125,
                )

    actual = select_queries_xytv(projected, visibility)
    repeated = select_queries_xytv(projected, visibility)

    rng = np.random.default_rng(QUERY_SELECTION_SEED)
    expected = np.empty((POINT_COUNT, 4), dtype=np.float32)
    for point_index in range(POINT_COUNT):
        pairs = np.argwhere(visibility[:, :, point_index])
        view_index, frame_index = pairs[int(rng.integers(0, len(pairs)))]
        expected[point_index] = (
            *projected[view_index, frame_index, point_index],
            frame_index,
            view_index,
        )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(repeated, expected)
    for point_index, (_, _, frame_value, view_value) in enumerate(actual):
        assert visibility[int(view_value), int(frame_value), point_index]


def test_query_generation_trusts_float32_visibility_at_image_boundary() -> None:
    tracks = np.array([[[-0.5000358, 0.0, 1.0]]], dtype=np.float32)
    visibility = [np.ones((1, 1), dtype=bool)]
    intrinsics = [np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)]
    extrinsics = [np.eye(4, dtype=np.float32)[None]]

    queries = _queries_from_camera_arrays(
        tracks,
        visibility,
        intrinsics,
        extrinsics,
        (4, 3),
        QUERY_SELECTION_SEED,
    )

    assert queries[0, 0] == tracks[0, 0, 0]


def test_writer_publishes_an_empty_visible_population(tmp_path: Path) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    jpeg_paths, _ = _jpeg_paths(jpeg_root, 0)
    sequence = tmp_path / "empty-sequence"
    with TAPVidSequenceWriter(
        sequence,
        np.empty((FRAME_COUNT, 0, 3), dtype=np.float32),
        view_count=1,
        image_size=(WIDTH, HEIGHT),
    ) as writer:
        writer.add_view(
            0,
            jpeg_paths=jpeg_paths,
            intrinsics=_intrinsics(),
            extrinsics_w2c=_extrinsics(),
            visibility=np.empty((FRAME_COUNT, 0), dtype=bool),
            depth=np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float32),
            foreground_mask=np.zeros(
                (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
            ),
        )

    assert np.load(sequence / "tracks_xyz.npy").shape == (FRAME_COUNT, 0, 3)
    assert np.load(sequence / "queries_xytv.npy").shape == (0, 4)


def test_sequence_writer_streams_depth_and_preserves_exact_jpeg_bytes(
    tmp_path: Path,
) -> None:
    sequence_root, expected_jpegs, streaming_depth = _write_valid_sequence(tmp_path)

    assert streaming_depth.requested_frames == [0, 1, 2]
    assert {path.name for path in sequence_root.iterdir()} == {
        "tracks_xyz.npy",
        "queries_xytv.npy",
        "0",
        "1",
    }
    for view_index in range(VIEW_COUNT):
        images = np.load(
            sequence_root / str(view_index) / "images_jpeg_bytes.npy",
            allow_pickle=True,
        )
        assert images.shape == (FRAME_COUNT,)
        assert images.dtype == object
        for frame_index, image_bytes in enumerate(images):
            assert isinstance(image_bytes, np.ndarray)
            assert image_bytes.dtype == np.uint8
            assert image_bytes.ndim == 1
            assert image_bytes.tobytes() == expected_jpegs[view_index][frame_index]

    np.testing.assert_array_equal(
        np.load(sequence_root / "0" / "depth.npy"),
        np.stack(
            [
                np.full((HEIGHT, WIDTH), 1.0 + frame, dtype=np.float32)
                for frame in range(FRAME_COUNT)
            ]
        ),
    )
    np.testing.assert_array_equal(
        np.load(sequence_root / "1" / "depth.npy"),
        np.full((FRAME_COUNT, HEIGHT, WIDTH), 7.0, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.load(sequence_root / "0" / "foreground_mask.npy"),
        np.zeros((FRAME_COUNT, HEIGHT, WIDTH), dtype=bool),
    )
    np.testing.assert_array_equal(
        np.load(sequence_root / "1" / "foreground_mask.npy"),
        np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=bool),
    )

    info = validate_tapvid_sequence(sequence_root)
    assert (
        info.frame_count,
        info.point_count,
        info.view_count,
        info.width,
        info.height,
    ) == (FRAME_COUNT, POINT_COUNT, VIEW_COUNT, WIDTH, HEIGHT)


def test_pack_jpeg_bytes_copies_payloads_without_retaining_file_handles(
    tmp_path: Path,
) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    paths, expected = _jpeg_paths(jpeg_root, 0)

    images = pack_jpeg_bytes(paths, FRAME_COUNT, image_size=(WIDTH, HEIGHT))

    assert images.shape == (FRAME_COUNT,)
    assert images.dtype == object
    assert all(isinstance(image, np.ndarray) for image in images)
    assert not any(isinstance(image, np.memmap) for image in images)
    assert [image.tobytes() for image in images] == expected


def test_writer_refuses_an_existing_incomplete_staging_tree(tmp_path: Path) -> None:
    output = tmp_path / "sequence"
    staging = tmp_path / ".sequence.tapvid-staging"
    staging.mkdir()

    with pytest.raises(FileExistsError, match="incomplete TAPVid staging"):
        TAPVidSequenceWriter(
            output,
            _tracks(),
            view_count=1,
            image_size=(WIDTH, HEIGHT),
        )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"\xff\xd8broken\xff\xd9", "could not be decoded"),
        (_jpeg_bytes((WIDTH + 1, HEIGHT)), "must decode to"),
        (_jpeg_bytes((WIDTH, HEIGHT), mode="L"), "must decode as RGB"),
    ],
)
def test_writer_rejects_invalid_jpeg_source_frames(
    tmp_path: Path,
    payload: bytes,
    match: str,
) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    jpeg_paths, _ = _jpeg_paths(jpeg_root, 0)
    jpeg_paths[1].write_bytes(payload)
    output = tmp_path / "invalid_sequence"

    with pytest.raises(TAPVidValidationError, match=match):
        with TAPVidSequenceWriter(
            output,
            _tracks(),
            view_count=1,
            image_size=(WIDTH, HEIGHT),
        ) as writer:
            writer.add_view(
                0,
                jpeg_paths=jpeg_paths,
                intrinsics=_intrinsics(),
                extrinsics_w2c=_extrinsics(),
                visibility=np.ones((FRAME_COUNT, POINT_COUNT), dtype=bool),
                depth=np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float32),
                foreground_mask=np.ones(
                    (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
                ),
            )

    assert not output.exists()


def test_public_validator_strictly_decodes_packaged_jpegs(tmp_path: Path) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    image_path = sequence_root / "0" / "images_jpeg_bytes.npy"
    images = np.load(image_path, allow_pickle=True)
    images[1] = np.frombuffer(_jpeg_bytes((WIDTH + 1, HEIGHT)), dtype=np.uint8).copy()
    np.save(image_path, images, allow_pickle=True)

    with pytest.raises(TAPVidValidationError, match="must decode to"):
        validate_tapvid_sequence(sequence_root)

    validate_tapvid_sequence(sequence_root, validate_jpeg_payloads=False)


def test_written_queries_match_camera_projection_and_deterministic_pairs(
    tmp_path: Path,
) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    visibility = np.stack(_visibilities())
    projected = np.empty((*visibility.shape, 2), dtype=np.float32)
    projected[..., 0] = np.array([1.0, 2.0], dtype=np.float32)
    projected[..., 1] = 1.0

    expected = select_queries_xytv(projected, visibility, image_size=(WIDTH, HEIGHT))
    np.testing.assert_array_equal(np.load(sequence_root / "queries_xytv.npy"), expected)


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    [
        (
            "visibility",
            np.ones((FRAME_COUNT, POINT_COUNT), dtype=np.uint8),
            "visibility.*dtype bool",
        ),
        (
            "intrinsics",
            np.ones((3,), dtype=np.float32),
            "intrinsics.*shape",
        ),
        (
            "extrinsics_w2c",
            np.zeros((FRAME_COUNT, 4, 4), dtype=np.float32),
            "homogeneous row",
        ),
        (
            "depth",
            np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float64),
            "depth must have dtype float32",
        ),
        (
            "foreground_mask",
            np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.uint8),
            "foreground_mask must have dtype bool",
        ),
    ],
)
def test_writer_rejects_malformed_per_view_arrays_without_publishing(
    tmp_path: Path, field: str, replacement: np.ndarray, match: str
) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    jpeg_paths, _ = _jpeg_paths(jpeg_root, 0)
    values = {
        "jpeg_paths": jpeg_paths,
        "intrinsics": _intrinsics(),
        "extrinsics_w2c": _extrinsics(),
        "visibility": _visibilities()[0],
        "depth": np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float32),
        "foreground_mask": np.ones(
            (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
        ),
    }
    values[field] = replacement
    output = tmp_path / "invalid_sequence"

    with pytest.raises((TypeError, TAPVidValidationError), match=match):
        with TAPVidSequenceWriter(
            output,
            _tracks(),
            view_count=1,
            image_size=(WIDTH, HEIGHT),
        ) as writer:
            writer.add_view(0, **values)

    assert not output.exists()
    assert not list(tmp_path.glob(".invalid_sequence.tapvid-*"))


def test_writer_requires_views_in_exact_numeric_order(tmp_path: Path) -> None:
    jpeg_root = tmp_path / "jpegs"
    jpeg_root.mkdir()
    jpeg_paths, _ = _jpeg_paths(jpeg_root, 0)
    output = tmp_path / "sequence"

    with pytest.raises(TAPVidValidationError, match="numeric order"):
        with TAPVidSequenceWriter(
            output,
            _tracks(),
            view_count=2,
            image_size=(WIDTH, HEIGHT),
        ) as writer:
            writer.add_view(
                1,
                jpeg_paths=jpeg_paths,
                intrinsics=_intrinsics(),
                extrinsics_w2c=_extrinsics(),
                visibility=_visibilities()[0],
                depth=np.ones((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float32),
                foreground_mask=np.ones(
                    (FRAME_COUNT, HEIGHT, WIDTH), dtype=bool
                ),
            )

    assert not output.exists()


def test_validator_rejects_forbidden_and_unexpected_extras(tmp_path: Path) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    forbidden = sequence_root / "preview.mp4"
    forbidden.write_bytes(b"video")
    with pytest.raises(TAPVidValidationError, match="forbidden"):
        validate_tapvid_sequence(sequence_root)

    forbidden.unlink()
    extra = sequence_root / "0" / "notes.txt"
    extra.write_text("not part of raw TAPVid", encoding="ascii")
    with pytest.raises(TAPVidValidationError, match="extras=.*notes.txt"):
        validate_tapvid_sequence(sequence_root)


def test_validator_rejects_noncanonical_view_directories(tmp_path: Path) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    (sequence_root / "1").rename(sequence_root / "01")

    with pytest.raises(TAPVidValidationError, match="layout mismatch"):
        validate_tapvid_sequence(sequence_root)


def test_validator_rejects_malformed_jpeg_object_entries(tmp_path: Path) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    image_path = sequence_root / "0" / "images_jpeg_bytes.npy"
    images = np.load(image_path, allow_pickle=True)
    images[1] = np.array([1, 2, 3], dtype=np.uint8)
    np.save(image_path, images, allow_pickle=True)

    with pytest.raises(TAPVidValidationError, match="complete JPEG"):
        validate_tapvid_sequence(sequence_root)


def test_validator_rejects_queries_not_selected_by_seed_42(tmp_path: Path) -> None:
    sequence_root, _, _ = _write_valid_sequence(tmp_path)
    query_path = sequence_root / "queries_xytv.npy"
    queries = np.load(query_path)
    point_index = 0
    current_view = int(queries[point_index, 3])
    current_frame = int(queries[point_index, 2])
    alternatives = np.argwhere(np.stack(_visibilities())[:, :, point_index])
    alternative = next(
        pair for pair in alternatives if tuple(pair) != (current_view, current_frame)
    )
    queries[point_index, 2:] = alternative[::-1]
    np.save(query_path, queries, allow_pickle=False)

    with pytest.raises(TAPVidValidationError, match="deterministic"):
        validate_tapvid_sequence(sequence_root)
