import numpy as np
import pytest

from perpetua.pipelines.indoor.actor.runtime_io import slice_amass_range_npz
from perpetua.pipelines.shared.kimodo.smplx import inspect_amass_npz


def _amass_arrays(frame_count: int) -> dict[str, np.ndarray]:
    return {
        "trans": (
            np.arange(frame_count * 3, dtype=np.float64).reshape(frame_count, 3)
            + 0.125
        ),
        "poses": (
            np.arange(frame_count * 165, dtype=np.float32).reshape(frame_count, 165)
            / 7.0
        ),
        "dmpls": (
            np.arange(frame_count * 8, dtype=np.float64).reshape(frame_count, 8)
            / 13.0
        ),
        "contacts": np.arange(frame_count * 4).reshape(frame_count, 4) % 3 == 0,
        "gender": np.asarray("neutral"),
        "betas": np.linspace(-0.5, 0.5, 10, dtype=np.float64),
        "mocap_frame_rate": np.asarray(30, dtype=np.int16),
        "metadata_matrix": np.asarray([[1, 2], [3, 4]], dtype=np.int64),
    }


def test_slice_amass_range_preserves_values_dtypes_and_static_metadata(tmp_path):
    source = tmp_path / "source.npz"
    output = tmp_path / "slice.npz"
    arrays = _amass_arrays(6)
    np.savez(source, **arrays)

    result = slice_amass_range_npz(source, output, 6, 2, 5)

    assert result == output.resolve()
    with np.load(result, allow_pickle=False) as sliced:
        assert set(sliced.files) == set(arrays)
        for key in ("trans", "poses", "dmpls", "contacts"):
            np.testing.assert_array_equal(sliced[key], arrays[key][2:5])
            assert sliced[key].dtype == arrays[key].dtype
        for key in ("gender", "betas", "mocap_frame_rate", "metadata_matrix"):
            np.testing.assert_array_equal(sliced[key], arrays[key])
            assert sliced[key].dtype == arrays[key].dtype

    metadata = inspect_amass_npz(result, expected_frame_count=3)
    assert metadata.frame_count == 3
    assert metadata.pose_dimensions == 165
    assert metadata.beta_count == 10


@pytest.mark.parametrize(
    ("start_frame", "end_frame"),
    ((-1, 3), (2, 2), (4, 3), (0, 7)),
)
def test_slice_amass_range_rejects_out_of_bounds_intervals(
    tmp_path,
    start_frame,
    end_frame,
):
    source = tmp_path / "source.npz"
    np.savez(source, **_amass_arrays(6))

    with pytest.raises(ValueError, match="outside the source frame range"):
        slice_amass_range_npz(
            source,
            tmp_path / "slice.npz",
            6,
            start_frame,
            end_frame,
        )


def test_slice_amass_range_validates_the_amass_source_frame_count(tmp_path):
    source = tmp_path / "source.npz"
    arrays = _amass_arrays(6)
    arrays["unrelated_metadata"] = np.arange(7, dtype=np.int32)
    np.savez(source, **arrays)

    with pytest.raises(ValueError, match="has 6 frames; expected 7"):
        slice_amass_range_npz(source, tmp_path / "slice.npz", 7, 1, 4)
