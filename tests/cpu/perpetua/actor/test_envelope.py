from dataclasses import FrozenInstanceError

import pytest

from perpetua.pipelines.shared.kimodo.envelope import (
    AUDITED_SMPLX_ENVELOPE,
    GeneratedEnvelopeSample,
    SMPLXEnvelopeSpec,
    summarize_generated_envelope,
)

_MODEL_SHA256 = "d88e81cb46fcd4f4bb9c7dd660bf6fd66910a265e2788e7281d6090503d96f13"


def test_audited_constants_and_derived_limits_are_exact() -> None:
    spec = AUDITED_SMPLX_ENVELOPE

    assert spec.model_sha256 == _MODEL_SHA256
    assert spec.audited_body_variants == ("female", "male", "neutral")
    assert spec.maximum_horizontal_pelvis_to_vertex_reach == pytest.approx(
        0.9161065937176676
    )
    assert spec.maximum_grounded_body_height == pytest.approx(2.20)
    assert spec.radial_safety_margin == pytest.approx(0.151)
    assert spec.headroom_safety_margin == pytest.approx(0.30)
    assert spec.horizontal_radius == pytest.approx(1.0671065937176675)
    assert spec.minimum_headroom == pytest.approx(2.50)
    assert spec.to_dict() == {
        "model_sha256": _MODEL_SHA256,
        "audited_body_variants": ["female", "male", "neutral"],
        "maximum_horizontal_pelvis_to_vertex_reach_metres": (
            0.9161065937176676
        ),
        "maximum_grounded_body_height_metres": 2.20,
        "radial_safety_margin_metres": 0.151,
        "headroom_safety_margin_metres": 0.30,
        "horizontal_radius_metres": spec.horizontal_radius,
        "minimum_headroom_metres": spec.minimum_headroom,
    }

    with pytest.raises(FrozenInstanceError):
        spec.radial_safety_margin = 0.2


def test_model_file_hash_is_verified_with_injected_hasher(tmp_path) -> None:
    model = tmp_path / "SMPLX_NEUTRAL.npz"
    model.write_bytes(b"test fixture")
    observed_paths = []

    spec = SMPLXEnvelopeSpec.from_model_file(
        model,
        hasher=lambda path: observed_paths.append(path) or _MODEL_SHA256,
    )

    assert spec == AUDITED_SMPLX_ENVELOPE
    assert observed_paths == [model]

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        SMPLXEnvelopeSpec.from_model_file(model, hasher=lambda _path: "0" * 64)


def test_horizontal_extension_is_measured_without_rejecting_motion() -> None:
    samples = (
        GeneratedEnvelopeSample(1, 0.75, 1.80),
        GeneratedEnvelopeSample(
            2,
            AUDITED_SMPLX_ENVELOPE.horizontal_radius + 0.001,
            1.82,
        ),
        GeneratedEnvelopeSample(3, 0.80, 1.83),
    )

    summary = summarize_generated_envelope(samples)
    assert summary.maximum_horizontal_radius == pytest.approx(samples[1].horizontal_radius)
    assert summary.maximum_horizontal_radius_frame == 2


def test_large_body_height_is_measured_without_rejecting_motion() -> None:
    samples = (
        GeneratedEnvelopeSample(8, 0.80, 1.90),
        GeneratedEnvelopeSample(
            9,
            0.82,
            AUDITED_SMPLX_ENVELOPE.minimum_headroom + 0.01,
        ),
    )

    summary = summarize_generated_envelope(samples)
    assert summary.maximum_grounded_body_height == pytest.approx(
        samples[1].grounded_body_height
    )
    assert summary.maximum_grounded_body_height_frame == 9


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_generated_measurements_are_rejected(value) -> None:
    with pytest.raises(ValueError, match="finite"):
        GeneratedEnvelopeSample(1, value, 1.8)
    with pytest.raises(ValueError, match="finite"):
        GeneratedEnvelopeSample(1, 0.8, value)


def test_summary_returns_all_samples_and_argmax_frames() -> None:
    samples = (
        GeneratedEnvelopeSample(1, 0.70, 1.75),
        GeneratedEnvelopeSample(2, 0.90, 1.80),
        GeneratedEnvelopeSample(3, 0.85, 1.95),
    )

    summary = summarize_generated_envelope(samples)

    assert summary.samples == samples
    assert summary.maximum_horizontal_radius == pytest.approx(0.90)
    assert summary.maximum_horizontal_radius_frame == 2
    assert summary.maximum_grounded_body_height == pytest.approx(1.95)
    assert summary.maximum_grounded_body_height_frame == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_horizontal_pelvis_to_vertex_reach": float("nan")},
        {"maximum_grounded_body_height": 0.0},
        {"radial_safety_margin": -0.1},
        {"headroom_safety_margin": float("inf")},
    ],
)
def test_spec_requires_finite_positive_measurements(kwargs) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        SMPLXEnvelopeSpec(**kwargs)


def test_spec_rejects_any_other_model_hash() -> None:
    with pytest.raises(ValueError, match="pinned SMPL-X model"):
        SMPLXEnvelopeSpec(model_sha256="0" * 64)
