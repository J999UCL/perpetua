from __future__ import annotations

from dataclasses import replace

import pytest

from perpetua.deployment.gcp.image import (
    BOOT_DISK_SIZE_GB,
    BOOT_DISK_TYPE,
    BUILDER_MACHINE_TYPE,
    GPU_ACCELERATOR_TYPE,
    IMAGE_FAMILY,
    OUTPUT_BUCKET,
    PROJECT,
    REGION,
    ZONE,
    ImageIdentity,
    ImageProvisioningPlan,
    image_name,
)


def _identity() -> ImageIdentity:
    return ImageIdentity("1" * 40, "2" * 40, "3" * 64)


def test_image_name_contains_shortened_immutable_identity() -> None:
    assert image_name("a" * 40, "b" * 40, "c" * 64) == (
        "perpetua-worker-aaaaaaaaaaaa-bbbbbbbbbbbb-cccccccccccc"
    )
    assert _identity().image_name == (
        "perpetua-worker-111111111111-222222222222-333333333333"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("pipeline_commit", "a" * 39),
        ("pipeline_commit", "A" * 40),
        ("infinigen_commit", "g" * 40),
        ("deployment_lock_sha256", "a" * 63),
        ("deployment_lock_sha256", "sha256:" + "a" * 64),
    ),
)
def test_image_identity_requires_full_lowercase_hashes(field: str, value: str) -> None:
    arguments = {
        "pipeline_commit": "1" * 40,
        "infinigen_commit": "2" * 40,
        "deployment_lock_sha256": "3" * 64,
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=field):
        ImageIdentity(**arguments)


def test_default_provisioning_plan_uses_fixed_gcp_resources() -> None:
    plan = ImageProvisioningPlan(_identity())

    assert plan.project == PROJECT == "your-gcp-project"
    assert plan.region == REGION == "europe-west4"
    assert plan.zone == ZONE == "europe-west4-a"
    assert plan.family == IMAGE_FAMILY == "perpetua-worker"
    assert plan.machine_type == BUILDER_MACHINE_TYPE == "e2-standard-4"
    assert GPU_ACCELERATOR_TYPE == "nvidia-tesla-v100"
    assert plan.boot_disk_size_gb == BOOT_DISK_SIZE_GB == 150
    assert plan.boot_disk_type == BOOT_DISK_TYPE == "pd-balanced"
    assert plan.output_bucket == OUTPUT_BUCKET == "gs://your-perpetua-runs"
    assert plan.image_name == _identity().image_name


def test_provisioning_plan_validates_dependent_values() -> None:
    plan = ImageProvisioningPlan(_identity())

    with pytest.raises(ValueError, match="zone must belong"):
        replace(plan, zone="us-central1-a")
    with pytest.raises(ValueError, match="positive"):
        replace(plan, boot_disk_size_gb=0)
    with pytest.raises(ValueError, match="gs://"):
        replace(plan, output_bucket="https://example.test/bucket")
    with pytest.raises(ValueError, match="family"):
        replace(plan, family="mutable-worker")
