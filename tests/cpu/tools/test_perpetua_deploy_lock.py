from pathlib import Path

import pytest

from tools.perpetua_deploy.lock import (
    DeploymentLockError,
    LockedRuntimeImage,
    ProvisioningBlockedError,
    load_deployment_lock,
    parse_deployment_lock,
    with_deployment_root,
    with_live_source_root,
)

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "runtime" / "deployment-lock.toml"


def locked_source() -> str:
    return LOCK_PATH.read_text(encoding="utf-8").replace(
        'status = "pending"',
        'status = "locked"\n'
        f'manifest_digest = "sha256:{"a" * 64}"\n'
        f'docker_config_digest = "sha256:{"b" * 64}"\n'
        "compressed_bytes = 100\n"
        "docker_image_bytes = 200\n"
        f'build_manifest_sha256 = "{"c" * 64}"',
    )


def test_checked_in_lock_is_valid_and_has_no_published_image() -> None:
    lock = load_deployment_lock(LOCK_PATH)
    with pytest.raises(ProvisioningBlockedError, match="docs/installation.md"):
        lock.require_provisionable()


def test_recorded_image_makes_the_lock_provisionable() -> None:
    deployment = parse_deployment_lock(locked_source()).require_provisionable()
    assert isinstance(deployment.runtime_image, LockedRuntimeImage)
    assert deployment.runtime_image.compressed_bytes == 100


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("compressed_bytes = 100\n", ""),
        ("sha256:" + "a" * 64, "sha256:short"),
        ("schema_version = 3", "schema_version = 2"),
        ("[storage]", '[storage]\nextra = "x"'),
    ],
)
def test_lock_rejects_malformed_documents(old: str, new: str) -> None:
    source = locked_source()
    assert old in source
    with pytest.raises(DeploymentLockError):
        parse_deployment_lock(source.replace(old, new))


def test_path_overrides_stay_together() -> None:
    deployment = parse_deployment_lock(locked_source()).require_provisionable()
    moved = with_deployment_root(deployment, "/srv/install", source_root="/src/perpetua")
    assert moved.remote.source_root == "/src/perpetua"
    assert moved.remote.runtime_root == "/srv/install/perpetua-runtime"
    assert moved.remote.data_root == "/srv/install/perpetua-data"
    live = with_live_source_root(moved, "/other")
    assert live.remote.source_root == "/other"
    assert live.remote.data_root == moved.remote.data_root


@pytest.mark.parametrize("root", ["relative", "/", "/srv/../etc"])
def test_path_overrides_reject_unsafe_roots(root: str) -> None:
    deployment = parse_deployment_lock(locked_source()).require_provisionable()
    with pytest.raises(DeploymentLockError):
        with_deployment_root(deployment, root)
    with pytest.raises(DeploymentLockError):
        with_live_source_root(deployment, root)
