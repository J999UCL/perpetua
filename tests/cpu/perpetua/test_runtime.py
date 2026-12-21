import json

import pytest

from perpetua.pipelines.shared.runtime import (
    BUILD_MANIFEST_ENV,
    IMAGE_DIGEST_ENV,
    INFINIGEN_SOURCE_ROOT_ENV,
    PIPELINE_SOURCE_ROOT_ENV,
    RUNTIME_ARTIFACT_DIGEST_ENV,
    RUNTIME_ARTIFACT_FORMAT_ENV,
    RUNTIME_IDENTITY_ENV,
    BuildManifestError,
    build_manifest_digest,
    load_build_manifest,
    load_image_identity,
    load_runtime_artifact,
    load_runtime_identity,
    validate_request_identity,
)
from perpetua_runtime_support.identity import write_runtime_identity
from perpetua_runtime_support.manifest import canonical_runtime_spec_digest


def _manifest() -> dict:
    inputs = {
        "runtime_support_sha256": "1" * 64,
        "python_lock_sha256": "2" * 64,
        "infinigen_native_sha256": "3" * 64,
        "kimodo_input_sha256": "4" * 64,
    }
    return {
        "schema_version": 2,
        "runtime_spec_sha256": canonical_runtime_spec_digest(inputs),
        "inputs": inputs,
        "runtime": {
            "python": "3.11.5",
            "blender": "4.2.0",
            "blender_python": "3.11.7",
            "cuda": "12.1",
            "warp": "1.15.0",
            "pytorch": "2.3.1",
        },
    }


def _runtime_environment(
    tmp_path,
    monkeypatch,
    *,
    artifact_format: str = "docker",
    source_state: dict[str, str] | None = None,
) -> tuple[dict, dict[str, str]]:
    manifest = _manifest()
    manifest_path = tmp_path / "build-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pipeline = tmp_path / "pipeline"
    infinigen = tmp_path / "infinigen"
    pipeline.mkdir()
    infinigen.mkdir()
    identity_path = tmp_path / "runtime-identity.json"
    image_digest = "sha256:" + "5" * 64
    artifact_digest = (
        "sha256:" + "6" * 64
        if artifact_format == "sif"
        else image_digest
    )
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(manifest_path))
    monkeypatch.setenv(IMAGE_DIGEST_ENV, image_digest)
    monkeypatch.setenv(RUNTIME_ARTIFACT_FORMAT_ENV, artifact_format)
    monkeypatch.setenv(RUNTIME_ARTIFACT_DIGEST_ENV, artifact_digest)
    monkeypatch.setenv(PIPELINE_SOURCE_ROOT_ENV, str(pipeline))
    monkeypatch.setenv(INFINIGEN_SOURCE_ROOT_ENV, str(infinigen))
    monkeypatch.setenv(RUNTIME_IDENTITY_ENV, str(identity_path))
    state = source_state or {"pipeline": "7" * 40, "infinigen": "8" * 40}

    monkeypatch.setattr(
        "perpetua_runtime_support.identity._clean_commit",
        lambda repository: state[repository.name],
    )
    identity = write_runtime_identity()
    return identity, state


def test_build_manifest_path_is_required_and_has_no_legacy_fallback(
    tmp_path, monkeypatch
) -> None:
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(missing))

    with pytest.raises(BuildManifestError, match=BUILD_MANIFEST_ENV):
        load_build_manifest()


def test_build_manifest_loads_and_hashes_canonical_schema_v2(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "build-manifest.json"
    path.write_text(json.dumps(_manifest(), indent=2), encoding="utf-8")
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(path))

    loaded = load_build_manifest()

    assert loaded == _manifest()
    assert build_manifest_digest(loaded) == build_manifest_digest(_manifest())


def test_build_manifest_rejects_noncanonical_runtime_spec(tmp_path, monkeypatch) -> None:
    manifest = _manifest()
    manifest["runtime_spec_sha256"] = "f" * 64
    path = tmp_path / "build-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(path))

    with pytest.raises(BuildManifestError, match="canonical runtime inputs"):
        load_build_manifest()


@pytest.mark.parametrize("artifact_format", ["docker", "sif", "sandbox"])
def test_runtime_identity_is_bind_only_schema_v2(
    tmp_path, monkeypatch, artifact_format: str
) -> None:
    expected, _state = _runtime_environment(
        tmp_path, monkeypatch, artifact_format=artifact_format
    )

    runtime = load_runtime_identity()

    assert runtime == expected
    assert runtime == {
        "schema_version": 2,
        "image": {
            "digest": "sha256:" + "5" * 64,
            "build_manifest_sha256": build_manifest_digest(_manifest()),
            "runtime_spec_sha256": _manifest()["runtime_spec_sha256"],
        },
        "artifact": {
            "format": artifact_format,
            "digest": (
                "sha256:" + "5" * 64
                if artifact_format in ("docker", "sandbox")
                else "sha256:" + "6" * 64
            ),
        },
        "sources": {
            "pipeline": {"commit": "7" * 40},
            "infinigen": {"commit": "8" * 40},
        },
    }
    assert load_image_identity() == runtime["image"]["digest"]
    assert load_runtime_artifact() == runtime["artifact"]


def test_runtime_identity_file_is_required_without_derivation_fallback(
    tmp_path, monkeypatch
) -> None:
    _identity, _state = _runtime_environment(tmp_path, monkeypatch)
    identity_path = tmp_path / "runtime-identity.json"
    identity_path.unlink()

    with pytest.raises(BuildManifestError, match=RUNTIME_IDENTITY_ENV):
        load_runtime_identity()


def test_runtime_revalidates_current_source_commits(tmp_path, monkeypatch) -> None:
    _identity, state = _runtime_environment(tmp_path, monkeypatch)
    state["pipeline"] = "9" * 40

    with pytest.raises(BuildManifestError, match="differ from preflight identity"):
        load_runtime_identity()


def test_docker_artifact_must_equal_source_image(tmp_path, monkeypatch) -> None:
    manifest = _manifest()
    manifest_path = tmp_path / "build-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pipeline = tmp_path / "pipeline"
    infinigen = tmp_path / "infinigen"
    pipeline.mkdir()
    infinigen.mkdir()
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(manifest_path))
    monkeypatch.setenv(IMAGE_DIGEST_ENV, "sha256:" + "5" * 64)
    monkeypatch.setenv(RUNTIME_ARTIFACT_FORMAT_ENV, "docker")
    monkeypatch.setenv(RUNTIME_ARTIFACT_DIGEST_ENV, "sha256:" + "6" * 64)
    monkeypatch.setenv(PIPELINE_SOURCE_ROOT_ENV, str(pipeline))
    monkeypatch.setenv(INFINIGEN_SOURCE_ROOT_ENV, str(infinigen))
    monkeypatch.setenv(RUNTIME_IDENTITY_ENV, str(tmp_path / "identity.json"))
    monkeypatch.setattr(
        "perpetua_runtime_support.identity._clean_commit",
        lambda repository: ("7" if repository.name == "pipeline" else "8") * 40,
    )

    with pytest.raises(BuildManifestError, match="must equal"):
        write_runtime_identity()


def test_sandbox_artifact_records_manifest_independently(tmp_path, monkeypatch) -> None:
    manifest = _manifest()
    manifest_path = tmp_path / "build-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pipeline = tmp_path / "pipeline"
    infinigen = tmp_path / "infinigen"
    pipeline.mkdir()
    infinigen.mkdir()
    monkeypatch.setenv(BUILD_MANIFEST_ENV, str(manifest_path))
    monkeypatch.setenv(IMAGE_DIGEST_ENV, "sha256:" + "5" * 64)
    monkeypatch.setenv(RUNTIME_ARTIFACT_FORMAT_ENV, "sandbox")
    monkeypatch.setenv(RUNTIME_ARTIFACT_DIGEST_ENV, "sha256:" + "6" * 64)
    monkeypatch.setenv(PIPELINE_SOURCE_ROOT_ENV, str(pipeline))
    monkeypatch.setenv(INFINIGEN_SOURCE_ROOT_ENV, str(infinigen))
    monkeypatch.setenv(RUNTIME_IDENTITY_ENV, str(tmp_path / "identity.json"))
    monkeypatch.setattr(
        "perpetua_runtime_support.identity._clean_commit",
        lambda repository: ("7" if repository.name == "pipeline" else "8") * 40,
    )

    identity = write_runtime_identity()

    assert identity["artifact"] == {
        "format": "sandbox",
        "digest": "sha256:" + "6" * 64,
    }


def test_worker_identity_must_equal_request(tmp_path, monkeypatch) -> None:
    requested, _state = _runtime_environment(
        tmp_path, monkeypatch, artifact_format="sif"
    )
    requested["artifact"]["digest"] = "sha256:" + "a" * 64

    with pytest.raises(BuildManifestError, match="differs"):
        validate_request_identity(requested)


def test_runtime_identity_rejects_legacy_and_kimodo_source_records(
    tmp_path, monkeypatch
) -> None:
    requested, _state = _runtime_environment(tmp_path, monkeypatch)
    requested["schema_version"] = 1
    with pytest.raises(BuildManifestError, match="schema must equal 2"):
        validate_request_identity(requested)

    requested = load_runtime_identity()
    requested["sources"]["kimodo"] = {"commit": "4" * 40}
    with pytest.raises(BuildManifestError, match="only pipeline and infinigen"):
        validate_request_identity(requested)
