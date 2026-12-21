"""Application runtime validation backed by image-owned schema-v2 support."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Mapping

from perpetua_runtime_support.errors import RuntimeContractError
from perpetua_runtime_support.fingerprints import (
    inspect_source_contract as _inspect_source_contract,
)
from perpetua_runtime_support.identity import (
    BUILD_MANIFEST_ENV,
    IMAGE_DIGEST_ENV,
    INFINIGEN_SOURCE_ROOT_ENV,
    PIPELINE_SOURCE_ROOT_ENV,
    RUNTIME_ARTIFACT_DIGEST_ENV,
    RUNTIME_ARTIFACT_FORMAT_ENV,
    RUNTIME_IDENTITY_ENV,
    RUNTIME_IDENTITY_SCHEMA_VERSION,
    image_manifest_path,
    load_and_revalidate_runtime_identity,
    validate_runtime_identity,
)
from perpetua_runtime_support.manifest import (
    BUILD_MANIFEST_SCHEMA_VERSION,
    build_manifest_digest,
    validate_build_manifest,
)
from perpetua_runtime_support.manifest import (
    load_build_manifest as _load_build_manifest,
)

INFINIGEN_VERSION = "2.0.0a1"
WARP_VERSION = "1.15.0"

BuildManifestError = RuntimeContractError


def _validate_manifest(document: Any) -> dict[str, Any]:
    return validate_build_manifest(document)


def load_build_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load the schema-v2 image manifest from its sole configured location."""

    return _load_build_manifest(image_manifest_path() if path is None else path)


def load_image_identity() -> str:
    """Return the preflight-validated source Docker image identity."""

    return load_runtime_identity()["image"]["digest"]


def load_runtime_artifact() -> dict[str, str]:
    """Return the preflight-validated Docker or SIF artifact identity."""

    return dict(load_runtime_identity()["artifact"])


def inspect_source_contract(
    repository: str | Path,
    *,
    expected_digests: Mapping[str, str],
    target_commit: str | None = None,
    kind: str,
) -> dict[str, Any]:
    """Validate source fingerprints without ancestry-based compatibility."""

    if kind not in ("pipeline", "infinigen"):
        raise BuildManifestError(f"source kind must be pipeline or infinigen, got {kind!r}")
    return _inspect_source_contract(
        repository,
        expected_digests=expected_digests,
        target_commit=target_commit,
        kind=kind,
    )


def load_runtime_identity() -> dict[str, Any]:
    """Read preflight identity and revalidate both clean current source commits."""

    return load_and_revalidate_runtime_identity()


def validate_request_identity(expected: Mapping[str, Any]) -> dict[str, Any]:
    """Require worker image, artifact, and current sources to equal the request."""

    try:
        requested_document = json.loads(json.dumps(expected))
    except (TypeError, ValueError) as error:
        raise BuildManifestError("request runtime identity must be JSON-compatible") from error
    requested = validate_runtime_identity(requested_document)
    installed = load_runtime_identity()
    if installed != requested:
        raise BuildManifestError(
            "worker runtime identity differs from the identity embedded in the request"
        )
    return installed


def validate_host_python(identity: Mapping[str, Any]) -> dict[str, str]:
    """Validate the orchestrator Python against the image manifest."""

    document = _validate_manifest(json.loads(json.dumps(identity)))
    actual = platform.python_version()
    expected = document["runtime"]["python"]
    if actual != expected:
        raise BuildManifestError(f"expected Python {expected}; found {actual}")
    return {"python": actual}


def validate_blender_base_runtime(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the Blender and Infinigen runtime without initializing CUDA."""

    document = _validate_manifest(json.loads(json.dumps(identity)))
    actual_blender_python = platform.python_version()
    if actual_blender_python != document["runtime"]["blender_python"]:
        raise BuildManifestError(
            "expected Blender Python "
            f"{document['runtime']['blender_python']}; found {actual_blender_python}"
        )

    import bpy
    import infinigen2
    from infinigen.OcMesher.ocmesher import __version__ as ocmesher_version
    from infinigen.terrain import marching_cubes

    expected_blender = tuple(
        int(item) for item in document["runtime"]["blender"].split(".")
    )
    if bpy.app.version[: len(expected_blender)] != expected_blender:
        raise BuildManifestError(
            f"expected Blender {document['runtime']['blender']}; found {bpy.app.version_string}"
        )
    if infinigen2.__version__ != INFINIGEN_VERSION:
        raise BuildManifestError(
            f"expected Infinigen {INFINIGEN_VERSION}; found {infinigen2.__version__}"
        )
    if not hasattr(marching_cubes, "LutProvider"):
        raise BuildManifestError("terrain marching_cubes extension has no LutProvider")
    if ocmesher_version != "2.0":
        raise BuildManifestError(f"expected OcMesher 2.0; found {ocmesher_version}")
    return {
        "blender_python": actual_blender_python,
        "blender": bpy.app.version_string,
        "infinigen": infinigen2.__version__,
        "ocmesher": ocmesher_version,
        "marching_cubes_lut_provider": True,
        "build_manifest_sha256": build_manifest_digest(document),
    }


def validate_torch_runtime(
    identity: Mapping[str, Any], *, device: str
) -> dict[str, str]:
    """Validate PyTorch and the requested compute device."""

    document = _validate_manifest(json.loads(json.dumps(identity)))
    import torch

    actual = torch.__version__.split("+", 1)[0]
    if actual != document["runtime"]["pytorch"]:
        raise BuildManifestError(
            f"expected PyTorch {document['runtime']['pytorch']}; found {actual}"
        )
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise BuildManifestError(f"PyTorch device {device!r} is not available")
    return {"pytorch": actual, "torch_device": str(requested)}


def validate_warp_runtime(
    identity: Mapping[str, Any], *, device: str
) -> dict[str, str]:
    """Validate NVIDIA Warp and the requested CUDA device."""

    document = _validate_manifest(json.loads(json.dumps(identity)))
    import warp as wp

    if getattr(wp, "__version__", None) != document["runtime"]["warp"]:
        raise BuildManifestError(
            f"expected Warp {document['runtime']['warp']}; found {getattr(wp, '__version__', None)}"
        )
    if document["runtime"]["warp"] != WARP_VERSION:
        raise BuildManifestError(
            f"pipeline requires Warp {WARP_VERSION}; image records {document['runtime']['warp']}"
        )
    wp.init()
    requested = wp.get_device(device)
    if not requested.is_cuda:
        raise BuildManifestError(f"Warp device {device!r} is not CUDA")
    return {
        "warp": wp.__version__,
        "warp_device": str(requested),
    }


def validate_external_kimodo_runtime(
    python: str | Path, identity: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate the separately invoked Kimodo interpreter and its CUDA ABI."""

    document = _validate_manifest(json.loads(json.dumps(identity)))
    executable = Path(python).expanduser().resolve(strict=True)
    probe = r"""
import json
import platform
import sys
from pathlib import Path
import kimodo
import torch
from motion_correction import _motion_correction

prefix = Path(sys.prefix).resolve()
modules = {
    "kimodo": Path(kimodo.__file__).resolve(),
    "motion_correction": Path(_motion_correction.__file__).resolve(),
}
for name, path in modules.items():
    if not path.is_relative_to(prefix):
        raise RuntimeError(f"{name} resolves outside the installed runtime: {path}")
if not torch.cuda.is_available():
    raise RuntimeError("Kimodo runtime requires CUDA")
print("PERPETUA_RUNTIME_IDENTITY=" + json.dumps({
    "python": platform.python_version(),
    "pytorch": torch.__version__.split("+")[0],
    "cuda": torch.version.cuda,
    "kimodo_path": str(modules["kimodo"]),
    "motion_correction_path": str(modules["motion_correction"]),
}, sort_keys=True))
"""
    completed = subprocess.run(
        [str(executable), "-I", "-c", probe],
        text=True,
        capture_output=True,
        check=False,
    )
    prefix = "PERPETUA_RUNTIME_IDENTITY="
    records = [
        line[len(prefix) :]
        for line in completed.stdout.splitlines()
        if line.startswith(prefix)
    ]
    if completed.returncode or len(records) != 1:
        message = completed.stderr.strip() or completed.stdout.strip()
        raise BuildManifestError(
            f"Kimodo runtime preflight failed with exit {completed.returncode}: {message}"
        )
    result = json.loads(records[0])
    for field in ("python", "pytorch", "cuda"):
        expected = document["runtime"][field]
        if result[field] != expected:
            raise BuildManifestError(
                f"expected Kimodo runtime {field} {expected}; found {result[field]}"
            )
    return result


__all__ = [
    "BUILD_MANIFEST_ENV",
    "BUILD_MANIFEST_SCHEMA_VERSION",
    "IMAGE_DIGEST_ENV",
    "INFINIGEN_SOURCE_ROOT_ENV",
    "PIPELINE_SOURCE_ROOT_ENV",
    "RUNTIME_ARTIFACT_DIGEST_ENV",
    "RUNTIME_ARTIFACT_FORMAT_ENV",
    "RUNTIME_IDENTITY_ENV",
    "RUNTIME_IDENTITY_SCHEMA_VERSION",
    "BuildManifestError",
    "build_manifest_digest",
    "load_build_manifest",
    "load_image_identity",
    "load_runtime_artifact",
    "load_runtime_identity",
    "inspect_source_contract",
    "validate_blender_base_runtime",
    "validate_external_kimodo_runtime",
    "validate_host_python",
    "validate_request_identity",
    "validate_torch_runtime",
    "validate_warp_runtime",
]
