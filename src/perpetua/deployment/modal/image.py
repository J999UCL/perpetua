"""Source-pinned Modal image construction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

SOURCE_ROOT = Path("/opt/perpetua-modal-source")
PIPELINE_ROOT = SOURCE_ROOT / "perpetua"
INFINIGEN_ROOT = PIPELINE_ROOT / "third_party" / "infinigen"
DEPLOYMENT_LOCK = PIPELINE_ROOT / "runtime" / "deployment-lock.toml"
LOCAL_DEPLOYMENT_LOCK = Path(__file__).resolve().parents[4] / "runtime" / "deployment-lock.toml"
REGISTRY_SECRET_NAME = "perpetua-registry"
ASSET_SECRET_NAME = "perpetua-assets"
VOLUME_NAME = "perpetua-data-v2"
APP_NAME = "perpetua-indoor"
DATA_ROOT = Path("/mnt/perpetua-data")

_COMMIT = re.compile(r"[0-9a-f]{40}")
_GIT_REF = re.compile(r"refs/heads/[A-Za-z0-9._/-]+")


def required_source_commits() -> tuple[str, str]:
    pipeline = os.environ.get("PERPETUA_MODAL_PIPELINE_COMMIT", "")
    infinigen = os.environ.get("PERPETUA_MODAL_INFINIGEN_COMMIT", "")
    for name, value in (("pipeline", pipeline), ("infinigen", infinigen)):
        if _COMMIT.fullmatch(value) is None:
            raise RuntimeError(
                f"PERPETUA_MODAL_{name.upper()}_COMMIT must be one full lowercase Git commit"
            )
    return pipeline, infinigen


def required_source_ref() -> str:
    ref = os.environ.get("PERPETUA_MODAL_PIPELINE_REF", "")
    if _GIT_REF.fullmatch(ref) is None or ".." in ref:
        raise RuntimeError("PERPETUA_MODAL_PIPELINE_REF must be one refs/heads Git ref")
    return ref


def _lock() -> dict[str, Any]:
    source = LOCAL_DEPLOYMENT_LOCK
    return tomllib.loads(source.read_text(encoding="utf-8"))


def _model_set_id(document: dict[str, Any]) -> str:
    specs = [
        {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "include": list(spec.get("include", ())),
            "exclude": list(spec.get("exclude", ())),
        }
        for spec in document["huggingface_models"]
    ]
    payload = json.dumps(specs, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def image_name(pipeline_commit: str, infinigen_commit: str) -> str:
    return f"perpetua-indoor:{pipeline_commit[:12]}-{infinigen_commit[:12]}"


def _checkout_command(repository: str) -> str:
    """Check out the exact pipeline commit and its recorded Infinigen submodule."""

    pipeline, infinigen = PIPELINE_ROOT, INFINIGEN_ROOT
    return " && ".join(
        (
            f"git init {pipeline}",
            f"git -C {pipeline} remote add origin {repository}",
            f'git -C {pipeline} fetch --depth=1 origin "$PERPETUA_MODAL_PIPELINE_REF"',
            f"git -C {pipeline} checkout --detach FETCH_HEAD",
            f'test "$(git -C {pipeline} rev-parse HEAD)" = "$PERPETUA_MODAL_PIPELINE_COMMIT"',
            f"git -C {pipeline} submodule update --init --depth=1 -- third_party/infinigen",
            f'test "$(git -C {infinigen} rev-parse HEAD)" = "$PERPETUA_MODAL_INFINIGEN_COMMIT"',
            f"git -C {infinigen} submodule update --init -- "
            "src/infinigen/OcMesher src/infinigen/infinigen_gpl",
        )
    )


def build_runtime_image(
    modal: Any,
    *,
    source_secret_name: str = REGISTRY_SECRET_NAME,
    data_root: Path = DATA_ROOT,
) -> Any:
    pipeline_commit, infinigen_commit = required_source_commits()
    pipeline_ref = required_source_ref()
    document = _lock()
    runtime = document["runtime_image"]
    if runtime["status"] != "locked":
        raise RuntimeError("runtime_image is pending; see docs/installation.md")
    reference = (
        f"{runtime['registry']}/{runtime['repository']}@{runtime['manifest_digest']}"
    )
    source_secret = modal.Secret.from_name(
        source_secret_name,
        required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"],
    )
    resolved_id = _model_set_id(document)
    environment = {
        "PERPETUA_BUILD_MANIFEST": "/opt/perpetua-runtime/build-manifest.json",
        "PERPETUA_IMAGE_DIGEST": runtime["docker_config_digest"],
        "PERPETUA_RUNTIME_ARTIFACT_FORMAT": "docker",
        "PERPETUA_RUNTIME_ARTIFACT_DIGEST": runtime["docker_config_digest"],
        "PERPETUA_RUNTIME_IDENTITY": "/run/perpetua/runtime-identity.json",
        "PERPETUA_RUNTIME_TEMP_ROOT": "/run/perpetua",
        "PERPETUA_PIPELINE_SOURCE_ROOT": str(PIPELINE_ROOT),
        "PERPETUA_INFINIGEN_SOURCE_ROOT": str(INFINIGEN_ROOT),
        "PERPETUA_INFINIGEN_DEV_SOURCE": str(INFINIGEN_ROOT / "src"),
        "PERPETUA_INFINIGEN_NATIVE_ROOT": "/opt/perpetua-native/infinigen",
        "PERPETUA_DATA_ROOT": str(data_root),
        "HF_HOME": str(data_root / "cache/huggingface"),
        "HF_HUB_CACHE": str(data_root / "cache/huggingface/hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LOCAL_CACHE": "True",
        "TEXT_ENCODER_MODE": "local",
        "TEXT_ENCODER_DEVICE": "cpu",
        "CHECKPOINT_DIR": str(data_root / f"models/resolved/{resolved_id}/checkpoints"),
        "TEXT_ENCODERS_DIR": str(
            data_root / f"models/resolved/{resolved_id}/text-encoders"
        ),
        "WANDB_DIR": str(data_root / "cache/wandb"),
        "MPLCONFIGDIR": "/run/perpetua/matplotlib",
        "PYTHONPYCACHEPREFIX": "/run/perpetua/pycache",
        "PYTHONPATH": (
            f"{PIPELINE_ROOT}/tools:{PIPELINE_ROOT}/src:{INFINIGEN_ROOT}/src:"
            "/opt/perpetua/lib/python3.11/site-packages"
        ),
        "PERPETUA_MODAL_PIPELINE_COMMIT": pipeline_commit,
        "PERPETUA_MODAL_INFINIGEN_COMMIT": infinigen_commit,
        "PERPETUA_MODAL_PIPELINE_REF": pipeline_ref,
    }
    return (
        modal.Image.from_registry(reference, secret=source_secret)
        .run_commands(
            _checkout_command(document["sources"]["pipeline"]),
            env={
                "PERPETUA_MODAL_PIPELINE_COMMIT": pipeline_commit,
                "PERPETUA_MODAL_INFINIGEN_COMMIT": infinigen_commit,
                "PERPETUA_MODAL_PIPELINE_REF": pipeline_ref,
            },
        )
        .env(environment)
    )


__all__ = [
    "APP_NAME",
    "ASSET_SECRET_NAME",
    "DEPLOYMENT_LOCK",
    "DATA_ROOT",
    "REGISTRY_SECRET_NAME",
    "INFINIGEN_ROOT",
    "PIPELINE_ROOT",
    "VOLUME_NAME",
    "build_runtime_image",
    "image_name",
    "required_source_commits",
    "required_source_ref",
]
