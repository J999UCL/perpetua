"""Checks for user-supplied licensed assets, plus pinned model downloads.

Perpetua does not distribute SMPL-X or BEDLAM. Users obtain both under their own
licences and place them below the data root as described in docs/assets.md.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .integrity import sha256_stream
from .lock import DeploymentLock, ProvisionableDeployment, load_deployment_lock
from .model_setup import materialize as materialize_models
from .model_setup import verify as verify_models
from .process import DeploymentError

_HELP = "see docs/assets.md"


def verify_smplx(
    deployment: DeploymentLock | ProvisionableDeployment, data_root: Path
) -> Path:
    """Check that the SMPL-X add-on archive contains the expected model."""

    path = data_root / "assets" / "smplx" / deployment.smplx.asset_name
    if not path.is_file():
        raise DeploymentError(f"SMPL-X add-on archive is missing: {path}; {_HELP}")
    with zipfile.ZipFile(path) as archive:
        if archive.namelist().count(deployment.smplx.model_path) != 1:
            raise DeploymentError(
                f"SMPL-X archive must contain {deployment.smplx.model_path}; {_HELP}"
            )
        with archive.open(deployment.smplx.model_path) as stream:
            _, digest = sha256_stream(stream)
    if digest != deployment.smplx.model_sha256:
        raise DeploymentError(f"SMPL-X model version is not supported; {_HELP}")
    return path


def verify_bedlam(
    deployment: DeploymentLock | ProvisionableDeployment, data_root: Path
) -> Path:
    """Check that the extracted BEDLAM directories are in place."""

    root = data_root / "assets" / "bedlam" / "active"
    missing = [
        name for name in deployment.bedlam.required_paths if not (root / name).exists()
    ]
    if missing:
        raise DeploymentError(f"BEDLAM assets are missing below {root}: {missing}; {_HELP}")
    return root


def materialize_locked_assets(
    lock_path: str | Path, data_root: str | Path, *, hf_token: str
) -> dict[str, Any]:
    """Check the licensed assets, then download the pinned Hugging Face models."""

    lock = Path(lock_path).expanduser().resolve(strict=True)
    root = Path(data_root).expanduser().resolve(strict=True)
    deployment = load_deployment_lock(lock)
    smplx = verify_smplx(deployment, root)
    bedlam = verify_bedlam(deployment, root)
    if not hf_token or any(character.isspace() for character in hf_token):
        raise DeploymentError("Hugging Face token is empty or malformed")
    descriptor, name = tempfile.mkstemp(prefix="perpetua-hf-token-")
    token_file = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(hf_token)
        models = materialize_models(lock, root, token_file)
    finally:
        token_file.unlink(missing_ok=True)
    return {"smplx": str(smplx), "bedlam": str(bedlam), "models": models}


def verify_locked_assets(lock_path: str | Path, data_root: str | Path) -> dict[str, Any]:
    lock = Path(lock_path).expanduser().resolve(strict=True)
    root = Path(data_root).expanduser().resolve(strict=True)
    deployment = load_deployment_lock(lock)
    return {
        "smplx": str(verify_smplx(deployment, root)),
        "bedlam": str(verify_bedlam(deployment, root)),
        "models": verify_models(lock, root),
    }


__all__ = [
    "materialize_locked_assets",
    "verify_bedlam",
    "verify_locked_assets",
    "verify_smplx",
]
