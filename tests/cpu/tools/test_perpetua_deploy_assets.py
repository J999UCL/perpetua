import hashlib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.perpetua_deploy.assets import verify_bedlam, verify_smplx
from tools.perpetua_deploy.process import DeploymentError


def _deployment(model: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        smplx=SimpleNamespace(
            asset_name="smplx-models.zip",
            model_path="addon/model.blend",
            model_sha256=hashlib.sha256(model).hexdigest(),
        ),
        bedlam=SimpleNamespace(required_paths=("body", "clothing")),
    )


def test_smplx_must_be_supplied_with_the_supported_model(tmp_path: Path) -> None:
    deployment = _deployment(b"model")
    with pytest.raises(DeploymentError, match="missing.*docs/assets.md"):
        verify_smplx(deployment, tmp_path)
    archive = tmp_path / "assets/smplx/smplx-models.zip"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("addon/model.blend", b"model")
    assert verify_smplx(deployment, tmp_path) == archive
    with pytest.raises(DeploymentError, match="not supported"):
        verify_smplx(_deployment(b"other"), tmp_path)


def test_bedlam_reports_missing_directories(tmp_path: Path) -> None:
    root = tmp_path / "assets/bedlam/active"
    (root / "body").mkdir(parents=True)
    with pytest.raises(DeploymentError, match="clothing"):
        verify_bedlam(_deployment(b""), tmp_path)
    (root / "clothing").mkdir()
    assert verify_bedlam(_deployment(b""), tmp_path) == root
