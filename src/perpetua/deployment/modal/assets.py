"""Modal-facing asset operations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .image import DATA_ROOT, DEPLOYMENT_LOCK


def materialize_assets(*, data_root: Path = DATA_ROOT) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["LOCAL_CACHE"] = "False"
    from perpetua_deploy.assets import materialize_locked_assets

    return materialize_locked_assets(
        DEPLOYMENT_LOCK,
        data_root,
        hf_token=os.environ["HF_TOKEN"],
    )


def verify_assets(*, data_root: Path = DATA_ROOT) -> dict[str, Any]:
    from perpetua_deploy.assets import verify_locked_assets

    return verify_locked_assets(DEPLOYMENT_LOCK, data_root)


def require_assets_present(*, data_root: Path = DATA_ROOT) -> None:
    required_files = (
        data_root / "assets/smplx/smplx-models.zip",
        Path(os.environ["TEXT_ENCODERS_DIR"]).parent / "resolved-models.json",
    )
    required_directories = (
        data_root / "assets/bedlam/active",
        Path(os.environ["CHECKPOINT_DIR"]),
        Path(os.environ["TEXT_ENCODERS_DIR"]),
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    missing.extend(str(path) for path in required_directories if not path.is_dir())
    if missing:
        raise FileNotFoundError(
            "Modal assets are not materialized; run setup-assets first: "
            + ", ".join(missing)
        )


__all__ = ["materialize_assets", "require_assets_present", "verify_assets"]
