import json
import os
import shutil
from pathlib import Path

import pytest

from tools.perpetua_deploy import model_setup
from tools.perpetua_deploy.huggingface import (
    PINNED_HUGGINGFACE_MODELS,
    HuggingFaceModelSpec,
)
from tools.perpetua_deploy.process import DeploymentError

ADAPTER_REPOSITORIES = (
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
)


def _snapshot_tree(tmp_path: Path) -> dict[str, Path]:
    snapshots: dict[str, Path] = {}
    for index, spec in enumerate(PINNED_HUGGINGFACE_MODELS):
        root = tmp_path / "snapshots" / f"model-{index}"
        root.mkdir(parents=True)
        (root / "payload.bin").write_bytes(f"payload-{index}".encode())
        if spec.repo_id in ADAPTER_REPOSITORIES:
            (root / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": (
                            "meta-llama/Meta-Llama-3-8B-Instruct"
                        ),
                        "peft_type": "LORA",
                    }
                ),
                encoding="utf-8",
            )
        snapshots[spec.repo_id] = root
    return snapshots


def test_resolved_models_are_offline_local_hardlinked_and_manifested(tmp_path) -> None:
    snapshots = _snapshot_tree(tmp_path)
    data = tmp_path / "data"

    manifest = model_setup._build_resolved(data, PINNED_HUGGINGFACE_MODELS, snapshots)

    model_set_id = model_setup.model_set_id(PINNED_HUGGINGFACE_MODELS)
    resolved = data / "models" / "resolved" / model_set_id
    expected_base = str(
        data
        / "models"
        / "resolved"
        / model_set_id
        / "text-encoders/meta-llama/Meta-Llama-3-8B-Instruct"
    )
    assert manifest["checkpoint_dir"] == str(
        data / "models" / "resolved" / model_set_id / "checkpoints"
    )
    assert manifest["text_encoders_dir"] == str(
        data / "models" / "resolved" / model_set_id / "text-encoders"
    )
    for repo_id in ADAPTER_REPOSITORIES:
        adapter = resolved / "text-encoders" / repo_id / "adapter_config.json"
        assert (
            json.loads(adapter.read_text(encoding="utf-8"))["base_model_name_or_path"]
            == expected_base
        )
    source = snapshots["nvidia/Kimodo-SMPLX-RP-v1"] / "payload.bin"
    copied = resolved / "checkpoints" / "Kimodo-SMPLX-RP-v1" / "payload.bin"
    assert source.stat().st_ino == copied.stat().st_ino
    assert model_setup._verify_resolved(resolved, PINNED_HUGGINGFACE_MODELS) == manifest


def test_resolved_models_accept_a_verified_concurrent_publish(
    monkeypatch, tmp_path
) -> None:
    snapshots = _snapshot_tree(tmp_path)
    data = tmp_path / "data"
    expected = model_setup._build_resolved(data, PINNED_HUGGINGFACE_MODELS, snapshots)
    model_set_id = model_setup.model_set_id(PINNED_HUGGINGFACE_MODELS)
    destination = data / "models" / "resolved" / model_set_id
    winner = tmp_path / "winner"
    destination.rename(winner)

    def concurrent_publish(source, target) -> None:
        assert Path(target) == destination
        shutil.copytree(winner, destination)
        raise FileExistsError(target)

    monkeypatch.setattr(model_setup.os, "rename", concurrent_publish)

    assert (
        model_setup._build_resolved(data, PINNED_HUGGINGFACE_MODELS, snapshots)
        == expected
    )


def test_adapter_rewrite_rejects_any_unexpected_upstream_base(tmp_path) -> None:
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(
        json.dumps({"base_model_name_or_path": "untrusted/model"}),
        encoding="utf-8",
    )

    with pytest.raises(DeploymentError, match="unexpected base model"):
        model_setup._rewrite_adapter(adapter, "/data/models/local")


def test_snapshot_manifest_round_trip_ignores_its_regular_marker(tmp_path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    payload = b"verified payload"
    (snapshot / "model.bin").write_bytes(payload)
    spec = HuggingFaceModelSpec("owner/model", "a" * 40, len(payload))
    manifest = model_setup._snapshot_manifest(spec, snapshot)
    (snapshot / model_setup._MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    assert model_setup._verify_snapshot(spec, snapshot) == manifest


def test_verify_cli_forces_huggingface_and_transformers_offline(
    monkeypatch, capsys, tmp_path
) -> None:
    observed = {}

    def fake_verify(lock_path, data_root):
        observed["lock"] = lock_path
        observed["data"] = data_root
        observed["hf"] = os.environ.get("HF_HUB_OFFLINE")
        observed["transformers"] = os.environ.get("TRANSFORMERS_OFFLINE")
        return {"verified": True}

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(model_setup, "verify", fake_verify)

    assert (
        model_setup.main(
            [
                "verify",
                "--lock",
                str(tmp_path / "lock.toml"),
                "--data-root",
                str(tmp_path / "data"),
            ]
        )
        == 0
    )
    assert observed["hf"] == "1"
    assert observed["transformers"] == "1"
    assert json.loads(capsys.readouterr().out) == {"verified": True}
