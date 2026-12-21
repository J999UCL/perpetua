from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


def test_cli_entrypoint_loads_from_repository_root() -> None:
    repository = Path(__file__).resolve().parents[3]
    completed = subprocess.run(
        [sys.executable, str(repository / "tools/gcp_pipeline.py"), "--help"],
        cwd=repository.parent,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_run_dry_run_resolves_seed_without_cloud_mutation(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import gcp_pipeline

    repository = tmp_path / "pipeline"
    manifest_dir = repository / "configs/runs/indoor"
    manifest_dir.mkdir(parents=True)
    manifest_path = manifest_dir / "run.toml"
    manifest_path.write_text("[pipeline]\n", encoding="utf-8")
    monkeypatch.setattr(gcp_pipeline, "REPOSITORY_ROOT", repository)
    monkeypatch.setattr(
        gcp_pipeline,
        "load_manifest",
        lambda _path: SimpleNamespace(name="Dataset", seed=9876),
    )
    monkeypatch.setattr(
        gcp_pipeline,
        "apply_pipeline_overrides",
        lambda manifest, _overrides: (manifest, ()),
    )
    monkeypatch.setattr(gcp_pipeline, "_run_id", lambda _name: "dataset-20260814-000000-abcd")
    identity = SimpleNamespace(
        pipeline_commit="1" * 40,
        infinigen_commit="2" * 40,
        deployment_lock_sha256="3" * 64,
    )
    monkeypatch.setattr(gcp_pipeline, "_identity", lambda: (identity, {}))
    monkeypatch.setattr(
        gcp_pipeline,
        "_json_output",
        lambda *_args, **_kwargs: {
            "name": "perpetua-worker-111111111111-222222222222-333333333333",
            "description": json.dumps({
                "pipeline_commit": "1" * 40,
                "infinigen_commit": "2" * 40,
                "deployment_lock_sha256": "3" * 64,
            }),
        },
    )

    arguments = SimpleNamespace(
        manifest=manifest_path,
        name=None,
        project="your-gcp-project",
        region="europe-west4",
        image=(
            "projects/your-gcp-project/global/images/"
            "perpetua-worker-111111111111-222222222222-333333333333"
        ),
        bucket="gs://your-perpetua-runs",
        overrides=["pipeline.room_type=Kitchen"],
        dry_run=True,
    )
    gcp_pipeline._submit_run(arguments)
    document = json.loads(capsys.readouterr().out)

    assert document["submission"]["seed"] == 9876
    assert document["submission"]["overrides"] == [
        "pipeline.room_type=Kitchen",
        "pipeline.seed=9876",
    ]
    assert document["job"]["taskGroups"][0]["taskSpec"]["maxRetryCount"] == 0
    assert document["job"]["allocationPolicy"]["instances"][0]["policy"][
        "provisioningModel"
    ] == "STANDARD"


def test_run_id_is_lowercase_and_bounded(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import gcp_pipeline

    value = gcp_pipeline._run_id("Living Room 01")
    assert value.startswith("living-room-01-")
    assert len(value) <= 63
    assert gcp_pipeline._RUN_NAME.fullmatch(value)


def test_base_image_resolves_current_debian_family_to_exact_image(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import gcp_pipeline

    observed = []
    monkeypatch.setattr(
        gcp_pipeline,
        "_json_output",
        lambda *args: observed.append(args) or {"name": "batch-debian-12-official-fixed"},
    )

    assert gcp_pipeline._base_image() == (
        "projects/batch-custom-image/global/images/batch-debian-12-official-fixed"
    )
    assert observed == [(
        "compute",
        "images",
        "describe-from-family",
        "batch-debian-12-official",
        "--project",
        "batch-custom-image",
    )]


def test_existing_bucket_accepts_gcloud_storage_response_shape(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import gcp_pipeline

    monkeypatch.setattr(gcp_pipeline, "_exists", lambda *_args: True)
    monkeypatch.setattr(gcp_pipeline, "_json_output", lambda *_args: {
        "location": "EUROPE-WEST4",
        "uniform_bucket_level_access": True,
        "public_access_prevention": "enforced",
    })
    monkeypatch.setattr(
        gcp_pipeline,
        "_gcloud",
        lambda *_args: (_ for _ in ()).throw(AssertionError("bucket mutation")),
    )

    gcp_pipeline._ensure_bucket(
        "your-gcp-project",
        "europe-west4",
        "gs://your-perpetua-runs",
    )


def test_exact_image_argument_is_checked_against_local_identity(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import gcp_pipeline

    expected = "projects/another-project/global/images/perpetua-worker-fixed"
    identity = SimpleNamespace(
        pipeline_commit="1" * 40,
        infinigen_commit="2" * 40,
        deployment_lock_sha256="3" * 64,
    )
    monkeypatch.setattr(gcp_pipeline, "_identity", lambda: (identity, {}))
    monkeypatch.setattr(gcp_pipeline, "_json_output", lambda *_args: {
        "name": "perpetua-worker-fixed",
        "description": json.dumps({
            "pipeline_commit": "1" * 40,
            "infinigen_commit": "2" * 40,
            "deployment_lock_sha256": "3" * 64,
        }),
    })
    assert gcp_pipeline._exact_image_uri("another-project", expected) == expected
