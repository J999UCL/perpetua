from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_volume_json_ignores_modal_download_confirmation(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    monkeypatch.setattr(
        modal_pipeline,
        "_run",
        lambda _command: '{"status":"running"}\n✓ Finished downloading files to local!',
    )

    assert modal_pipeline._read_volume_json("Dataset3", "modal-run.json") == {
        "status": "running"
    }


def test_resume_can_explicitly_upgrade_source(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from perpetua.deployment.modal.state import MODAL_STAGE_ORDER
    from tools import modal_pipeline

    old = "1" * 40
    current = "2" * 40
    infinigen = "3" * 40
    manifest_content = "[pipeline]\n"
    spec = modal_pipeline.ModalRunSpec(
        run_id="Dataset3",
        manifest_relative_path="configs/indoor.toml",
        manifest_content=manifest_content,
        manifest_sha256=hashlib.sha256(manifest_content.encode()).hexdigest(),
        stage_resources={stage: "cpu" for stage in MODAL_STAGE_ORDER},
        overrides=("pipeline.seed=7",),
        resolved_seed=7,
        seed_source="explicit",
        pipeline_commit=old,
        infinigen_commit=infinigen,
        image_name="old-image",
    )
    state = modal_pipeline.ModalRunState(spec=spec)
    observed = {}
    monkeypatch.setattr(modal_pipeline, "_read_volume_json", lambda *_args: state.as_dict())
    monkeypatch.setattr(modal_pipeline, "_source_revisions", lambda **_kwargs: (current, infinigen))

    def spawn(value):
        observed["spec"] = value
        return SimpleNamespace(object_id="call")

    monkeypatch.setattr(modal_pipeline, "_spawn", spawn)

    modal_pipeline._command_resume(SimpleNamespace(run_id="Dataset3", upgrade_source=True))

    upgraded = observed["spec"]
    assert upgraded.resume is True
    assert upgraded.upgrade_source is True
    assert upgraded.pipeline_commit == current
    assert upgraded.image_name == modal_pipeline.image_name(current, infinigen)
    assert upgraded.manifest_content == spec.manifest_content
    assert upgraded.resolved_seed == spec.resolved_seed


def test_batch_submit_sends_manifest_content_and_fixed_parallelism(
    monkeypatch, capsys
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    manifest = modal_pipeline.DEFAULT_BATCH_MANIFEST.with_suffix(".example.toml")
    observed = {}
    monkeypatch.setattr(
        modal_pipeline,
        "_source_revisions",
        lambda **_kwargs: ("1" * 40, "2" * 40),
    )

    def spawn(spec):
        observed.update(spec)
        return SimpleNamespace(object_id="fc-123")

    monkeypatch.setattr(modal_pipeline, "_spawn_batch", spawn)
    modal_pipeline._command_batch_submit(
        SimpleNamespace(
            count=7,
            parallel=6,
            manifest=manifest,
            name="profile-seven",
        )
    )

    output = json.loads(capsys.readouterr().out)
    assert output == {
        "status": "submitted",
        "batch_name": "profile-seven",
        "count": 7,
        "parallel": 6,
        "function_call_id": "fc-123",
    }
    assert observed["count"] == 7
    assert observed["parallel"] == 6
    assert observed["manifest_content"] == manifest.read_text(encoding="utf-8")
    assert observed["manifest_relative_path"] == manifest.relative_to(
        modal_pipeline.REPOSITORY_ROOT
    ).as_posix()
    assert observed["manifest_config_base"] == "configs/runs/indoor"


def test_batch_call_record_stays_outside_scheduler_owned_batch_root() -> None:
    source = (Path(__file__).resolve().parents[3] / "tools/modal_pipeline.py").read_text(
        encoding="utf-8"
    )

    assert 'f"/perpetua/calls/{batch_name}.json"' in source
    assert 'f"/perpetua/{batch_name}/modal-call.json"' not in source


def test_tracking_and_verification_are_separate_commands(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    track = modal_pipeline._parser().parse_args([
        "track", "--image", "perpetua-indoor:test", "--name", "bathroom03", "--inputs-archive", "inputs/bathroom03/tracking-inputs.tar",
        "--seed", "1505215269", "--detach",
    ])
    assert track.source_commit == "HEAD"
    assert track.image == "perpetua-indoor:test"
    assert track.seed == 1505215269
    assert track.points_per_view == 5120
    assert track.actor_fraction == 0.30
    assert track.inputs_volume == "perpetua-tracking-reruns"
    assert not hasattr(track, "scene_run")
    assert not hasattr(track, "test_nodes")
    assert track.detach is True

    check = modal_pipeline._parser().parse_args([
        "track-check", "--image", "perpetua-indoor:test", "--name", "tracking-check", "tests/gpu/test_tracking.py",
    ])
    assert check.test_nodes == ["tests/gpu/test_tracking.py"]
    assert not hasattr(check, "scene_run")

    prepare = modal_pipeline._parser().parse_args([
        "track-prepare", "--image", "perpetua-indoor:test", "--name", "bathroom03", "--scene-run", "source-run",
    ])
    assert prepare.scene_run == "source-run"
    assert not hasattr(prepare, "seed")

    io_check = modal_pipeline._parser().parse_args([
        "track-io-check", "--image", "perpetua-indoor:test", "--name", "cold-input-reads", "--scene-run", "source-run",
        "--detach",
    ])
    assert io_check.scene_run == "source-run"
    assert io_check.source_commit == "HEAD"
    assert io_check.detach is True

    audit = modal_pipeline._parser().parse_args([
        "track-audit", "--image", "perpetua-indoor:test", "--name", "flicker21", "--index", "results.json", "--detach",
        "--scenes", "bathroom03", "bathroom01",
    ])
    assert audit.index == Path("results.json")
    assert audit.scenes == ["bathroom03", "bathroom01"]
    assert not hasattr(audit, "seed")
    assert not hasattr(audit, "copy_workers")


def test_tracking_batch_parser(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    arguments = modal_pipeline._parser().parse_args([
        "track-batch", "--image", "perpetua-indoor:test", "--index", "index.json", "--exclude", "bathroom03",
        "--name", "perpetua-remaining20", "--source-commit", "HEAD", "--detach",
    ])
    assert arguments.index == Path("index.json")
    assert arguments.exclude == ["bathroom03"]
    assert arguments.scenes == []
    assert arguments.copy_workers == 128
    assert arguments.capture_actor_surfaces_for == []
    assert arguments.points_per_view == 5120
    assert arguments.actor_fraction == 0.30
    assert arguments.actor_oversample_factor == 2.0
    assert arguments.detach is True
    assert not hasattr(arguments, "inputs_archive")
    assert not hasattr(arguments, "seed")


def test_tracking_batch_selection_preserves_index_order_and_seeds(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    index = tmp_path / "index.json"
    index.write_text(json.dumps({"scenes": [
        {"run_id": name, "source_run_id": f"source-{name}", "seed": seed}
        for name, seed in [("bathroom01", 13), ("bathroom03", 15), ("bedroom01", 17)]
    ]}))
    expected = [
        {"name": "bathroom01", "scene_run": "source-bathroom01", "seed": 13},
        {"name": "bedroom01", "scene_run": "source-bedroom01", "seed": 17},
    ]
    assert modal_pipeline._tracking_batch_scenes(index, exclude=["bathroom03"]) == expected
    assert modal_pipeline._tracking_batch_scenes(
        index, exclude=[], scenes=["bedroom01", "bathroom01"],
    ) == expected
    assert modal_pipeline._tracking_batch_scenes(
        index, exclude=["bathroom03"], capture_actor_surfaces_for=["bathroom01"],
    ) == [{**expected[0], "capture_actor_surfaces": True}, expected[1]]
    with pytest.raises(ValueError, match="no scenes selected"):
        modal_pipeline._tracking_batch_scenes(index, exclude=[], scenes=["missing"])


@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("operation", ["track-batch", "track-io-check", "track-audit"])
def test_tracking_batch_submission_uses_one_gpu_and_readonly_sources(
    monkeypatch, tmp_path, capsys, detach, operation,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools import modal_pipeline

    observed = {}
    commit = "4" * 40
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"output_volume": "perpetua-tracking-reruns", "scenes": [
        {"run_id": "bathroom01", "source_run_id": "Dataset3", "seed": 1369963273,
         "archive": "batches/previous/bathroom01/tracking.tar"},
    ]}))
    call = SimpleNamespace(
        object_id="fc-batch", get_dashboard_url=lambda: "https://modal.test/batch",
        get=lambda: {"status": "partial", "completed": 0, "failed": 1},
    )

    def spawn(spec):
        observed["spec"] = spec
        return call

    def register(**options):
        observed["function_options"] = options

        def decorate(function):
            observed["function"] = function
            return SimpleNamespace(spawn=spawn)

        return decorate

    def app(name, **options):
        observed["app_options"] = options
        return SimpleNamespace(function=register, run=lambda **kwargs: nullcontext())

    def volume(name, **options):
        return SimpleNamespace(
            name=name,
            read_file=lambda path: iter([b"annotations"]),
            with_mount_options=lambda **kwargs: SimpleNamespace(
                name=name, **kwargs, read_file=lambda path: iter([b"source"]),
            ),
            commit=lambda: observed.setdefault("commits", []).append(name),
        )

    monkeypatch.setattr(modal_pipeline, "_modal", lambda: SimpleNamespace(
        App=app, Volume=SimpleNamespace(from_name=volume),
        Image=SimpleNamespace(from_name=lambda name: SimpleNamespace(
            add_local_file=lambda *args: "source-image",
        )),
        enable_output=lambda: nullcontext(),
    ))
    monkeypatch.setattr(modal_pipeline, "_git", lambda *args: commit)
    if operation == "track-batch":
        command_arguments = ["--index", str(index), "--copy-workers", "4",
                             "--capture-actor-surfaces-for", "bathroom01"]
    elif operation == "track-audit":
        command_arguments = ["--index", str(index), "--scenes", "bathroom01"]
    else:
        command_arguments = ["--scene-run", "Dataset3"]
    arguments = modal_pipeline._parser().parse_args([
        operation, "--image", "perpetua-indoor:test", "--name", "remaining20", *command_arguments,
        *(["--detach"] if detach else []),
    ])
    if detach:
        modal_pipeline._command_track(arguments)
    else:
        message = "batch partially completed" if operation == "track-batch" else "tracking stage failed"
        with pytest.raises(RuntimeError, match=message):
            modal_pipeline._command_track(arguments)

    spec = observed["spec"]
    assert spec["operation"] == operation
    assert spec["source_commit"] == commit
    if operation == "track-batch":
        assert spec["batch_root"].startswith("batches/remaining20-")
        assert spec["copy_workers"] == 4
        assert spec["scenes"] == [
            {"name": "bathroom01", "scene_run": "Dataset3", "seed": 1369963273,
             "capture_actor_surfaces": True},
        ]
        assert "archive" not in spec
    elif operation == "track-audit":
        assert spec["audit_root"].startswith("audits/remaining20-")
        assert spec["annotation_volume"] == "perpetua-tracking-reruns"
        assert spec["copy_workers"] == 128
        assert spec["check_workers"] == 2
        assert spec["load_workers"] == 2
        assert spec["scenes"] == [{
            "name": "bathroom01", "scene_run": "Dataset3", "seed": 1369963273,
            "archive": "batches/previous/bathroom01/tracking.tar",
        }]
        assert "archive" not in spec
    else:
        assert spec["scene_run"] == "Dataset3"
    options = observed["function_options"]
    if operation == "track-audit":
        assert "gpu" not in options
        assert options["cpu"] == 2
        assert options["memory"] == 8 * 1024
    else:
        assert options["gpu"] == "A10"
        assert options["cpu"] == 4
        assert options["memory"] == 16 * 1024
    assert options["max_containers"] == 1
    assert options["region"] == "us-east"
    assert options["volumes"]["/mnt/perpetua-data"].name == "perpetua-data-v2"
    assert options["volumes"]["/mnt/perpetua-data"].read_only is True
    assert observed["app_options"]["tags"] == {
        "owner": "perpetua", "project": "perpetua",
        "purpose": "profiling" if operation == "track-io-check" else "evaluation",
    }
    submission = json.loads(capsys.readouterr().out.splitlines()[0])
    if operation in {"track-batch", "track-audit"}:
        root = spec["audit_root"] if operation == "track-audit" else spec["batch_root"]
        assert submission["scene_count"] == 1
        assert submission["report"] == f"perpetua-tracking-reruns/{root}/report.json"
    else:
        assert submission["report"] == f"perpetua-tracking-reruns/{Path(spec['archive']).parent}/report.json"

    if detach:
        import os
        import subprocess
        import sys
        import tarfile
        import tempfile

        from perpetua.deployment.modal import runtime

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(scratch))
        monkeypatch.setattr(tarfile, "open", lambda *args: nullcontext(
            SimpleNamespace(extractall=lambda checkout: None),
        ))
        monkeypatch.setattr(os, "environ", os.environ.copy())
        monkeypatch.setattr(sys, "path", sys.path.copy())

        def run_batch(document, checkout, output, *, commit, read_file=None, read_archive=None):
            assert document == spec
            assert sys.path[:2] == [str(checkout / "src"), "/opt/perpetua/lib/python3.11/site-packages"]
            assert os.environ["PERPETUA_PIPELINE_SOURCE_ROOT"] == str(checkout)
            assert b"".join(read_file("any-path")) == b"source"
            if operation == "track-audit":
                assert b"".join(read_archive("archive-path")) == b"annotations"
                for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    assert os.environ[variable] == "1"
            output.mkdir()
            (output / "report.json").write_text('{"status":"complete"}')
            commit()

        def unexpected_subprocess(*args, **kwargs):
            pytest.fail("batch coordinator must run inside the Modal function process")

        monkeypatch.setattr(runtime, "run_tracking_batch", run_batch)
        monkeypatch.setattr(runtime, "run_tracking_io_check", run_batch, raising=False)
        monkeypatch.setitem(sys.modules, "perpetua.deployment.modal.tracking_audit",
                            SimpleNamespace(run_tracking_audit=run_batch))
        monkeypatch.setattr(subprocess, "run", unexpected_subprocess)
        assert observed["function"](spec) == {"status": "complete"}
        assert observed["commits"] == ["perpetua-tracking-reruns", "perpetua-tracking-reruns"]
