from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from perpetua.deployment.modal.image import (
    _checkout_command,
    required_source_ref,
)
from perpetua.deployment.modal.resources import stage_resource
from perpetua.deployment.modal.runtime import _set_fresh_runtime_paths
from perpetua.deployment.modal.state import ModalRunSpec, ModalRunState


def _spec() -> ModalRunSpec:
    manifest_content = "[pipeline]\nkind = \"indoor\"\n"
    return ModalRunSpec(
        run_id="scene-001",
        manifest_relative_path="configs/runs/indoor/single-room-full.toml",
        manifest_content=manifest_content,
        manifest_sha256=hashlib.sha256(manifest_content.encode()).hexdigest(),
        stage_resources={
            "environment": "cpu",
            "route": "T4",
            "actor": "A10",
            "camera": "T4",
            "package": "cpu",
            "render_track": "A10",
        },
        overrides=("pipeline.seed=17",),
        resolved_seed=17,
        seed_source="explicit",
        pipeline_commit="1" * 40,
        infinigen_commit="2" * 40,
        image_name="perpetua-indoor:test",
    )


def test_modal_resources_keep_cpu_and_gpu_stages_explicit() -> None:
    assert stage_resource("environment").gpu is None
    assert stage_resource("package").gpu is None
    assert stage_resource("route").gpu == "T4"
    assert stage_resource("actor").gpu == "A10"
    assert stage_resource("camera").gpu == "T4"
    assert stage_resource("render_track").gpu == "A10"
    assert stage_resource("tracking").function_options() == {
        "cpu": 4.0, "memory": 16384, "gpu": "A10", "timeout": 14400,
        "retries": 0, "min_containers": 0,
    }
    with pytest.raises(ValueError, match="unsupported Modal stage"):
        stage_resource("render")


def test_modal_state_round_trip_preserves_seed_and_resume_point(
    tmp_path: Path,
) -> None:
    state = ModalRunState(_spec())
    state.start("environment")
    state.complete("environment", 3.5)
    state.start("route")
    target = tmp_path / "modal-run.json"
    document = state.as_dict()
    target.write_text(json.dumps(document), encoding="utf-8")

    loaded = ModalRunState.load(target)

    assert loaded.spec.resolved_seed == 17
    assert loaded.spec.seed_source == "explicit"
    assert loaded.spec.stage_resources["render_track"] == "A10"
    assert loaded.spec.manifest_content == state.spec.manifest_content
    assert loaded.stages["environment"].status == "complete"
    assert loaded.stages["route"].status == "running"
    assert loaded.active_stage == "route"


def test_modal_state_rejects_previous_schema() -> None:
    document = ModalRunState(_spec()).as_dict()
    document["schema_version"] = 4

    with pytest.raises(ValueError, match="unsupported schema"):
        ModalRunState.load_from_dict(document)


def test_modal_spec_loads_state_written_before_source_upgrade_flag() -> None:
    document = _spec().as_dict()
    document.pop("upgrade_source")

    loaded = ModalRunSpec.from_dict(document)

    assert loaded.upgrade_source is False


def test_modal_worker_runtime_paths_are_fresh_per_invocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: list[Path] = []

    def make_runtime(**_arguments) -> str:
        path = tmp_path / f"runtime-{len(created)}"
        path.mkdir()
        created.append(path)
        return str(path)

    monkeypatch.setattr("tempfile.mkdtemp", make_runtime)
    first: dict[str, str] = {}
    second: dict[str, str] = {}
    _set_fresh_runtime_paths(first)
    _set_fresh_runtime_paths(second)

    assert first["PERPETUA_RUNTIME_TEMP_ROOT"] != second["PERPETUA_RUNTIME_TEMP_ROOT"]
    assert first["PERPETUA_RUNTIME_IDENTITY"] == str(created[0] / "runtime-identity.json")
    assert second["PERPETUA_RUNTIME_IDENTITY"] == str(created[1] / "runtime-identity.json")


def test_tracking_preparation_uses_cpu_and_tracking_requires_local_inputs(tmp_path: Path) -> None:
    from perpetua.deployment.modal.runtime import tracking_command

    assert stage_resource("tracking_prepare").gpu is None
    assert stage_resource("tracking_prepare").memory_mib == 16384
    command = tracking_command({
        "check": False, "points_per_view": 5120, "actor_fraction": .3,
        "actor_oversample_factor": 2, "seed": 12,
    }, tmp_path / "output", tmp_path / "inputs")
    assert command[command.index("--inputs") + 1] == str(tmp_path / "inputs")
    assert command[command.index("--visibility-batch-frames") + 1] == "32"
    assert "--scene-package" not in command
    assert "--render-package" not in command
    assert "--keep-work-arrays" not in command


def test_success_archive_excludes_checkpoints_but_failure_keeps_them(tmp_path: Path) -> None:
    import tarfile

    from perpetua.deployment.modal.runtime import archive_tracking_output

    output = tmp_path / "output"
    for name in ("tracking/annotations/tracks_xyz.npy", "work/audit/counts.json", "work/shard/xyz.npy"):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data")
    archive = tmp_path / "success.tar"
    archive_tracking_output(output, archive, failed=False)
    with tarfile.open(archive) as bundle:
        assert "tracking/annotations/tracks_xyz.npy" in bundle.getnames()
        assert "work/audit/counts.json" in bundle.getnames()
        assert "work/shard/xyz.npy" not in bundle.getnames()
    archive_tracking_output(output, archive, failed=True)
    with tarfile.open(archive) as bundle:
        assert "work/shard/xyz.npy" in bundle.getnames()


@pytest.mark.parametrize("rgb", [False, True])
@pytest.mark.parametrize("fail_archive", [False, True])
def test_modal_render_track_runs_on_scratch_and_publishes_archives(tmp_path: Path, monkeypatch, rgb, fail_archive) -> None:
    import json
    import tarfile
    from types import SimpleNamespace

    from perpetua.deployment.modal import runtime

    durable = tmp_path / "volume"
    run = durable / "run"
    run.mkdir(parents=True)
    request = run / "tracking-request.json"
    request.write_text(json.dumps({"work_root": str(run / "tracking-work"),
                                   "output_root": str(run / "tracking")}))
    monkeypatch.setattr(runtime, "DATA_ROOT", durable)
    monkeypatch.setattr(runtime, "_set_fresh_runtime_paths", lambda _env: None)
    threads = []
    thread_type = runtime.threading.Thread

    def thread(*args, **kwargs):
        value = thread_type(*args, **kwargs)
        threads.append(value)
        return value

    monkeypatch.setattr(runtime.threading, "Thread", thread)
    artifact = "dataset" if rgb else "tracking"
    directory = "sequence" if rgb else "annotations"

    def execute(command, **kwargs):
        render = Path(command[command.index("--output-root") + 1])
        assert not render.is_relative_to(durable)
        local_request = Path(command[command.index("--tracking-request") + 1])
        values = json.loads(local_request.read_text())
        assert Path(values["output_root"]).parent == render.parent
        dataset = render.parent / artifact / directory
        dataset.mkdir(parents=True)
        (dataset / "tracks_xyz.npy").write_bytes(b"tracks")
        (render.parent / "tracking-inputs.tar").write_bytes(b"inputs")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runtime.subprocess, "run", execute)
    command = ["blender", "--output-root", str(run / "render"),
               "--scene-package", str(run / "scene"), "--tracking-request", str(request),
               "--output-passes", *(["rgb"] if rgb else []), "depth", "object_index"]
    if fail_archive:
        def archive_error(*_args, **_kwargs):
            raise OSError("archive failed")

        monkeypatch.setattr(runtime.tarfile, "open", archive_error)
        with pytest.raises(OSError, match="archive failed"):
            runtime.run_render_track_command(command, run / "logs/render.log")
        assert threads and all(not thread.is_alive() for thread in threads)
        return
    assert runtime.run_render_track_command(command, run / "logs/render.log") == 0
    assert threads and all(not thread.is_alive() for thread in threads)
    artifacts = json.loads((run / "render-track-artifacts.json").read_text())
    assert artifacts["tracking_inputs_archive"] == str(run / "tracking-inputs.tar")
    assert (run / "tracking-inputs.tar").read_bytes() == b"inputs"
    assert not (run / "render").exists()
    assert not (run / "dataset").exists()
    with tarfile.open(run / f"{artifact}.tar") as bundle:
        assert f"./{directory}/tracks_xyz.npy" in bundle.getnames()


def test_modal_source_ref_is_an_explicit_branch_ref(monkeypatch) -> None:
    monkeypatch.setenv("PERPETUA_MODAL_PIPELINE_REF", "refs/heads/main")
    assert required_source_ref() == "refs/heads/main"
    monkeypatch.setenv("PERPETUA_MODAL_PIPELINE_REF", "main")
    with pytest.raises(RuntimeError, match="PIPELINE_REF"):
        required_source_ref()


def test_modal_checkout_materializes_the_recorded_infinigen_submodule() -> None:
    command = _checkout_command("https://example.test/perpetua.git")
    assert "submodule update --init --depth=1 -- third_party/infinigen" in command
    assert "src/infinigen/OcMesher src/infinigen/infinigen_gpl" in command
