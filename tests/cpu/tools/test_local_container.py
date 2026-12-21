from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load_cli():
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    path = ROOT / "tools" / "local_container.py"
    spec = importlib.util.spec_from_file_location("perpetua_local_container_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_exposes_local_install_run_and_batch_interfaces() -> None:
    cli = _load_cli()

    install = cli._parser().parse_args(
        [
            "install",
            "--root",
            "/tmp/perpetua",
            "--hf-token-file",
            "hf-token",
            "--gpu",
            "0",
        ]
    )
    assert install.command == "install"
    assert install.root == Path("/tmp/perpetua")

    run = cli._parser().parse_args(
        [
            "run",
            "--root",
            "/tmp/perpetua",
            "--manifest",
            "configs/runs/indoor/example.toml",
            "--gpu",
            "0",
            "--set",
            "pipeline.frame_count=10",
            "--set",
            "render.renderer=workbench",
        ]
    )
    assert run.overrides == [
        "pipeline.frame_count=10",
        "render.renderer=workbench",
    ]

    batch = cli._parser().parse_args(
        [
            "batch",
            "--root",
            "/tmp/perpetua",
            "--gpu",
            "0",
            "--count",
            "20",
            "--parallel",
            "8",
        ]
    )
    assert batch.count == 20
    assert batch.parallel == 8


def test_preflight_requires_the_selected_gpu(monkeypatch) -> None:
    cli = _load_cli()
    commands = []
    monkeypatch.setattr(cli, "require_command", commands.append)
    monkeypatch.setattr(cli, "run", lambda command: "0\n2\n")

    cli._preflight(Path("/tmp/perpetua"), "2", check_storage=False)
    assert commands == ["singularity", "git", "nvidia-smi"]

    with pytest.raises(cli.DeploymentError, match="does not exist"):
        cli._preflight(Path("/tmp/perpetua"), "1", check_storage=False)

    with pytest.raises(cli.DeploymentError, match="numeric index"):
        cli._preflight(Path("/tmp/perpetua"), "auto", check_storage=False)


def test_runtime_format_detects_supported_versions_and_rejects_garbage(monkeypatch) -> None:
    cli = _load_cli()
    monkeypatch.setattr(cli, "run", lambda _command: "singularity version 3.1.7")
    assert cli._runtime_format() == "sandbox"
    monkeypatch.setattr(cli, "run", lambda _command: "singularity-ce version 4.2.0")
    assert cli._runtime_format() == "sif"
    monkeypatch.setattr(cli, "run", lambda _command: "unknown")
    with pytest.raises(cli.DeploymentError, match="could not parse"):
        cli._runtime_format()


def test_storage_preflight_checks_lock_budget_before_install(monkeypatch, tmp_path: Path) -> None:
    cli = _load_cli()
    commands = []
    budget_calls = []
    monkeypatch.setattr(cli, "require_command", commands.append)
    monkeypatch.setattr(cli, "run", lambda _command: "0\n")
    lock = object()
    budget = object()
    monkeypatch.setattr(cli, "load_deployment_lock", lambda path: lock)
    monkeypatch.setattr(cli, "available_bytes", lambda path: 123)
    monkeypatch.setattr(cli, "deployment_storage_budget", lambda value: budget)
    monkeypatch.setattr(
        cli,
        "require_storage",
        lambda available, observed: budget_calls.append((available, observed)),
    )

    cli._preflight(tmp_path / "install", "0", check_storage=True)
    assert commands == ["singularity", "git", "nvidia-smi"]
    assert budget_calls == [(123, budget)]


def test_install_uses_disposable_secret_copies_without_doctor(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    cli = _load_cli()
    hf = tmp_path / "hf-token"
    hf.write_text("hf-secret\n", encoding="utf-8")
    calls: dict[str, object] = {}

    monkeypatch.setattr(cli, "_require_sources", lambda: None)
    monkeypatch.setattr(cli, "_preflight", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli, "_runtime_format", lambda: "sandbox")

    def provision(arguments):
        calls["provision"] = arguments
        assert arguments.hf_token_file.read_text(encoding="utf-8") == "hf-secret\n"
        assert arguments.hf_token_file.stat().st_mode & 0o777 == 0o600
        return 0

    monkeypatch.setattr(cli.remote_worker, "provision", provision)

    assert (
        cli.command_install(
            SimpleNamespace(
                root=tmp_path / "deployment",
                hf_token_file=hf,
                gpu="0",
            )
        )
        == 0
    )
    assert hf.read_text(encoding="utf-8") == "hf-secret\n"
    provision = calls["provision"]
    assert provision.runtime_format == "sandbox"
    assert provision.source_root == str(cli.ROOT)
    assert capsys.readouterr().out == ""


def test_run_rejects_manifest_outside_pipeline_checkout(monkeypatch, tmp_path: Path) -> None:
    cli = _load_cli()
    monkeypatch.setattr(cli, "_require_sources", lambda: None)
    monkeypatch.setattr(cli, "_preflight", lambda *_args, **_kwargs: None)
    outside = tmp_path / "outside.toml"
    outside.write_text('[pipeline]\nkind = "indoor"\nname = "outside"\n', encoding="utf-8")

    with pytest.raises(cli.DeploymentError, match="under the pipeline checkout"):
        cli.command_run(
            SimpleNamespace(
                root=tmp_path / "deployment",
                manifest=outside,
                gpu="0",
                name=None,
                overrides=[],
            )
        )


def test_run_maps_manifest_worker_namespace_and_output(monkeypatch, tmp_path: Path, capsys) -> None:
    cli = _load_cli()
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    manifest = pipeline / "configs" / "runs" / "indoor" / "room.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[pipeline]\nkind = "indoor"\nname = "room"\n', encoding="utf-8"
    )
    monkeypatch.setattr(cli, "ROOT", pipeline)
    monkeypatch.setattr(cli, "_require_sources", lambda: None)
    monkeypatch.setattr(cli, "_preflight", lambda *_args, **_kwargs: None)
    observed = []
    monkeypatch.setattr(
        cli.remote_worker,
        "run_pipeline",
        lambda worker: observed.append(worker) or 0,
    )

    assert (
        cli.command_run(
            SimpleNamespace(
                root=tmp_path / "deployment",
                manifest=Path("configs/runs/indoor/room.toml"),
                gpu="2",
                name="custom",
                overrides=["a=1", "b=2"],
            )
        )
        == 0
    )
    worker = observed[0]
    assert worker.kind == "indoor"
    assert worker.manifest == Path("configs/runs/indoor/room.toml")
    assert worker.run_root.as_posix().startswith("/data/runs/indoor/custom-")
    assert worker.overrides == ["a=1", "b=2"]
    assert worker.gpu == "2"
    output = capsys.readouterr().out
    assert "run: custom-" in output
    assert f"output: {tmp_path / 'deployment' / 'perpetua-data' / 'runs' / 'indoor'}" in output


def test_run_rejects_invalid_manifest_name(monkeypatch, tmp_path: Path) -> None:
    cli = _load_cli()
    pipeline = tmp_path / "pipeline"
    manifest = pipeline / "bad.toml"
    pipeline.mkdir()
    manifest.write_text('[pipeline]\nkind = "indoor"\nname = "bad name"\n', encoding="utf-8")
    monkeypatch.setattr(cli, "ROOT", pipeline)
    monkeypatch.setattr(cli, "_require_sources", lambda: None)
    monkeypatch.setattr(cli, "_preflight", lambda *_args, **_kwargs: None)

    with pytest.raises(cli.DeploymentError, match="pipeline.name"):
        cli.command_run(
            SimpleNamespace(
                root=tmp_path / "deployment",
                manifest=manifest,
                gpu="0",
                name=None,
                overrides=[],
            )
        )


def test_batch_maps_manifest_and_local_output(monkeypatch, tmp_path: Path, capsys) -> None:
    cli = _load_cli()
    pipeline = tmp_path / "pipeline"
    manifest = pipeline / "configs/runs/indoor/production.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[pipeline]\nkind = "indoor"\nname = "perpetua"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "ROOT", pipeline)
    monkeypatch.setattr(cli, "_require_sources", lambda: None)
    monkeypatch.setattr(cli, "_preflight", lambda *_args, **_kwargs: None)
    observed = []
    monkeypatch.setattr(
        cli.remote_worker,
        "run_batch",
        lambda worker: observed.append(worker) or 0,
    )

    assert (
        cli.command_batch(
            SimpleNamespace(
                root=tmp_path / "deployment",
                manifest=Path("configs/runs/indoor/production.toml"),
                gpu="0",
                count=20,
                parallel=8,
                name="production-20",
            )
        )
        == 0
    )
    worker = observed[0]
    assert worker.manifest == Path("configs/runs/indoor/production.toml")
    assert worker.count == 20
    assert worker.parallel == 8
    assert worker.batch_name == "production-20"
    assert worker.gpu == "0"
    assert str(tmp_path / "deployment/perpetua-data/runs/perpetua-batches/production-20") in capsys.readouterr().out


@pytest.mark.parametrize("status", ["", "-abc third_party/infinigen", "+abc third_party/infinigen"])
def test_source_preflight_requires_the_recorded_submodule(monkeypatch, status) -> None:
    cli = _load_cli()
    monkeypatch.setattr(cli, "require_command", lambda _name: None)
    monkeypatch.setattr(cli, "run", lambda _command: status)
    with pytest.raises(cli.DeploymentError, match="submodule update"):
        cli._require_sources()
