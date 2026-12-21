import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load_check_script():
    path = ROOT / "scripts" / "check_runtime_dependencies.py"
    spec = importlib.util.spec_from_file_location("check_runtime_dependencies", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Distribution:
    version = "4.2.0"

    def read_text(self, filename):
        assert filename == "WHEEL"
        return "Wheel-Version: 1.0\nTag: cp39-cp39-manylinux_2_28_x86_64\n"


def _configure_locked_linux_runtime(check, monkeypatch, completed):
    monkeypatch.setattr(check.platform, "system", lambda: "Linux")
    monkeypatch.setattr(check.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        check.importlib.metadata, "distribution", lambda _name: _Distribution()
    )
    monkeypatch.setattr(
        check.importlib,
        "import_module",
        lambda _name: SimpleNamespace(app=SimpleNamespace(version=(4, 2, 0))),
    )
    monkeypatch.setattr(check.subprocess, "run", lambda *_args, **_kwargs: completed)


def test_accepts_only_the_locked_bpy_wheel_metadata_defect(monkeypatch, capsys):
    check = _load_check_script()
    _configure_locked_linux_runtime(
        check,
        monkeypatch,
        subprocess.CompletedProcess(
            [], 1, stdout="bpy 4.2.0 is not supported on this platform\n", stderr=""
        ),
    )

    check.check_runtime_dependencies(
        bpy_version="4.2.0",
        python_abi="3.11",
        target_platform="linux/amd64",
        known_bpy_wheel_tag="cp39-cp39-manylinux_2_28_x86_64",
    )

    assert "accepted audited bpy 4.2.0" in capsys.readouterr().out


def test_rejects_every_other_pip_check_failure(monkeypatch):
    check = _load_check_script()
    _configure_locked_linux_runtime(
        check,
        monkeypatch,
        subprocess.CompletedProcess(
            [], 1, stdout="some-package 1.0 requires missing-package\n", stderr=""
        ),
    )

    with pytest.raises(check.RuntimeDependencyError, match="outside the audited"):
        check.check_runtime_dependencies(
            bpy_version="4.2.0",
            python_abi="3.11",
            target_platform="linux/amd64",
            known_bpy_wheel_tag="cp39-cp39-manylinux_2_28_x86_64",
        )
