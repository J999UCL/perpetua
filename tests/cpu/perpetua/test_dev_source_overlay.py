import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from perpetua.dev_source_overlay import prepare_overlay


def _package(root: Path, name: str, body: str = "") -> None:
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(body, encoding="utf-8")


def test_overlay_links_mounted_python_and_only_installed_native(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    overlay = tmp_path / "overlay"
    _package(source, "infinigen", "ORIGIN = 'source'\n")
    _package(source / "infinigen", "terrain")
    _package(source, "infinigen2")
    _package(source, "infinigen_examples")
    _package(installed, "infinigen")
    _package(installed / "infinigen", "terrain")
    native = installed / "infinigen" / "terrain" / "native.so"
    native.write_bytes(b"native-placeholder")
    stale_python = installed / "infinigen" / "stale.py"
    stale_python.write_text("ORIGIN = 'installed'\n", encoding="utf-8")
    _package(installed, "infinigen2")
    _package(installed, "infinigen_examples")
    monkeypatch.setenv("PERPETUA_INFINIGEN_DEV_SOURCE", str(source))
    monkeypatch.setenv("PERPETUA_INFINIGEN_INSTALLED_ROOT", str(installed))

    source_root, installed_root, native_count = prepare_overlay(overlay)

    assert source_root == source
    assert installed_root == installed
    assert native_count == 1
    assert stat.S_IMODE(overlay.stat().st_mode) == 0o755
    assert (overlay / "infinigen/__init__.py").resolve() == (
        source / "infinigen/__init__.py"
    )
    assert (overlay / "infinigen/terrain/native.so").resolve() == native
    assert not (overlay / "infinigen/stale.py").exists()

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(overlay)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import infinigen, json; print(json.dumps({'python': infinigen.ORIGIN}))",
        ],
        text=True,
        capture_output=True,
        check=True,
        env=environment,
    )
    assert json.loads(completed.stdout) == {"python": "source"}
