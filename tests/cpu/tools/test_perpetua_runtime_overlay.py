import json
import os
import subprocess
import sys
from pathlib import Path

from perpetua_runtime_support.overlay import prepare_infinigen_overlay


def _package(root: Path, name: str) -> None:
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")


def test_overlay_exposes_infinigen_nature_configs_as_a_gin_namespace(tmp_path) -> None:
    repository = tmp_path / "source"
    source = repository / "src"
    native = tmp_path / "native"
    overlay = tmp_path / "overlay"
    for root in (source, native):
        _package(root, "infinigen")
        _package(root, "infinigen2")
        _package(root, "infinigen_examples")
    configs = source / "infinigen_examples" / "configs_nature"
    configs.mkdir()
    (configs / "base.gin").write_text("# config\n", encoding="utf-8")
    (native / "infinigen" / "native.so").write_bytes(b"native")

    prepare_infinigen_overlay(repository, native, overlay)

    alias = overlay / "configs_nature"
    assert (alias / "__init__.py").is_file()
    assert (alias / "base.gin").resolve() == configs / "base.gin"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util, json; print(json.dumps(importlib.util.find_spec('configs_nature').origin))",
        ],
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(overlay)},
    )
    assert json.loads(completed.stdout) == str(alias / "__init__.py")
