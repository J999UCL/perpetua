import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_installer_initialises_submodule_and_forwards_arguments(tmp_path: Path) -> None:
    repository = tmp_path / "perpetua"
    runs = repository / "configs/runs/indoor"
    runs.mkdir(parents=True)
    name = "single-room-pointtracking-4actors-240"
    (runs / f"{name}.example.toml").write_text("example\n")
    for relative in ("scripts/install-container.sh", "tools/local_container.py"):
        (repository / relative).parent.mkdir(exist_ok=True)
    shutil.copy(ROOT / "scripts/install-container.sh", repository / "scripts")
    (repository / "tools/local_container.py").write_text(
        "import sys; print('ARGS', *sys.argv[1:])\n"
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    git = binaries / "git"
    git.write_text('#!/bin/sh\necho "GIT $*"\n')
    git.chmod(0o755)

    completed = subprocess.run(
        ["bash", str(repository / "scripts/install-container.sh"), "--root", "/x", "--gpu", "0"],
        env={**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}"},
        capture_output=True, text=True, check=True,
    )

    assert "submodule update --init --recursive" in completed.stdout
    assert "ARGS install --root /x --gpu 0" in completed.stdout
    assert (runs / f"{name}.toml").read_text() == "example\n"
