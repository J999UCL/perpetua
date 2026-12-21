import subprocess
from pathlib import Path

import pytest

from perpetua_runtime_support import fingerprints
from perpetua_runtime_support.errors import RuntimeContractError
from perpetua_runtime_support.fingerprints import (
    compute_image_contract,
    inspect_source_contract,
)
from perpetua_runtime_support.manifest import canonical_runtime_spec_digest


def _git(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _init(repository: Path) -> None:
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.name", "Perpetua Tests")
    _git(repository, "config", "user.email", "perpetua-tests@example.invalid")


def _write_files(repository: Path, paths: set[str] | frozenset[str]) -> None:
    for relative in sorted(paths):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content:{relative}\n", encoding="utf-8")


def _commit_all(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "-m", message)
    return _git(repository, "rev-parse", "HEAD")


def _pipeline_repository(tmp_path: Path, name: str = "pipeline") -> tuple[Path, str]:
    repository = tmp_path / name
    _init(repository)
    _write_files(
        repository,
        fingerprints._RUNTIME_SUPPORT_FILES | fingerprints._PYTHON_LOCK_FILES,
    )
    _write_files(
        repository,
        {
            "bin/perpetua",
            "runtime/patches/runtime.patch",
            "src/perpetua_runtime_support/__init__.py",
            "src/perpetua/camera/pipeline.py",
        },
    )
    return repository, _commit_all(repository, "pipeline inputs")


def _submodule_repository(tmp_path: Path, name: str) -> Path:
    repository = tmp_path / name
    _init(repository)
    _write_files(repository, {"source.txt"})
    _commit_all(repository, "submodule source")
    return repository


def _infinigen_repository(tmp_path: Path, name: str = "infinigen") -> tuple[Path, str]:
    repository = tmp_path / name
    _init(repository)
    _write_files(repository, fingerprints._INFINIGEN_BUILD_FILES - {".gitmodules"})
    _write_files(
        repository,
        {
            "src/infinigen/terrain/source/cuda/core.cu",
            "src/infinigen/terrain/marching_cubes/core.pyx",
            "src/infinigen/assets/utils/geometry/cpp_utils/bnurbs.pyx",
        },
    )
    for index, relative in enumerate(sorted(fingerprints._INFINIGEN_NATIVE_GITLINKS)):
        source = _submodule_repository(tmp_path, f"submodule-{name}-{index}")
        _git(
            repository,
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "--quiet",
            str(source),
            relative,
        )
    return repository, _commit_all(repository, "Infinigen native inputs")


def _kimodo_repository(tmp_path: Path, name: str = "kimodo") -> tuple[Path, str]:
    repository = tmp_path / name
    _init(repository)
    _write_files(repository, fingerprints._KIMODO_BUILD_FILES)
    _write_files(
        repository,
        {
            "kimodo/model/load_model.py",
            "MotionCorrection/src/cpp/BindingsPython.cpp",
        },
    )
    return repository, _commit_all(repository, "Kimodo inputs")


def _contract(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    pipeline, _ = _pipeline_repository(tmp_path)
    infinigen, _ = _infinigen_repository(tmp_path)
    kimodo, _ = _kimodo_repository(tmp_path)
    return pipeline, infinigen, kimodo, compute_image_contract(
        pipeline, infinigen, kimodo
    )


def test_image_contract_has_exact_content_inputs_and_canonical_spec(tmp_path) -> None:
    pipeline, infinigen, kimodo, contract = _contract(tmp_path)

    assert set(contract) == {"runtime_spec_sha256", "inputs"}
    assert set(contract["inputs"]) == {
        "runtime_support_sha256",
        "python_lock_sha256",
        "infinigen_native_sha256",
        "kimodo_input_sha256",
    }
    assert contract["runtime_spec_sha256"] == canonical_runtime_spec_digest(
        contract["inputs"]
    )
    assert contract == compute_image_contract(pipeline, infinigen, kimodo)


def test_unrelated_pipeline_commit_can_match_without_ancestry_rule(tmp_path) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    expected = {
        name: contract["inputs"][name]
        for name in ("runtime_support_sha256", "python_lock_sha256")
    }
    tree = _git(pipeline, "rev-parse", "HEAD^{tree}")
    target = _git(
        pipeline, "commit-tree", tree, "-m", "unrelated but content-compatible"
    )
    _git(pipeline, "checkout", "--quiet", "--detach", target)

    result = inspect_source_contract(
        pipeline, expected_digests=expected, kind="pipeline"
    )

    assert result == {"commit": target, "fingerprints": expected}


@pytest.mark.parametrize(
    "relative_path",
    [
        "bin/perpetua",
        "src/perpetua/camera/pipeline.py",
    ],
)
def test_live_repository_change_records_new_commit_without_changing_contract(
    tmp_path, relative_path: str
) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    expected = {
        name: contract["inputs"][name]
        for name in ("runtime_support_sha256", "python_lock_sha256")
    }
    source = pipeline / relative_path
    source.write_text("LIVE = 'changed'\n", encoding="utf-8")
    target = _commit_all(pipeline, "live Python change")

    result = inspect_source_contract(
        pipeline, expected_digests=expected, kind="pipeline"
    )

    assert result["commit"] == target
    assert result["fingerprints"] == expected


@pytest.mark.parametrize(
    ("relative_path", "digest_name"),
    [
        ("Dockerfile", "runtime_support_sha256"),
        ("scripts/partition_hashed_requirements.py", "runtime_support_sha256"),
        ("runtime/python-requirements.lock", "python_lock_sha256"),
    ],
)
def test_selected_pipeline_content_mismatch_is_rejected(
    tmp_path, relative_path: str, digest_name: str
) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    expected = {
        name: contract["inputs"][name]
        for name in ("runtime_support_sha256", "python_lock_sha256")
    }
    (pipeline / relative_path).write_text("different\n", encoding="utf-8")
    _commit_all(pipeline, "change selected content")

    with pytest.raises(RuntimeContractError, match=digest_name):
        inspect_source_contract(
            pipeline, expected_digests=expected, kind="pipeline"
        )


def test_selected_file_mode_is_part_of_fingerprint(tmp_path) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    expected = {
        name: contract["inputs"][name]
        for name in ("runtime_support_sha256", "python_lock_sha256")
    }
    (pipeline / "Dockerfile").chmod(0o755)
    _git(pipeline, "add", "--", "Dockerfile")
    _git(pipeline, "commit", "--quiet", "-m", "change selected mode")

    with pytest.raises(RuntimeContractError, match="runtime_support_sha256"):
        inspect_source_contract(
            pipeline, expected_digests=expected, kind="pipeline"
        )


def test_dirty_or_untracked_checkout_is_rejected(tmp_path) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    (pipeline / "untracked.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(RuntimeContractError, match="must be clean"):
        inspect_source_contract(
            pipeline,
            expected_digests={
                name: contract["inputs"][name]
                for name in ("runtime_support_sha256", "python_lock_sha256")
            },
            kind="pipeline",
        )


def test_prospective_commit_is_fingerprinted_without_checking_it_out(tmp_path) -> None:
    pipeline, _infinigen, _kimodo, contract = _contract(tmp_path)
    base = _git(pipeline, "rev-parse", "HEAD")
    source = pipeline / "src/perpetua/camera/pipeline.py"
    source.write_text("TARGET = True\n", encoding="utf-8")
    target = _commit_all(pipeline, "prospective live source")
    _git(pipeline, "checkout", "--quiet", "--detach", base)

    result = inspect_source_contract(
        pipeline,
        expected_digests={
            name: contract["inputs"][name]
            for name in ("runtime_support_sha256", "python_lock_sha256")
        },
        target_commit=target,
        kind="pipeline",
    )

    assert result["commit"] == target


def test_infinigen_gitlink_identity_is_fingerprinted(tmp_path) -> None:
    _pipeline, infinigen, _kimodo, contract = _contract(tmp_path)
    relative = sorted(fingerprints._INFINIGEN_NATIVE_GITLINKS)[0]
    submodule = infinigen / relative
    source_repository = Path(_git(submodule, "remote", "get-url", "origin"))
    (source_repository / "source.txt").write_text("new gitlink content\n", encoding="utf-8")
    new_commit = _commit_all(source_repository, "new submodule commit")
    _git(submodule, "fetch", "--quiet", "origin")
    _git(submodule, "checkout", "--quiet", new_commit)
    _commit_all(infinigen, "advance native gitlink")

    with pytest.raises(RuntimeContractError, match="infinigen_native_sha256"):
        inspect_source_contract(
            infinigen,
            expected_digests={
                "infinigen_native_sha256": contract["inputs"][
                    "infinigen_native_sha256"
                ]
            },
            kind="infinigen",
        )


def test_uninitialized_infinigen_submodule_is_rejected(tmp_path) -> None:
    _pipeline, infinigen, _kimodo, contract = _contract(tmp_path)
    relative = sorted(fingerprints._INFINIGEN_NATIVE_GITLINKS)[0]
    _git(infinigen, "submodule", "deinit", "--quiet", "-f", relative)

    with pytest.raises(RuntimeContractError, match="recursively initialized"):
        inspect_source_contract(
            infinigen,
            expected_digests={
                "infinigen_native_sha256": contract["inputs"][
                    "infinigen_native_sha256"
                ]
            },
            kind="infinigen",
        )


def test_expected_digest_keys_are_exact(tmp_path) -> None:
    pipeline, _ = _pipeline_repository(tmp_path)

    with pytest.raises(RuntimeContractError, match="expected digest fields"):
        inspect_source_contract(
            pipeline,
            expected_digests={"runtime_support_sha256": "1" * 64},
            kind="pipeline",
        )
