import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from perpetua_runtime_support.manifest import (  # noqa: E402
    canonical_runtime_spec_digest,
    load_build_manifest,
)

INPUTS = {
    "runtime_support_sha256": "1" * 64,
    "python_lock_sha256": "2" * 64,
    "infinigen_native_sha256": "3" * 64,
    "kimodo_input_sha256": "4" * 64,
}
CONTRACT = {
    "runtime_spec_sha256": canonical_runtime_spec_digest(INPUTS),
    "inputs": INPUTS,
}


def _load_build_script():
    path = ROOT / "scripts" / "build_runtime_image.py"
    spec = importlib.util.spec_from_file_location("build_runtime_image", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_partition_script():
    path = ROOT / "scripts" / "partition_hashed_requirements.py"
    spec = importlib.util.spec_from_file_location("partition_hashed_requirements", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_writer_matches_exact_schema_two(tmp_path) -> None:
    output = tmp_path / "build-manifest.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "write_build_manifest.py"),
            "--output",
            str(output),
            "--runtime-spec-sha256",
            CONTRACT["runtime_spec_sha256"],
            "--runtime-support-sha256",
            INPUTS["runtime_support_sha256"],
            "--python-lock-sha256",
            INPUTS["python_lock_sha256"],
            "--infinigen-native-sha256",
            INPUTS["infinigen_native_sha256"],
            "--kimodo-input-sha256",
            INPUTS["kimodo_input_sha256"],
            "--python-version",
            "3.11.5",
            "--blender-version",
            "4.2.0",
            "--blender-python-version",
            "3.11.7",
            "--cuda-version",
            "12.1",
            "--torch-version",
            "2.5.1",
            "--warp-version",
            "1.15.0",
        ],
        check=True,
    )

    manifest = load_build_manifest(output)

    assert manifest == {
        "schema_version": 2,
        "runtime_spec_sha256": CONTRACT["runtime_spec_sha256"],
        "inputs": INPUTS,
        "runtime": {
            "python": "3.11.5",
            "blender": "4.2.0",
            "blender_python": "3.11.7",
            "cuda": "12.1",
            "pytorch": "2.5.1",
            "warp": "1.15.0",
        },
    }
    assert "commit" not in output.read_text(encoding="utf-8")


def test_build_runner_preserves_git_submodule_status_prefix(monkeypatch) -> None:
    build = _load_build_script()
    completed = subprocess.CompletedProcess(
        ["git", "submodule", "status"], 0, stdout=" abc123 path\n", stderr=""
    )
    monkeypatch.setattr(build.subprocess, "run", lambda *args, **kwargs: completed)

    assert build._run(("git", "submodule", "status")) == " abc123 path"


def test_runtime_lock_and_build_arguments_have_one_value_for_every_pin() -> None:
    build = _load_build_script()
    lock = build._load_lock(ROOT / "runtime" / "runtime-lock.toml")
    arguments = dict(build._build_arguments(lock, CONTRACT))

    assert lock["native_sources"]["kimodo"] == {
        "repository": "https://github.com/nv-tlabs/kimodo.git",
        "commit": "1aece8c124d73d255ceff5086d983b844c9f4e94",
    }
    extension_arguments = {}
    for extension_id, prefix in build._BLENDER_EXTENSIONS.items():
        extension = lock["blender_extensions"][extension_id]
        extension_arguments.update(
            {
                f"{prefix}_VERSION": extension["version"],
                f"{prefix}_SHA256": extension["archive_sha256"],
                f"{prefix}_URL": extension["archive_url"],
            }
        )
    assert arguments == {
        "CONDA_BASE": lock["container"]["conda_base"],
        "CUDA_BASE": lock["container"]["cuda_base"],
        "PYTHON_VERSION": lock["runtime"]["python"],
        "PYTHON_ABI": lock["runtime"]["python_abi"],
        "BLENDER_PYTHON_ABI": lock["runtime"]["blender_python_abi"],
        "PIP_VERSION": lock["runtime"]["pip"],
        "SETUPTOOLS_VERSION": lock["runtime"]["setuptools"],
        "WHEEL_VERSION": lock["runtime"]["wheel"],
        "CYTHON_VERSION": lock["runtime"]["cython"],
        "TORCH_VERSION": lock["runtime"]["pytorch"],
        "TORCH_INDEX_URL": lock["runtime"]["torch_index_url"],
        "CUDA_VERSION": lock["runtime"]["cuda"],
        "WARP_VERSION": lock["runtime"]["warp"],
        "BVHIO_VERSION": lock["runtime"]["bvhio"],
        "BLENDER_VERSION": lock["runtime"]["blender"],
        "BLENDER_SHA256": lock["runtime"]["blender_sha256"],
        "BPY_VERSION": lock["runtime"]["bpy"],
        "BPY_WHEEL_METADATA_TAG": lock["runtime"]["bpy_wheel_metadata_tag"],
        "PERPETUA_RUNTIME_SPEC_SHA256": CONTRACT["runtime_spec_sha256"],
        "PERPETUA_RUNTIME_SUPPORT_SHA256": INPUTS["runtime_support_sha256"],
        "PERPETUA_PYTHON_LOCK_SHA256": INPUTS["python_lock_sha256"],
        "PERPETUA_INFINIGEN_NATIVE_SHA256": INPUTS["infinigen_native_sha256"],
        "PERPETUA_KIMODO_INPUT_SHA256": INPUTS["kimodo_input_sha256"],
        **extension_arguments,
    }


def test_runtime_lock_rejects_unpinned_blender_extensions(tmp_path) -> None:
    build = _load_build_script()
    valid = (ROOT / "runtime" / "runtime-lock.toml").read_text(encoding="utf-8")
    antlandscape_sha256 = (
        "230571bc14c50952f3af99b70fdb365cf0cee503382975dc38149407a5a4c8c0"
    )
    invalid_locks = {
        "unexpected-extension": valid.replace(
            "[blender_extensions.real_snow]",
            "[blender_extensions.unreviewed_addon]",
        ),
        "malformed-digest": valid.replace(antlandscape_sha256, "not-a-digest"),
        "untrusted-url": valid.replace(
            "https://extensions.blender.org/download/"
            f"sha256:{antlandscape_sha256}/",
            f"https://example.com/download/sha256:{antlandscape_sha256}/",
            1,
        ),
    }

    for name, lock_text in invalid_locks.items():
        lock_path = tmp_path / f"{name}.toml"
        lock_path.write_text(lock_text, encoding="utf-8")
        with pytest.raises(build.BuildConfigurationError):
            build._load_lock(lock_path)


def test_build_command_uses_named_contexts_contract_and_metadata(tmp_path) -> None:
    build = _load_build_script()
    lock = build._load_lock(ROOT / "runtime" / "runtime-lock.toml")
    metadata = tmp_path / "metadata.json"

    command = build._build_command(
        lock=lock,
        contract=CONTRACT,
        pipeline=ROOT,
        infinigen=ROOT / "third_party" / "infinigen",
        kimodo=ROOT.parent / "perpetua-data" / "toolchains" / "kimodo",
        tag="perpetua:test",
        metadata=metadata,
        push=False,
    )

    assert command[:3] == ["docker", "buildx", "build"]
    assert "--load" in command
    assert "infinigen=" + str(ROOT / "third_party" / "infinigen") in command
    assert (
        "kimodo=" + str(ROOT.parent / "perpetua-data" / "toolchains" / "kimodo")
        in command
    )
    assert command[command.index("--metadata-file") + 1] == str(metadata)
    assert (
        f"PERPETUA_RUNTIME_SPEC_SHA256={CONTRACT['runtime_spec_sha256']}" in command
    )
    assert command[-1] == str(ROOT)


def test_dockerfile_defaults_match_the_machine_consumed_lock() -> None:
    build = _load_build_script()
    lock = build._load_lock(ROOT / "runtime" / "runtime-lock.toml")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    defaults = dict(re.findall(r"^ARG ([A-Z0-9_]+)=(.+)$", dockerfile, re.MULTILINE))
    expected = dict(build._build_arguments(lock, CONTRACT))

    for name, value in expected.items():
        if name.startswith("PERPETUA_"):
            continue
        assert defaults[name] == value


def test_kimodo_native_fetches_are_immutable_and_patch_is_fail_closed() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    patch = ROOT / "runtime" / "patches" / "kimodo-motion-correction-no-ipo.patch"
    patch_text = patch.read_text(encoding="utf-8")

    assert "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF" in patch_text
    assert "8a099e44b3d5f85b20f05828d919d2332a8de841" in patch_text
    assert "3147391d946bb4b6c68edd901f2add6ac1f31f8c" in patch_text
    assert "+        GIT_TAG v2.11.1" not in patch_text
    assert "+        GIT_TAG 3.4.0" not in patch_text
    check = "git apply --check /tmp/kimodo.patch"
    apply = "git apply /tmp/kimodo.patch"
    assert dockerfile.index(check) < dockerfile.index(apply)


def test_runtime_dependencies_are_hash_locked_and_never_resolved_in_image() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    lock = (ROOT / "runtime" / "python-requirements.lock").read_text(
        encoding="utf-8"
    )
    runtime_base = dockerfile.split("FROM runtime_base AS kimodo_wheels", maxsplit=1)[0]

    assert "torch==2.5.1+cu121" in lock
    assert "warp-lang==1.15.0" in lock
    assert re.search(r"^infinigen==", lock, re.MULTILINE) is None
    assert re.search(r"^perpetua==", lock, re.MULTILINE) is None
    assert "--hash=sha256:" in lock
    assert runtime_base.count("--require-hashes") == 5
    assert runtime_base.count("--no-cache-dir") == 5
    assert sum(line.strip() == "--no-deps \\" for line in runtime_base.splitlines()) == 5
    for suffix in ("a-m", "nvidia", "n-s", "torch", "t-z"):
        assert (
            "--requirement /opt/perpetua-runtime/python-requirements.d/"
            f"python-requirements-{suffix}.lock"
        ) in runtime_base
    assert 'pip install ".[runtime]"' not in dockerfile
    assert 'pip install ".[terrain]"' not in dockerfile


def test_hashed_lock_partitions_are_disjoint_complete_and_still_hashed() -> None:
    partition = _load_partition_script()
    lock = (ROOT / "runtime" / "python-requirements.lock").read_text(
        encoding="utf-8"
    )

    outputs = partition.partition_hashed_requirements(lock)
    expected = {
        match.group(1).lower().replace("_", "-").replace(".", "-")
        for match in re.finditer(
            r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", lock, re.MULTILINE
        )
    }
    observed: dict[str, str] = {}
    for group, content in outputs.items():
        names = {
            match.group(1).lower().replace("_", "-").replace(".", "-")
            for match in re.finditer(
                r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", content, re.MULTILINE
            )
        }
        assert names
        assert content.count("--hash=sha256:") >= len(names)
        for name in names:
            assert name not in observed
            observed[name] = group

    assert set(observed) == expected
    assert {name for name, group in observed.items() if group == "nvidia"} == {
        name for name in expected if name.startswith("nvidia-")
    }
    assert {name for name, group in observed.items() if group == "torch"} == {
        "torch",
        "triton",
    }


def test_final_image_contains_support_kimodo_and_only_infinigen_native_files() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    final = dockerfile.split("FROM runtime_base AS runtime", maxsplit=1)[1]

    assert "COPY src/perpetua_runtime_support" in final
    assert "scripts/blender_runtime_smoke.py" in final
    assert "COPY --from=infinigen_native /opt/perpetua-native/infinigen" in final
    assert "COPY . /opt/perpetua" not in dockerfile
    assert "/opt/infinigen" not in final
    assert "importlib.util.find_spec('perpetua') is None" in final
    assert "importlib.util.find_spec('infinigen') is None" in final
    assert "! find /opt/perpetua-native/infinigen -type f -name '*.py'" in dockerfile


def test_blender_can_import_the_dependency_environment() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "PYTHONPATH=/opt/perpetua/lib/python3.11/site-packages" in dockerfile
    assert "/opt/blender/blender --background --python-use-system-env" in dockerfile


def test_runtime_image_label_and_manifest_share_the_contract_digest() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert (
        'org.perpetua.runtime-spec.sha256="${PERPETUA_RUNTIME_SPEC_SHA256}"'
        in dockerfile
    )
    assert "org.opencontainers.image.revision" not in dockerfile
    assert "--runtime-spec-sha256 \"${PERPETUA_RUNTIME_SPEC_SHA256}\"" in dockerfile


def test_dockerfile_uses_fail_closed_bpy_dependency_check() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "/opt/perpetua-runtime/scripts/check_runtime_dependencies.py" in dockerfile
    assert '--known-bpy-wheel-tag "${BPY_WHEEL_METADATA_TAG}"' in dockerfile
    assert "pip check ||" not in dockerfile


def test_sibling_sources_are_sanitized_before_build_stages() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM source_tools AS kimodo_source" in dockerfile
    assert "FROM source_tools AS infinigen_source" in dockerfile
    assert "git submodule foreach --recursive 'git clean -dffX'" in dockerfile
    assert dockerfile.count("find . -name .git -prune -exec rm -rf {} +") == 2
    assert "COPY --from=kimodo_source /source /build/kimodo" in dockerfile
    assert "COPY --from=infinigen_source /source /build/infinigen" in dockerfile


def test_check_only_emits_only_the_validated_runtime_contract(capsys, monkeypatch) -> None:
    build = _load_build_script()
    monkeypatch.setattr(
        build,
        "_verify_checkout",
        lambda name, repository, **kwargs: Path(repository).resolve(),
    )
    monkeypatch.setattr(build, "_compute_contract", lambda *args: CONTRACT)

    result = build.main(["--check-only"])

    assert result == 0
    assert json.loads(capsys.readouterr().out) == CONTRACT


def test_lock_update_command_is_target_specific_and_reproducible() -> None:
    script = (ROOT / "scripts" / "update_python_requirements_lock.py").read_text(
        encoding="utf-8"
    )

    assert 'UV_VERSION = "0.9.27"' in script
    assert '"3.11"' in script
    assert '"x86_64-manylinux_2_28"' in script
    assert '"cu121"' in script
    assert '"--generate-hashes"' in script
    assert "candidate.read_bytes() != LOCK.read_bytes()" in script
