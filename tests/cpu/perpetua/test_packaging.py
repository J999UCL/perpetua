import stat
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_standalone_package_exposes_unified_entrypoint() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]

    assert project["name"] == "perpetua"
    assert project["requires-python"] == "==3.11.*"
    assert project["scripts"] == {
        "perpetua": "perpetua.cli:main",
    }


def test_live_repository_exposes_unified_launcher() -> None:
    launcher = ROOT / "bin" / "perpetua"
    content = launcher.read_text(encoding="utf-8")

    assert launcher.stat().st_mode & stat.S_IXUSR
    assert content == (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "\n"
        'exec /opt/perpetua/bin/python -m perpetua.cli "$@"\n'
    )


def test_runtime_dependencies_are_owned_by_the_pipeline_package() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]

    assert "infinigen[terrain]==2.0.0a1+perpetua.1" in project["dependencies"]
    assert "warp-lang==1.15.0" in project["optional-dependencies"]["runtime"]


def test_runtime_lock_contains_only_dependency_and_platform_pins() -> None:
    lock = tomllib.loads(
        (ROOT / "runtime" / "runtime-lock.toml").read_text(encoding="utf-8")
    )

    assert lock["schema_version"] == 2
    assert set(lock) == {
        "schema_version",
        "native_sources",
        "blender_extensions",
        "runtime",
        "container",
    }
    assert lock["native_sources"]["kimodo"] == {
        "repository": "https://github.com/nv-tlabs/kimodo.git",
        "commit": "1aece8c124d73d255ceff5086d983b844c9f4e94",
    }
    assert lock["runtime"]["python"] == "3.11.5"
    assert lock["runtime"]["blender"] == "4.2.0"
    assert lock["runtime"]["cuda"] == "12.1"
    assert lock["runtime"]["pytorch"] == "2.5.1"
    assert lock["runtime"]["warp"] == "1.15.0"
    assert lock["runtime"]["cython"] == "3.1.2"
    assert set(lock["blender_extensions"]) == {
        "antlandscape",
        "extra_mesh_objects",
        "real_snow",
    }
    for extension in lock["blender_extensions"].values():
        assert extension["archive_url"].startswith(
            "https://extensions.blender.org/download/"
            f"sha256:{extension['archive_sha256']}/"
        )
    assert "@sha256:" in lock["container"]["conda_base"]
    assert "@sha256:" in lock["container"]["cuda_base"]


def test_compose_runs_an_exact_prebuilt_image_without_building_or_pulling() -> None:
    compose = (ROOT / "compose.dev.yaml").read_text(encoding="utf-8")

    assert "image: ${PERPETUA_IMAGE_REF:?" in compose
    assert "pull_policy: never" in compose
    assert "PERPETUA_IMAGE_DIGEST: ${PERPETUA_IMAGE_DIGEST:?" in compose
    assert "PERPETUA_RUNTIME_ARTIFACT_FORMAT: docker" in compose
    assert "PERPETUA_RUNTIME_ARTIFACT_DIGEST: ${PERPETUA_IMAGE_DIGEST:?" in compose
    assert "PERPETUA_BUILD_MANIFEST: /opt/perpetua-runtime/build-manifest.json" in compose
    assert "PERPETUA_RUNTIME_IDENTITY: /run/perpetua/runtime-identity.json" in compose
    assert "PERPETUA_RUNTIME_TEMP_ROOT: /run/perpetua" in compose
    assert "development:${PERPETUA_COMMIT}" not in compose
    assert "build:" not in compose
    assert "KIMODO_CONTEXT" not in compose


def test_compose_mounts_the_source_tree_read_only() -> None:
    compose = (ROOT / "compose.dev.yaml").read_text(encoding="utf-8")

    assert "source: ." in compose
    assert "target: /workspace/perpetua" in compose
    assert compose.count("read_only: true") == 1
    assert compose.count("create_host_path: false") == 1
    assert (
        "PERPETUA_PIPELINE_SOURCE_ROOT: /workspace/perpetua" in compose
    )
    assert "PERPETUA_INFINIGEN_SOURCE_ROOT: /workspace/perpetua/third_party/infinigen" in compose
    assert "PERPETUA_INFINIGEN_DEV_SOURCE: /workspace/perpetua/third_party/infinigen/src" in compose
    assert "PERPETUA_INFINIGEN_NATIVE_ROOT: /opt/perpetua-native/infinigen" in compose
    assert "PERPETUA_INFINIGEN_INSTALLED_ROOT" not in compose
    assert (
        "PYTHONPATH: /workspace/perpetua/src:"
        "/workspace/perpetua/third_party/infinigen/src:/opt/perpetua/lib/python3.11/site-packages"
        in compose
    )
    assert (
        "entrypoint: /opt/perpetua-runtime/scripts/docker-dev-entrypoint.sh"
        in compose
    )


def test_development_entrypoints_share_image_owned_neutral_bootstrap() -> None:
    docker_entrypoint = (ROOT / "scripts" / "docker-dev-entrypoint.sh").read_text(
        encoding="utf-8"
    )
    neutral_entrypoint = (
        ROOT / "scripts" / "container-dev-entrypoint.sh"
    ).read_text(encoding="utf-8")
    singularity_entrypoint = (
        ROOT / "scripts" / "singularity-dev-entrypoint.sh"
    ).read_text(encoding="utf-8")

    trusted_neutral = "/opt/perpetua-runtime/scripts/container-dev-entrypoint.sh"
    assert trusted_neutral in docker_entrypoint
    assert "/usr/local/bin/docker-entrypoint" in docker_entrypoint
    assert "prepare_dev_source_overlay.py" not in docker_entrypoint

    assert (
        "/workspace/perpetua/scripts/container-dev-entrypoint.sh"
        in singularity_entrypoint
    )
    assert "/usr/local/bin/docker-entrypoint" not in singularity_entrypoint
    assert "PERPETUA_RUNTIME_ARTIFACT_FORMAT:-}" in singularity_entrypoint
    assert "sif|sandbox" in singularity_entrypoint

    assert "/opt/perpetua/bin/python -m perpetua_runtime_support.bootstrap" in neutral_entrypoint
    assert "PERPETUA_RUNTIME_IDENTITY" in neutral_entrypoint
    assert 'export PATH="${PERPETUA_PIPELINE_SOURCE_ROOT}/bin:${PATH}"' in neutral_entrypoint
    assert "exec \"$@\"" in neutral_entrypoint


def test_neutral_entrypoint_bootstraps_overlay_before_live_launcher() -> None:
    entrypoint = (ROOT / "scripts" / "container-dev-entrypoint.sh").read_text(
        encoding="utf-8"
    )

    bootstrap = entrypoint.index(
        "/opt/perpetua/bin/python -m perpetua_runtime_support.bootstrap"
    )
    live_path = entrypoint.index(
        'export PATH="${PERPETUA_PIPELINE_SOURCE_ROOT}/bin:${PATH}"'
    )
    execute = entrypoint.index('exec "$@"')
    assert bootstrap < live_path < execute
    assert "|| true" not in entrypoint


def test_runtime_image_does_not_bake_application_launchers() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "runtime-cli-dispatch.sh" not in dockerfile
    assert "perpetua-indoor" not in dockerfile
    assert "perpetua-actor" not in dockerfile
    assert "perpetua-camera" not in dockerfile
    assert "perpetua-render" not in dockerfile
    assert "perpetua-track" not in dockerfile
    assert not (ROOT / "scripts" / "runtime-cli-dispatch.sh").exists()
    assert not (ROOT / "src" / "perpetua_runtime_support" / "dispatch.py").exists()


def test_runtime_image_precreates_singularity_bind_and_temp_paths() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "PERPETUA_RUNTIME_TEMP_ROOT=/run/perpetua" in dockerfile
    assert "/workspace/perpetua" in dockerfile
    assert 'install -d -m 1777 "${PERPETUA_RUNTIME_TEMP_ROOT}"' in dockerfile


def test_runtime_image_bakes_required_blender_extensions_for_offline_use() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    smoke = (ROOT / "scripts" / "blender_runtime_smoke.py").read_text(
        encoding="utf-8"
    )

    assert "BLENDER_USER_EXTENSIONS=/opt/perpetua-blender-extensions" in dockerfile
    assert dockerfile.count("--command extension install-file") == 3
    assert dockerfile.count("sha256sum --check --strict") >= 4
    assert 'install -d -m 1777 "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache"' in dockerfile
    assert (
        'ln -s "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache"' in dockerfile
    )
    assert (
        'rm -f "${PERPETUA_RUNTIME_TEMP_ROOT}/blender-extension-cache/compat.dat"'
        in dockerfile
    )
    for extension_id in ("antlandscape", "extra_mesh_objects", "real_snow"):
        module = f"bl_ext.blender_org.{extension_id}"
        assert module in dockerfile
        assert module in smoke
