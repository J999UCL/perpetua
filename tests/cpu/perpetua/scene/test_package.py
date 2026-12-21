from __future__ import annotations

import json
from pathlib import Path

import pytest

from perpetua.pipelines.shared.contracts.scene_package import (
    Timeline,
    load_scene_package,
)
from perpetua.pipelines.shared.scene.package import (
    ScenePackageSources,
    _hardlink_scene,
    publish_scene_package,
)


def _json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sources(
    tmp_path: Path,
    *,
    actor_valid: bool = True,
    camera_valid: bool = True,
) -> ScenePackageSources:
    root = tmp_path / "sources"
    scene = root / "scene.blend"
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b"scene")
    return ScenePackageSources(
        pipeline="indoor",
        request_digest="b" * 64,
        seeds={"scene": 1, "actor": 2, "camera": 3},
        identity={"runtime": "test"},
        timeline=Timeline(1, 2, 2, 30.0),
        scene=scene,
        environment={
            "corridor": _json(root / "corridor.json", {"schema_version": 1}),
            "semantics": _json(root / "semantics.json", {"schema_version": 1}),
        },
        actor_recipe=_json(
            root / "actor_recipe.json",
            {"schema_version": 3, "output": {"scene": "old.blend"}},
        ),
        actor_validation=_json(
            root / "actor_validation.json",
            {"schema_version": 3, "valid": actor_valid},
        ),
        camera_recipe=_json(
            root / "camera_recipe.json",
            {"schema_version": 5, "output": {"scene": "old.blend"}},
        ),
        camera_validation=_json(
            root / "camera_validation.json",
            {"schema_version": 5, "valid": camera_valid},
        ),
        camera_names=("Camera_View0",),
    )


def test_publish_scene_package_builds_only_canonical_layout(tmp_path: Path) -> None:
    root = publish_scene_package(tmp_path / "published", _sources(tmp_path))
    package = load_scene_package(root)
    assert package.scene.path.samefile(tmp_path / "sources" / "scene.blend")
    assert package.actor_recipe.path.relative_to(package.root).as_posix() == (
        "actor/actor_recipe.json"
    )
    assert package.camera_validation.path.relative_to(package.root).as_posix() == (
        "camera/camera_validation.json"
    )
    assert {path.name for path in package.root.iterdir()} == {
        "actor",
        "camera",
        "environment",
        "scene.blend",
        "scene_package.json",
    }
    actor = json.loads(package.actor_recipe.path.read_text())
    camera = json.loads(package.camera_recipe.path.read_text())
    assert actor["output"]["scene"] == "../scene.blend"
    assert camera["output"]["scene"] == "../scene.blend"


@pytest.mark.parametrize("invalid_stage", ("actor", "camera"))
def test_publish_scene_package_preserves_informational_stage_validation(
    tmp_path: Path, invalid_stage: str
) -> None:
    output = tmp_path / "published"
    sources = _sources(
        tmp_path,
        actor_valid=invalid_stage != "actor",
        camera_valid=invalid_stage != "camera",
    )

    root = publish_scene_package(output, sources)
    package = load_scene_package(root)
    reference = (
        package.actor_validation
        if invalid_stage == "actor"
        else package.camera_validation
    )
    assert json.loads(reference.path.read_text())["valid"] is False


def test_publish_scene_package_refuses_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "published"
    output.mkdir()
    with pytest.raises(FileExistsError):
        publish_scene_package(output, _sources(tmp_path))


def test_hardlink_scene_lets_the_filesystem_decide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.blend"
    destination = tmp_path / "package" / "scene.blend"
    calls: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        "perpetua.pipelines.shared.scene.package.os.link",
        lambda left, right: calls.append((left, right)),
    )
    monkeypatch.setattr(
        Path,
        "stat",
        lambda _path: pytest.fail("hard-link publication must not guess from st_dev"),
    )

    _hardlink_scene(source, destination)

    assert calls == [(source, destination)]
