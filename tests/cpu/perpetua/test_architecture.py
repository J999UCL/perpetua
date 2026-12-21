"""Ownership checks for domain-neutral contracts."""

from importlib.util import find_spec

from perpetua.pipelines.indoor.layout_contract import SceneLayout
from perpetua.pipelines.shared.contracts.actor_scene import ActorSceneMetadata


def test_contract_types_are_owned_by_the_neutral_package() -> None:
    assert ActorSceneMetadata.__module__ == (
        "perpetua.pipelines.shared.contracts.actor_scene"
    )
    assert SceneLayout.__module__ == "perpetua.pipelines.indoor.layout_contract"


def test_legacy_top_level_pipeline_packages_are_absent() -> None:
    for package in ("actor", "camera", "contracts", "render", "scene", "tracking"):
        assert find_spec(f"perpetua.{package}") is None
