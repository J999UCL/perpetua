import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from perpetua.pipelines.indoor.actor.config import (
    ActorPipelineConfig,
)
from perpetua.pipelines.shared.appearance import (
    BEDLAM_BODY_DIRECTORY,
    BEDLAM_CLOTHING_DIRECTORY,
)


class _Sockets(dict):
    def __missing__(self, key):
        value = SimpleNamespace(default_value=None)
        self[key] = value
        return value


class _Node:
    def __init__(self, node_type: str):
        self.type = node_type
        self.name = ""
        self.label = ""
        self.inputs = _Sockets()
        self.outputs = _Sockets()


class _Nodes(list):
    def new(self, node_type: str):
        node = _Node(node_type)
        self.append(node)
        return node

    def clear(self):
        del self[:]


class _Links:
    def __init__(self):
        self.links = []

    def new(self, output, input_socket):
        self.links.append((output, input_socket))


class _Material:
    def __init__(self, name: str):
        self.name = name
        self.use_nodes = False
        self.node_tree = SimpleNamespace(nodes=_Nodes(), links=_Links())


class _Materials(dict):
    def new(self, name: str):
        material = _Material(name)
        self[name] = material
        return material


class _Images:
    def load(self, path: str, *, check_existing: bool):
        return SimpleNamespace(
            path=path,
            check_existing=check_existing,
            colorspace_settings=SimpleNamespace(name=None),
        )


class _MaterialSlots(list):
    def clear(self):
        del self[:]


def test_apply_bedlam_appearance_builds_uv_driven_material(tmp_path: Path) -> None:
    body, eye, clothing = _bedlam_tree(tmp_path)
    mesh = SimpleNamespace(
        type="MESH",
        data=SimpleNamespace(
            uv_layers=SimpleNamespace(active=SimpleNamespace(name="UVMap")),
            materials=_MaterialSlots(),
        ),
    )
    bpy_module = SimpleNamespace(
        data=SimpleNamespace(materials=_Materials(), images=_Images())
    )

    from perpetua.pipelines.shared.appearance import (
        apply_bedlam_appearance,
    )

    record = apply_bedlam_appearance(
        mesh,
        body,
        clothing,
        bpy_module=bpy_module,
    )

    assert record["type"] == "bedlam_texture_overlay"
    assert record["uv_map"] == "UVMap"
    assert record["eye_texture"]["path"] == str(eye)
    assert mesh.data.materials[0].name == "PPT_BEDLAM_SMPLX"
    assert {
        node.name for node in mesh.data.materials[0].node_tree.nodes
    } >= {
        "BEDLAM Body",
        "BEDLAM Eyes",
        "BEDLAM Clothing Overlay",
    }


def test_apply_bedlam_appearance_keeps_actor_materials_independent(
    tmp_path: Path,
) -> None:
    body, _eye, clothing = _bedlam_tree(tmp_path)
    second_clothing = clothing.with_name("second.png")
    second_clothing.write_bytes(b"second clothing")
    bpy_module = SimpleNamespace(
        data=SimpleNamespace(materials=_Materials(), images=_Images())
    )

    from perpetua.pipelines.shared.appearance import (
        apply_bedlam_appearance,
    )

    meshes = [
        SimpleNamespace(
            type="MESH",
            data=SimpleNamespace(
                uv_layers=SimpleNamespace(active=SimpleNamespace(name="UVMap")),
                materials=_MaterialSlots(),
            ),
        )
        for _ in range(2)
    ]
    apply_bedlam_appearance(
        meshes[0],
        body,
        clothing,
        material_name="PPT_BEDLAM_SMPLX_actor_00",
        bpy_module=bpy_module,
    )
    apply_bedlam_appearance(
        meshes[1],
        body,
        second_clothing,
        material_name="PPT_BEDLAM_SMPLX_actor_01",
        bpy_module=bpy_module,
    )

    assert meshes[0].data.materials[0] is not meshes[1].data.materials[0]
    first_overlay = next(
        node
        for node in meshes[0].data.materials[0].node_tree.nodes
        if node.name == "BEDLAM Clothing Overlay"
    )
    assert first_overlay.image.path == str(clothing)


def _bedlam_tree(root: Path) -> tuple[Path, Path, Path]:
    body = (
        root
        / BEDLAM_BODY_DIRECTORY
        / "smpl"
        / "MC_texture_skintones"
        / "female"
        / "skin"
        / "body.png"
    )
    eye = root / BEDLAM_BODY_DIRECTORY / "eye" / "SMPLX_eye.png"
    clothing = (
        root
        / BEDLAM_CLOTHING_DIRECTORY
        / "smplx_textures_clothing_2048_20220905a"
        / "clothing.png"
    )
    body.parent.mkdir(parents=True)
    eye.parent.mkdir(parents=True)
    clothing.parent.mkdir(parents=True)
    body.write_bytes(b"body")
    eye.write_bytes(b"eye")
    clothing.write_bytes(b"clothing")
    return body, eye, clothing


def test_actor_config_leaves_bedlam_assets_to_appearance_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bedlam_tree(tmp_path)
    monkeypatch.setenv("PERPETUA_BEDLAM_TEXTURE_ROOT", str(tmp_path))

    config = ActorPipelineConfig()

    assert config.bedlam_body_texture is None
    assert config.bedlam_clothing_overlay is None


def _wardrobe_tree(root: Path) -> tuple[Path, Path, dict[str, Path]]:
    body, _eye, _clothing = _bedlam_tree(root)
    clothing_root = (
        root
        / BEDLAM_CLOTHING_DIRECTORY
        / "smplx_textures_clothing_2048_20220905a"
    )
    overlays = {
        category: clothing_root / f"{category}.png"
        for category in ("underwear", "bottom", "top", "footwear", "outerwear")
    }
    for category, path in overlays.items():
        path.write_bytes(category.encode("utf-8"))
    return body, clothing_root, overlays


def _bedlam_manifest_digest(root: Path) -> str:
    """Mirror the catalog contract: sorted relative path and file hashes."""

    entries = []
    for path in sorted(root.rglob("*.png")):
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _wardrobe_catalog(
    root: Path,
    overlays: dict[str, Path],
    *,
    manifest_digest: str | None = None,
    excluded: set[str] | None = None,
) -> Path:
    """Write the smallest canonical catalog accepted by the shared wardrobe API."""

    catalog = root / "wardrobe-catalog.json"
    excluded = excluded or set()
    document = {
        "schema_version": 1,
        "catalog_version": "bedlam-test-v1",
        "bedlam_manifest_sha256": manifest_digest or _bedlam_manifest_digest(root),
        "classifier": {
            "model_id": "openai/clip-vit-base-patch32",
            "revision": "locked-test-revision",
        },
        "entries": [
            {
                "path": path.relative_to(root).as_posix(),
                "category": category,
                "confidence": 0.99,
                "excluded": category in excluded,
            }
            for category, path in sorted(overlays.items())
        ],
    }
    catalog.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    return catalog


def test_catalog_selects_a_seeded_plausible_layered_outfit(tmp_path: Path) -> None:
    """The default chooser must never recreate the old naked/top-only outcome."""

    from perpetua.pipelines.shared.appearance import (
        load_bedlam_wardrobe_catalog,
        select_bedlam_appearance,
    )

    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog = load_bedlam_wardrobe_catalog(
        _wardrobe_catalog(tmp_path, overlays), texture_root=tmp_path
    )

    first = select_bedlam_appearance(
        body_texture=body, seed=19, wardrobe_catalog=catalog
    )
    again = select_bedlam_appearance(
        body_texture=body, seed=19, wardrobe_catalog=catalog
    )

    assert first == again
    assert first.body_texture == body
    assert first.layers[0].category == "underwear"
    assert tuple(layer.category for layer in first.layers) == tuple(
        sorted(
            (layer.category for layer in first.layers),
            key=("underwear", "bottom", "top", "footwear", "outerwear").index,
        )
    )
    categories = {layer.category for layer in first.layers}
    assert not ({"top"} <= categories and "underwear" not in categories)
    if "outerwear" in categories:
        assert {"bottom", "top"} <= categories


def test_seeded_selector_covers_only_the_allowed_outfit_templates(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.shared.appearance import (
        load_bedlam_wardrobe_catalog,
        select_bedlam_appearance,
    )

    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog = load_bedlam_wardrobe_catalog(
        _wardrobe_catalog(tmp_path, overlays), texture_root=tmp_path
    )

    templates = {
        tuple(layer.category for layer in selection.layers if layer.category != "footwear")
        for seed in range(256)
        for selection in [
            select_bedlam_appearance(
                body_texture=body, seed=seed, wardrobe_catalog=catalog
            )
        ]
    }

    assert templates == {
        ("underwear",),
        ("underwear", "top"),
        ("underwear", "bottom"),
        ("underwear", "bottom", "top"),
        ("underwear", "bottom", "top", "outerwear"),
    }


@pytest.mark.parametrize(
    ("overlays", "excluded", "message"),
    [
        (("top", "top"), set(), "duplicate"),
        (("top",), {"top"}, "excluded"),
        (("top",), set(), "plausible"),
    ],
)
def test_explicit_layers_reject_duplicate_and_excluded_catalog_entries(
    tmp_path: Path, overlays: tuple[str, ...], excluded: set[str], message: str
) -> None:
    from perpetua.pipelines.shared.appearance import (
        load_bedlam_wardrobe_catalog,
        select_bedlam_appearance,
    )

    body, _clothing_root, paths = _wardrobe_tree(tmp_path)
    catalog = load_bedlam_wardrobe_catalog(
        _wardrobe_catalog(tmp_path, paths, excluded=excluded), texture_root=tmp_path
    )

    with pytest.raises(ValueError, match=message):
        select_bedlam_appearance(
            body_texture=body,
            seed=1,
            wardrobe_catalog=catalog,
            clothing_overlays=tuple(paths[category] for category in overlays),
        )


def test_catalog_rejects_a_stale_bedlam_manifest(tmp_path: Path) -> None:
    from perpetua.pipelines.shared.appearance import (
        load_bedlam_wardrobe_catalog,
    )

    _body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog = _wardrobe_catalog(
        tmp_path,
        overlays,
        manifest_digest="0" * 64,
    )

    with pytest.raises(ValueError, match="stale"):
        load_bedlam_wardrobe_catalog(catalog, texture_root=tmp_path)


def test_explicit_layers_reject_an_overlay_absent_from_the_catalog(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.shared.appearance import (
        load_bedlam_wardrobe_catalog,
        select_bedlam_appearance,
    )

    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    unclassified = tmp_path / "other-library" / "unclassified.png"
    unclassified.parent.mkdir()
    unclassified.write_bytes(b"unclassified")
    catalog = load_bedlam_wardrobe_catalog(
        _wardrobe_catalog(tmp_path, overlays), texture_root=tmp_path
    )

    with pytest.raises(ValueError, match="catalog"):
        select_bedlam_appearance(
            body_texture=body,
            seed=1,
            wardrobe_catalog=catalog,
            clothing_overlays=(unclassified,),
        )


def test_layered_material_records_catalog_provenance_and_order(
    tmp_path: Path,
) -> None:
    from perpetua.pipelines.shared.appearance import (
        apply_bedlam_appearance,
        load_bedlam_wardrobe_catalog,
        select_bedlam_appearance,
    )

    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog = load_bedlam_wardrobe_catalog(
        _wardrobe_catalog(tmp_path, overlays), texture_root=tmp_path
    )
    selection = select_bedlam_appearance(
        body_texture=body,
        seed=2,
        wardrobe_catalog=catalog,
        clothing_overlays=(
            overlays["underwear"],
            overlays["bottom"],
            overlays["top"],
            overlays["outerwear"],
        ),
    )
    mesh = SimpleNamespace(
        type="MESH",
        data=SimpleNamespace(
            uv_layers=SimpleNamespace(active=SimpleNamespace(name="UVMap")),
            materials=_MaterialSlots(),
        ),
    )
    bpy_module = SimpleNamespace(
        data=SimpleNamespace(materials=_Materials(), images=_Images())
    )

    record = apply_bedlam_appearance(
        mesh,
        selection.body_texture,
        clothing_overlays=selection.layers,
        wardrobe_catalog=catalog,
        bpy_module=bpy_module,
    )

    assert [layer["category"] for layer in record["clothing_overlays"]] == [
        "underwear",
        "bottom",
        "top",
        "outerwear",
    ]
    assert [layer["order"] for layer in record["clothing_overlays"]] == [0, 1, 2, 3]
    assert record["wardrobe_catalog"] == {
        "version": "bedlam-test-v1",
        "classifier": {
            "model_id": "openai/clip-vit-base-patch32",
            "revision": "locked-test-revision",
        },
    }
    assert {
        node.name for node in mesh.data.materials[0].node_tree.nodes
    } >= {
        "BEDLAM Clothing Overlay: underwear",
        "BEDLAM Clothing Overlay: bottom",
        "BEDLAM Clothing Overlay: top",
        "BEDLAM Clothing Overlay: outerwear",
    }


def test_actor_configs_preserve_explicit_layered_outfit(
    tmp_path: Path,
) -> None:
    """The actor config must carry the exact outfit into assembly."""

    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog_path = _wardrobe_catalog(tmp_path, overlays)

    config = ActorPipelineConfig(
        bedlam_body_texture=body,
        bedlam_wardrobe_catalog=catalog_path,
        bedlam_clothing_overlays=(
            overlays["underwear"],
            overlays["bottom"],
            overlays["top"],
        ),
    )

    assert tuple(Path(path) for path in config.bedlam_clothing_overlays) == (
        overlays["underwear"],
        overlays["bottom"],
        overlays["top"],
    )
    assert Path(config.bedlam_wardrobe_catalog) == catalog_path


def test_actor_configs_use_catalog_selection_without_a_legacy_overlay(
    tmp_path: Path,
) -> None:
    body, _clothing_root, overlays = _wardrobe_tree(tmp_path)
    catalog_path = _wardrobe_catalog(tmp_path, overlays)

    config = ActorPipelineConfig(
        seed=31,
        bedlam_body_texture=body,
        bedlam_wardrobe_catalog=catalog_path,
    )

    assert config.bedlam_clothing_overlay is None
    assert config.bedlam_clothing_overlays is None
