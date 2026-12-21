"""BEDLAM texture selection and material composition for SMPL-X actors."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

BEDLAM_BODY_DIRECTORY = "bedlam_body_textures_meshcapade"
BEDLAM_CLOTHING_DIRECTORY = "bedlam_smplx_textures_clothing"
BEDLAM_MATERIAL_NAME = "PPT_BEDLAM_SMPLX"
BEDLAM_UV_MAP_NAME = "UVMap"
_LOCAL_TEXTURE_ROOT = Path(__file__).resolve().parents[4] / "data" / "bedlam_textures"
_LAYER_ORDER = ("underwear", "bottom", "top", "footwear", "outerwear")
_ATOMIC_CATEGORIES = frozenset(_LAYER_ORDER)


@dataclass(frozen=True)
class OutfitLayer:
    path: Path
    category: str
    confidence: float


@dataclass(frozen=True)
class BedlamWardrobeCatalog:
    version: str
    classifier: Mapping[str, Any]
    manifest_sha256: str
    texture_root: Path
    entries: Mapping[Path, OutfitLayer | None]


@dataclass(frozen=True)
class BedlamAppearance:
    body_texture: Path
    layers: tuple[OutfitLayer, ...]
    template: str
    wardrobe_catalog: BedlamWardrobeCatalog


def bedlam_texture_root() -> Path:
    """Resolve the local or deployed BEDLAM texture root."""

    override = os.environ.get("PERPETUA_BEDLAM_TEXTURE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    data_root = os.environ.get("PERPETUA_DATA_ROOT")
    if data_root:
        return (Path(data_root).expanduser() / "assets" / "bedlam" / "active").resolve()
    return _LOCAL_TEXTURE_ROOT


def _texture_path(value: str | Path, name: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != ".png":
        raise ValueError(f"{name} must be a PNG file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


def _png_manifest_sha256(root: Path) -> str:
    records = []
    for path in sorted(root.rglob("*.png")):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256(path),
            }
        )
    return hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_bedlam_wardrobe_catalog(
    path: str | Path, *, texture_root: str | Path | None = None
) -> BedlamWardrobeCatalog:
    """Load a catalog tied to the exact BEDLAM image tree."""

    catalog_path = Path(path).expanduser().resolve()
    try:
        document = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read BEDLAM wardrobe catalog: {catalog_path}") from error
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("BEDLAM wardrobe catalog has an unsupported schema")
    root = Path(texture_root or bedlam_texture_root()).expanduser().resolve()
    manifest = _png_manifest_sha256(root)
    if document.get("bedlam_manifest_sha256") != manifest:
        raise ValueError("BEDLAM wardrobe catalog is stale for this texture manifest")
    classifier = document.get("classifier")
    entries_document = document.get("entries")
    version = document.get("catalog_version")
    if not isinstance(classifier, dict) or not isinstance(entries_document, list) or not isinstance(version, str):
        raise ValueError("BEDLAM wardrobe catalog is malformed")
    entries: dict[Path, OutfitLayer | None] = {}
    for entry in entries_document:
        if not isinstance(entry, dict):
            raise ValueError("BEDLAM wardrobe catalog entry is malformed")
        relative = entry.get("path")
        excluded = entry.get("excluded", False)
        category = entry.get("category")
        confidence = entry.get("confidence")
        if not isinstance(relative, str) or not isinstance(excluded, bool):
            raise ValueError("BEDLAM wardrobe catalog entry is malformed")
        resolved = (root / relative).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("BEDLAM wardrobe catalog path escapes texture root") from error
        if not resolved.is_file():
            raise ValueError(f"BEDLAM wardrobe catalog asset is missing: {relative}")
        if resolved in entries:
            raise ValueError(f"BEDLAM wardrobe catalog contains duplicate asset: {relative}")
        if excluded:
            entries[resolved] = None
            continue
        if category not in _ATOMIC_CATEGORIES or not isinstance(confidence, (int, float)):
            raise ValueError(f"BEDLAM wardrobe catalog has invalid category: {relative}")
        entries[resolved] = OutfitLayer(resolved, category, float(confidence))
    return BedlamWardrobeCatalog(version, dict(classifier), manifest, root, entries)


def bedlam_eye_texture_path(body_texture: str | Path) -> Path:
    """Find the eye texture shipped beside the BEDLAM body package."""

    body_path = Path(body_texture).expanduser().resolve()
    for parent in (body_path.parent, *body_path.parents):
        candidate = parent / "eye" / "SMPLX_eye.png"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "BEDLAM body texture package does not contain eye/SMPLX_eye.png: "
        f"{body_path}"
    )


def _ordered_layers(layers: Sequence[OutfitLayer]) -> tuple[OutfitLayer, ...]:
    return tuple(sorted(layers, key=lambda layer: _LAYER_ORDER.index(layer.category)))


def select_bedlam_appearance(
    *,
    body_texture: str | Path,
    seed: int,
    wardrobe_catalog: BedlamWardrobeCatalog,
    clothing_overlays: Sequence[str | Path] | None = None,
) -> BedlamAppearance:
    """Choose one deterministic, plausible layered outfit from an approved catalog."""

    body = _texture_path(body_texture, "bedlam_body_texture")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("appearance seed must be an integer")
    if clothing_overlays is not None:
        seen: set[Path] = set()
        selected: list[OutfitLayer] = []
        for overlay in clothing_overlays:
            resolved = _texture_path(overlay, "bedlam_clothing_overlays")
            if resolved in seen:
                raise ValueError("duplicate BEDLAM wardrobe overlay")
            seen.add(resolved)
            layer = wardrobe_catalog.entries.get(resolved)
            if layer is None:
                if resolved in wardrobe_catalog.entries:
                    raise ValueError("BEDLAM wardrobe overlay is excluded")
                raise ValueError("BEDLAM wardrobe overlay is absent from catalog")
            selected.append(layer)
        if not selected:
            raise ValueError("BEDLAM wardrobe overlays must not be empty")
        ordered = _ordered_layers(selected)
        categories = tuple(layer.category for layer in ordered)
        if len(set(categories)) != len(categories):
            raise ValueError("BEDLAM wardrobe overlays must not repeat a category")
        base = tuple(category for category in categories if category != "footwear")
        allowed = {
            ("underwear",),
            ("underwear", "top"),
            ("underwear", "bottom"),
            ("underwear", "bottom", "top"),
            ("underwear", "bottom", "top", "outerwear"),
        }
        if base not in allowed:
            raise ValueError("BEDLAM wardrobe overlays do not form a plausible outfit")
        return BedlamAppearance(body, ordered, "explicit", wardrobe_catalog)

    pools: dict[str, list[OutfitLayer]] = {category: [] for category in _LAYER_ORDER}
    for layer in wardrobe_catalog.entries.values():
        if layer is not None:
            pools[layer.category].append(layer)
    for category in ("underwear", "top", "bottom"):
        if not pools[category]:
            raise ValueError(f"BEDLAM wardrobe catalog has no eligible {category} layer")
    chooser = random.Random(seed)
    templates = (
        ("underwear",),
        ("underwear", "top"),
        ("underwear", "bottom"),
        ("underwear", "bottom", "top"),
        ("underwear", "bottom", "top", "outerwear"),
    )
    available = [template for template in templates if all(pools[category] for category in template)]
    template = chooser.choice(available)
    categories = list(template)
    if pools["footwear"] and chooser.randrange(2):
        categories.append("footwear")
    layers = [chooser.choice(pools[category]) for category in categories]
    return BedlamAppearance(body, _ordered_layers(layers), "+".join(template), wardrobe_catalog)


def validate_bedlam_texture_paths(
    body_texture: str | Path,
    clothing_overlay: str | Path,
) -> tuple[Path, Path, Path]:
    """Validate the selected body, clothing, and matching eye textures."""

    body_path = _texture_path(body_texture, "bedlam_body_texture")
    clothing_path = _texture_path(clothing_overlay, "bedlam_clothing_overlay")
    eye_path = bedlam_eye_texture_path(body_path)
    return body_path, clothing_path, _texture_path(eye_path, "BEDLAM eye texture")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_node(nodes: Any, bpy_module: Any, path: Path, name: str) -> Any:
    image = bpy_module.data.images.load(str(path), check_existing=True)
    image.colorspace_settings.name = "sRGB"
    node = nodes.new("ShaderNodeTexImage")
    node.name = name
    node.label = name
    node.image = image
    return node


def _mix_node(nodes: Any, name: str) -> Any:
    node = nodes.new("ShaderNodeMixRGB")
    node.name = name
    node.label = name
    node.blend_type = "MIX"
    node.use_clamp = True
    return node


def apply_bedlam_appearance(
    mesh_object: Any,
    body_texture: str | Path,
    clothing_overlay: str | Path | None = None,
    *,
    clothing_overlays: Sequence[OutfitLayer | str | Path] | None = None,
    wardrobe_catalog: BedlamWardrobeCatalog | None = None,
    material_name: str = BEDLAM_MATERIAL_NAME,
    bpy_module: Any,
) -> dict[str, Any]:
    """Apply BEDLAM body, eye, and clothing images to one SMPL-X mesh."""

    if getattr(mesh_object, "type", None) != "MESH":
        raise ValueError("BEDLAM appearance requires a mesh object")
    active_uv = mesh_object.data.uv_layers.active
    if active_uv is None or active_uv.name != BEDLAM_UV_MAP_NAME:
        raise ValueError(
            f"SMPL-X mesh must use the {BEDLAM_UV_MAP_NAME!r} UV map for BEDLAM textures"
        )

    body_path = _texture_path(body_texture, "bedlam_body_texture")
    eye_path = bedlam_eye_texture_path(body_path)
    if clothing_overlays is None:
        if clothing_overlay is None:
            raise ValueError("BEDLAM appearance requires a clothing overlay")
        clothing_path = _texture_path(clothing_overlay, "bedlam_clothing_overlay")
        layers = (OutfitLayer(clothing_path, "legacy", 1.0),)
    else:
        if clothing_overlay is not None:
            raise ValueError("specify either clothing_overlay or clothing_overlays")
        layers = tuple(
            layer if isinstance(layer, OutfitLayer) else OutfitLayer(_texture_path(layer, "bedlam_clothing_overlays"), "legacy", 1.0)
            for layer in clothing_overlays
        )
        if not layers:
            raise ValueError("BEDLAM appearance requires clothing overlays")
    if not isinstance(material_name, str) or not material_name.strip():
        raise ValueError("BEDLAM material name must be a nonempty string")
    material = bpy_module.data.materials.get(material_name)
    if material is None:
        material = bpy_module.data.materials.new(material_name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = BEDLAM_UV_MAP_NAME
    body = _image_node(nodes, bpy_module, body_path, "BEDLAM Body")
    eyes = _image_node(nodes, bpy_module, eye_path, "BEDLAM Eyes")
    body_with_eyes = _mix_node(nodes, "BEDLAM Body + Eyes")

    links.new(uv.outputs["UV"], body.inputs["Vector"])
    links.new(uv.outputs["UV"], eyes.inputs["Vector"])
    links.new(body.outputs["Color"], body_with_eyes.inputs[1])
    links.new(eyes.outputs["Color"], body_with_eyes.inputs[2])
    links.new(eyes.outputs["Alpha"], body_with_eyes.inputs[0])
    previous = body_with_eyes
    for index, layer in enumerate(layers):
        name = "BEDLAM Clothing Overlay" if layer.category == "legacy" else f"BEDLAM Clothing Overlay: {layer.category}"
        overlay = _image_node(nodes, bpy_module, layer.path, name)
        mixed = _mix_node(nodes, f"BEDLAM Body + Clothing {index + 1}")
        links.new(uv.outputs["UV"], overlay.inputs["Vector"])
        links.new(previous.outputs["Color"], mixed.inputs[1])
        links.new(overlay.outputs["Color"], mixed.inputs[2])
        links.new(overlay.outputs["Alpha"], mixed.inputs[0])
        previous = mixed
    links.new(previous.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.inputs["Roughness"].default_value = 0.75

    mesh_object.data.materials.clear()
    mesh_object.data.materials.append(material)
    record = {
        "type": "bedlam_texture_overlay",
        "material": material.name,
        "uv_map": BEDLAM_UV_MAP_NAME,
        "body_texture": {"path": str(body_path), "sha256": _sha256(body_path)},
        "eye_texture": {"path": str(eye_path), "sha256": _sha256(eye_path)},
        "clothing_overlays": [
            {
                "path": str(layer.path),
                "sha256": _sha256(layer.path),
                "category": layer.category,
                "order": index,
                "confidence": layer.confidence,
            }
            for index, layer in enumerate(layers)
        ],
    }
    if wardrobe_catalog is not None:
        record["wardrobe_catalog"] = {"version": wardrobe_catalog.version, "classifier": dict(wardrobe_catalog.classifier)}
    if len(layers) == 1:
        record["clothing_overlay"] = dict(record["clothing_overlays"][0])
    return record


__all__ = [
    "BEDLAM_BODY_DIRECTORY",
    "BEDLAM_CLOTHING_DIRECTORY",
    "BEDLAM_MATERIAL_NAME",
    "BEDLAM_UV_MAP_NAME",
    "BedlamAppearance",
    "BedlamWardrobeCatalog",
    "OutfitLayer",
    "apply_bedlam_appearance",
    "bedlam_eye_texture_path",
    "bedlam_texture_root",
    "load_bedlam_wardrobe_catalog",
    "select_bedlam_appearance",
    "validate_bedlam_texture_paths",
]
