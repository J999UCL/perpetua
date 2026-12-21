"""CPU-only contracts for the one-time BEDLAM wardrobe catalog builder."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ASSET_MANIFEST = "a" * 64
CLASSIFIER = {
    "model": "openai/clip-vit-base-patch32",
    "revision": "4f8f3d9d1e9c2b7a",
    "files": ["config.json", "pytorch_model.bin", "tokenizer_config.json"],
}


def test_blender_wardrobe_view_tool_imports_outside_the_package() -> None:
    """Blender invokes tools by file path, without the source tree on sys.path."""

    tool = (
        Path(__file__).resolve().parents[5]
        / "tools"
        / "render_bedlam_wardrobe_views.py"
    )
    spec = importlib.util.spec_from_file_location("wardrobe_views_tool", tool)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    arguments = module._arguments(
        [
            "--mesh-name",
            "SMPLX-mesh-neutral",
            "--body-texture",
            "/tmp/body.png",
            "--texture-root",
            "/tmp/bedlam",
            "--output-dir",
            "/tmp/views",
        ]
    )

    assert arguments.resolution == 384


def test_blender_wardrobe_view_tool_uses_only_arguments_after_separator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = (
        Path(__file__).resolve().parents[5]
        / "tools"
        / "render_bedlam_wardrobe_views.py"
    )
    spec = importlib.util.spec_from_file_location("wardrobe_views_tool_argv", tool)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    observed: dict[str, object] = {}
    def render(args):
        observed["args"] = args
        return 12

    monkeypatch.setattr(module, "render_views", render)
    monkeypatch.setattr(
        sys,
        "argv",
        ["blender", "--background", "scene.blend", "--python", str(tool), "--", "--mesh-name", "mesh", "--body-texture", "/tmp/body.png", "--texture-root", "/tmp/root", "--output-dir", "/tmp/output"],
    )

    assert module.main() == 0

    assert observed["args"].mesh_name == "mesh"


def test_wardrobe_classifier_module_exposes_its_command_line_interface() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "perpetua.pipelines.shared.wardrobe_classifier_cli",
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "--contact-sheet-dir" in result.stdout


def test_native_batched_classifier_accepts_a_bounded_smoke_limit() -> None:
    tool = (
        Path(__file__).resolve().parents[5]
        / "tools"
        / "classify_bedlam_wardrobe_native.py"
    )
    spec = importlib.util.spec_from_file_location("native_wardrobe_classifier", tool)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    arguments = module._arguments(
        [
            "--texture-root",
            "/tmp/textures",
            "--lookup",
            "/tmp/lookup.npz",
            "--model-path",
            "/tmp/model",
            "--output-dir",
            "/tmp/output",
            "--model-id",
            "patrickjohncyh/fashion-clip",
            "--limit",
            "256",
        ]
    )

    assert arguments.limit == 256
    assert arguments.model_id == "patrickjohncyh/fashion-clip"
    assert arguments.decode_workers == 16
    assert arguments.render_batch_size == 64


def _views(root: Path, asset_name: str) -> dict[str, Path]:
    """Create supplied front/side/back thumbnails without invoking Blender."""

    directory = root / asset_name.removesuffix(".png")
    directory.mkdir(parents=True)
    return {
        view: (directory / f"{view}.png")
        for view in ("front", "side", "back")
    }


def _write_views(views: dict[str, Path]) -> None:
    for view, path in views.items():
        path.write_bytes(view.encode("ascii"))


def _scorer(predictions: dict[str, dict[str, tuple[str, float]]]):
    def score(path: Path, *, candidate_labels: tuple[str, ...]) -> tuple[str, float]:
        label, confidence = predictions[path.parent.name][path.stem]
        assert label in candidate_labels
        return label, confidence

    return score


def test_classify_wardrobe_accepts_unanimous_confident_atomic_label(
    tmp_path: Path,
) -> None:
    """Three supplied views must agree before an overlay is eligible."""

    views = _views(tmp_path, "textures/briefs.png")
    _write_views(views)
    predictions = {
        "briefs": {
            "front": ("underwear", 0.98),
            "side": ("underwear", 0.96),
            "back": ("underwear", 0.94),
        }
    }

    from perpetua.pipelines.shared.wardrobe_classifier import (
        classify_wardrobe,
    )

    catalog, report = classify_wardrobe(
        {"textures/briefs.png": views},
        scorer=_scorer(predictions),
        asset_manifest_sha256=ASSET_MANIFEST,
        classifier=CLASSIFIER,
        min_confidence=0.90,
    )

    entry = catalog["assets"]["textures/briefs.png"]
    assert entry["label"] == "underwear"
    assert entry["eligible"] is True
    assert entry["confidence"] == pytest.approx(0.96)
    assert entry["views"] == {
        "back": {"label": "underwear", "confidence": 0.94},
        "front": {"label": "underwear", "confidence": 0.98},
        "side": {"label": "underwear", "confidence": 0.96},
    }
    assert catalog["asset_manifest_sha256"] == ASSET_MANIFEST
    assert catalog["bedlam_manifest_sha256"] == ASSET_MANIFEST
    assert catalog["catalog_version"] == "bedlam-clip-v1"
    assert catalog["classifier"] == CLASSIFIER
    assert catalog["entries"] == [
        {
            "path": "textures/briefs.png",
            "category": "underwear",
            "confidence": pytest.approx(0.96),
            "excluded": False,
            "views": entry["views"],
        }
    ]
    assert report["label_counts"] == {"underwear": 1}
    assert report["excluded_count"] == 0
    assert report["classifier"] == CLASSIFIER


@pytest.mark.parametrize(
    ("predictions", "reason"),
    [
        (
            {
                "shirt": {
                    "front": ("top", 0.99),
                    "side": ("bottom", 0.99),
                    "back": ("top", 0.99),
                }
            },
            "disagreeing_views",
        ),
        (
            {
                "shirt": {
                    "front": ("full_outfit", 0.99),
                    "side": ("full_outfit", 0.99),
                    "back": ("full_outfit", 0.99),
                }
            },
            "non_atomic_label",
        ),
        (
            {
                "shirt": {
                    "front": ("top", 0.89),
                    "side": ("top", 0.87),
                    "back": ("top", 0.88),
                }
            },
            "low_confidence",
        ),
    ],
)
def test_classify_wardrobe_excludes_ambiguous_or_unsuitable_assets(
    tmp_path: Path,
    predictions: dict[str, dict[str, tuple[str, float]]],
    reason: str,
) -> None:
    views = _views(tmp_path, "textures/shirt.png")
    _write_views(views)

    from perpetua.pipelines.shared.wardrobe_classifier import (
        classify_wardrobe,
    )

    catalog, report = classify_wardrobe(
        {"textures/shirt.png": views},
        scorer=_scorer(predictions),
        asset_manifest_sha256=ASSET_MANIFEST,
        classifier=CLASSIFIER,
        min_confidence=0.90,
    )

    entry = catalog["assets"]["textures/shirt.png"]
    assert entry["eligible"] is False
    assert entry["exclusion_reason"] == reason
    assert entry["label"] is None
    assert report["excluded_count"] == 1
    assert report["exclusion_counts"] == {reason: 1}


def test_classifier_catalog_carries_excluded_entries_into_the_runtime_schema(
    tmp_path: Path,
) -> None:
    views = _views(tmp_path, "textures/outfit.png")
    _write_views(views)

    from perpetua.pipelines.shared.wardrobe_classifier import (
        classify_wardrobe,
    )

    catalog, _report = classify_wardrobe(
        {"textures/outfit.png": views},
        scorer=_scorer(
            {
                "outfit": {
                    view: ("full_outfit", 0.99)
                    for view in ("front", "side", "back")
                }
            }
        ),
        asset_manifest_sha256=ASSET_MANIFEST,
        classifier=CLASSIFIER,
        min_confidence=0.90,
    )

    assert catalog["entries"] == [
        {
            "path": "textures/outfit.png",
            "category": None,
            "confidence": pytest.approx(0.99),
            "excluded": True,
            "views": catalog["assets"]["textures/outfit.png"]["views"],
            "exclusion_reason": "non_atomic_label",
        }
    ]


def test_classify_wardrobe_rejects_missing_or_incomplete_supplied_views(
    tmp_path: Path,
) -> None:
    views = _views(tmp_path, "textures/missing.png")
    _write_views({"front": views["front"], "back": views["back"]})

    from perpetua.pipelines.shared.wardrobe_classifier import (
        classify_wardrobe,
    )

    with pytest.raises((FileNotFoundError, ValueError), match="side|view"):
        classify_wardrobe(
            {"textures/missing.png": views},
            scorer=lambda *_args, **_kwargs: pytest.fail("missing views must not score"),
            asset_manifest_sha256=ASSET_MANIFEST,
            classifier=CLASSIFIER,
            min_confidence=0.90,
        )


def test_catalog_json_is_canonical_and_stale_catalogs_are_rejected(
    tmp_path: Path,
) -> None:
    first_views = _views(tmp_path, "textures/zebra.png")
    second_views = _views(tmp_path, "textures/alpha.png")
    _write_views(first_views)
    _write_views(second_views)
    predictions = {
        "zebra": {view: ("top", 0.95) for view in first_views},
        "alpha": {view: ("bottom", 0.95) for view in second_views},
    }

    from perpetua.pipelines.shared.wardrobe_classifier import (
        classify_wardrobe,
        load_wardrobe_catalog,
        write_wardrobe_catalog,
    )

    catalog, _report = classify_wardrobe(
        {
            "textures/zebra.png": first_views,
            "textures/alpha.png": second_views,
        },
        scorer=_scorer(predictions),
        asset_manifest_sha256=ASSET_MANIFEST,
        classifier=CLASSIFIER,
        min_confidence=0.90,
    )
    destination = tmp_path / "wardrobe.json"
    write_wardrobe_catalog(destination, catalog)

    raw = destination.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw == json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    assert list(json.loads(raw)["assets"]) == [
        "textures/alpha.png",
        "textures/zebra.png",
    ]
    assert load_wardrobe_catalog(destination, asset_manifest_sha256=ASSET_MANIFEST) == catalog
    with pytest.raises(ValueError, match="stale|manifest"):
        load_wardrobe_catalog(destination, asset_manifest_sha256="b" * 64)
