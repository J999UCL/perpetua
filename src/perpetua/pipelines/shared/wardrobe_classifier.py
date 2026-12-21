"""Pure catalog assembly for one-time BEDLAM wardrobe classification."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_VIEWS = ("front", "side", "back")
_ATOMIC = frozenset({"underwear", "top", "bottom", "footwear", "outerwear"})
Score = Callable[[Path], tuple[str, float]]


def classify_wardrobe(
    asset_views: Mapping[str, Mapping[str, Path]],
    *,
    scorer: Any,
    asset_manifest_sha256: str,
    classifier: Mapping[str, Any],
    min_confidence: float,
    catalog_version: str = "bedlam-clip-v1",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Classify supplied three-view thumbnails without a Blender or model dependency."""

    assets: dict[str, dict[str, Any]] = {}
    exclusion_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    labels = tuple(sorted(_ATOMIC | {"full_outfit", "multi_piece", "unknown"}))
    for asset, views in sorted(asset_views.items()):
        if set(views) != set(_VIEWS):
            raise ValueError(f"asset {asset} must supply front, side, and back views")
        for view in _VIEWS:
            if not Path(views[view]).is_file():
                raise FileNotFoundError(f"missing {view} view for {asset}: {views[view]}")
        observed: dict[str, dict[str, Any]] = {}
        for view in _VIEWS:
            path = Path(views[view])
            label, confidence = scorer(path, candidate_labels=labels)
            if label not in labels or not isinstance(confidence, (int, float)):
                raise ValueError(f"classifier returned an invalid prediction for {asset}")
            observed[view] = {"label": label, "confidence": float(confidence)}
        predicted = {item["label"] for item in observed.values()}
        confidence = sum(item["confidence"] for item in observed.values()) / len(_VIEWS)
        reason: str | None = None
        label: str | None = None
        if len(predicted) != 1:
            reason = "disagreeing_views"
        else:
            candidate = next(iter(predicted))
            if candidate not in _ATOMIC:
                reason = "non_atomic_label"
            elif confidence < min_confidence:
                reason = "low_confidence"
            else:
                label = candidate
        entry: dict[str, Any] = {"eligible": reason is None, "label": label, "confidence": confidence, "views": {view: observed[view] for view in sorted(observed)}}
        if reason is not None:
            entry["exclusion_reason"] = reason
            exclusion_counts[reason] += 1
        else:
            assert label is not None
            label_counts[label] += 1
        assets[asset] = entry
    entries = [
        {
            "path": asset,
            "category": entry["label"],
            "confidence": entry["confidence"],
            "excluded": not entry["eligible"],
            "views": entry["views"],
            **(
                {"exclusion_reason": entry["exclusion_reason"]}
                if "exclusion_reason" in entry
                else {}
            ),
        }
        for asset, entry in sorted(assets.items())
    ]
    catalog = {
        "schema_version": 1,
        "catalog_version": catalog_version,
        "bedlam_manifest_sha256": asset_manifest_sha256,
        "asset_manifest_sha256": asset_manifest_sha256,
        "classifier": dict(classifier),
        "entries": entries,
        "assets": assets,
    }
    report = {
        "asset_count": len(assets),
        "eligible_count": sum(label_counts.values()),
        "excluded_count": sum(exclusion_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "classifier": dict(classifier),
    }
    return catalog, report


def write_wardrobe_catalog(path: str | Path, catalog: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_wardrobe_catalog(path: str | Path, *, asset_manifest_sha256: str) -> dict[str, Any]:
    try:
        catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read wardrobe catalog: {path}") from error
    if catalog.get("asset_manifest_sha256") != asset_manifest_sha256:
        raise ValueError("wardrobe catalog is stale for the asset manifest")
    return catalog


__all__ = ["classify_wardrobe", "load_wardrobe_catalog", "write_wardrobe_catalog"]
