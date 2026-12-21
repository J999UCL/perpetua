"""Classify pre-rendered BEDLAM mannequin views into a canonical catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from .wardrobe_classifier import classify_wardrobe, write_wardrobe_catalog

_PROMPTS = {
    "underwear": "a person wearing underwear",
    "top": "a person wearing a shirt or top",
    "bottom": "a person wearing trousers, shorts, or a skirt",
    "footwear": "a person wearing shoes or boots",
    "outerwear": "a person wearing a jacket or coat over clothing",
    "full_outfit": "a person wearing a full outfit",
    "multi_piece": "a person wearing multiple garment pieces",
    "unknown": "a person with no clearly classifiable garment",
}


def _asset_views(root: Path) -> dict[str, dict[str, Path]]:
    assets: dict[str, dict[str, Path]] = {}
    for front in sorted(root.rglob("front.png")):
        directory = front.parent
        relative = directory.relative_to(root).as_posix() + ".png"
        assets[relative] = {view: directory / f"{view}.png" for view in ("front", "side", "back")}
    if not assets:
        raise FileNotFoundError(f"no front/side/back wardrobe views found under {root}")
    return assets


def _model_files(root: Path) -> list[dict[str, str]]:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append({"path": path.relative_to(root).as_posix(), "sha256": digest})
    return records


def _contact_sheet(
    paths: list[Path], destination: Path, *, title: str, columns: int = 8
) -> None:
    """Write a compact inspectable sheet of front-view classification results."""

    from PIL import Image, ImageDraw

    cell_width, cell_height = 192, 224
    rows = max(1, (len(paths) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height + 32), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill="black")
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_width - 8, cell_height - 28))
        x = (index % columns) * cell_width + (cell_width - image.width) // 2
        y = 32 + (index // columns) * cell_height
        sheet.paste(image, (x, y))
        draw.text((index % columns * cell_width + 4, y + cell_height - 24), path.parent.name[-25:], fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


def write_contact_sheets(
    catalog: dict[str, object], views_root: Path, output_dir: Path
) -> None:
    """Group eligible and excluded overlays into reviewable contact sheets."""

    groups: dict[str, list[Path]] = {}
    for entry in catalog["entries"]:  # type: ignore[index]
        assert isinstance(entry, dict)
        group = str(entry["category"] if not entry["excluded"] else entry.get("exclusion_reason", "excluded"))
        groups.setdefault(group, []).append(
            views_root / Path(str(entry["path"])).with_suffix("") / "front.png"
        )
    for group, paths in sorted(groups.items()):
        _contact_sheet(paths, output_dir / f"{group}.png", title=group)


def _clip_scorer(model_path: Path, device: str):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotImageClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForZeroShotImageClassification.from_pretrained(model_path, local_files_only=True).to(device).eval()

    def score(path: Path, *, candidate_labels: tuple[str, ...]) -> tuple[str, float]:
        prompts = [_PROMPTS[label] for label in candidate_labels]
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, text=prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            probabilities = model(**inputs).logits_per_image[0].softmax(dim=-1)
        index = int(probabilities.argmax().item())
        return candidate_labels[index], float(probabilities[index].item())

    return score


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--asset-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--contact-sheet-dir", type=Path, required=True)
    parser.add_argument("--catalog-version", default="bedlam-clip-v1")
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if not 0.0 < args.min_confidence <= 1.0:
        raise ValueError("--min-confidence must be in (0, 1]")
    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    classifier = {"model_id": args.model_id, "revision": args.revision, "files": _model_files(model_path)}
    catalog, report = classify_wardrobe(
        _asset_views(args.views_root.expanduser().resolve()),
        scorer=_clip_scorer(model_path, args.device),
        asset_manifest_sha256=args.asset_manifest_sha256,
        classifier=classifier,
        min_confidence=args.min_confidence,
        catalog_version=args.catalog_version,
    )
    write_wardrobe_catalog(args.output, catalog)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_contact_sheets(catalog, args.views_root.expanduser().resolve(), args.contact_sheet_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
