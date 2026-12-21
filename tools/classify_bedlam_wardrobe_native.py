"""Batch-classify clothes-only BEDLAM overlays with a host-native CLIP setup.

This one-time tool consumes the fixed UV lookup cache. It does not start a
renderer or write per-overlay views: every overlay is sampled into three
clothes-only panels in CUDA memory, then scored by CLIP in panel batches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from perpetua.pipelines.shared.wardrobe_uv_lookup import load_uv_lookup
from perpetua.pipelines.shared.wardrobe_uv_sampling import grid_sample_coordinates

LABELS = (
    "underwear",
    "top",
    "bottom",
    "footwear",
    "outerwear",
    "full_outfit",
    "multi_piece",
    "unknown",
)
ATOMIC_LABELS = frozenset(LABELS[:5])
PROMPTS = {
    "underwear": "underwear or briefs",
    "top": "a shirt, t-shirt, blouse, or top",
    "bottom": "pants, trousers, shorts, or a skirt",
    "footwear": "shoes, sneakers, or boots",
    "outerwear": "a jacket, coat, or outerwear",
    "full_outfit": "a complete outfit with a top and bottom",
    "multi_piece": "multiple separate clothing pieces",
    "unknown": "an unclear or unsuitable clothing texture",
}


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture-root", type=Path, required=True)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--revision", default="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--atlas-resolution", type=int, default=512)
    parser.add_argument("--panel-resolution", type=int, default=224)
    parser.add_argument("--decode-workers", type=int, default=16)
    parser.add_argument("--render-batch-size", type=int, default=64)
    parser.add_argument("--clip-panel-batch-size", type=int, default=3072)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _chunks(items: Sequence[Path], size: int) -> Iterable[Sequence[Path]]:
    for offset in range(0, len(items), size):
        yield items[offset : offset + size]


def _selection(texture_root: Path, limit: int | None) -> list[Path]:
    paths = sorted(texture_root.rglob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no clothing PNGs under {texture_root}")
    if limit is None or limit >= len(paths):
        return paths
    if limit <= 0:
        raise ValueError("--limit must be positive")
    indices = np.linspace(0, len(paths) - 1, num=limit, dtype=np.int64)
    return [paths[index] for index in indices]


def _decode(path: Path, resolution: int) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGBA").resize((resolution, resolution), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )


def _render_panels(
    atlases: np.ndarray,
    *,
    uv_grid: np.ndarray,
    visible: np.ndarray,
    panel_resolution: int,
    device: Any,
) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    grid = torch.from_numpy(grid_sample_coordinates(uv_grid)).permute(0, 3, 1, 2)
    grid = functional.interpolate(grid, size=(panel_resolution, panel_resolution), mode="bilinear", align_corners=True)
    grid = grid.permute(0, 2, 3, 1).to(device)
    mask = functional.interpolate(
        torch.from_numpy(visible.astype(np.float32))[:, None],
        size=(panel_resolution, panel_resolution),
        mode="nearest",
    )[:, 0].to(device)
    source = torch.from_numpy(atlases).permute(0, 3, 1, 2)
    if device.type == "cuda":
        source = source.pin_memory()
    source = source.to(device, non_blocking=device.type == "cuda").float().div_(255.0)
    views, height, width, _ = grid.shape
    sample_grid = grid.unsqueeze(0).expand(len(atlases), -1, -1, -1, -1).reshape(-1, height, width, 2)
    sampled = functional.grid_sample(
        source.repeat_interleave(views, dim=0),
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).reshape(len(atlases), views, 4, height, width)
    alpha = sampled[:, :, 3:4] * mask[None, :, None]
    rgb = sampled[:, :, :3] * alpha + (1.0 - alpha)
    return rgb.permute(0, 1, 3, 4, 2).clamp(0.0, 1.0).mul(255).byte().cpu().numpy()


def _score_panels(panels: np.ndarray, model_path: Path, device: Any, panel_batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from transformers import AutoModelForZeroShotImageClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForZeroShotImageClassification.from_pretrained(
        model_path, local_files_only=True
    ).to(device).eval()
    text = processor(text=[PROMPTS[label] for label in LABELS], padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        text_features = model.text_projection(model.text_model(**text).pooler_output)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    flat = panels.reshape(-1, *panels.shape[2:])
    labels: list[np.ndarray] = []
    confidence: list[np.ndarray] = []
    for offset in range(0, len(flat), panel_batch_size):
        images = [Image.fromarray(panel, "RGB") for panel in flat[offset : offset + panel_batch_size]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        with torch.inference_mode():
            image_features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T * model.logit_scale.exp()
            probabilities = logits.softmax(dim=-1)
            scores, indices = probabilities.max(dim=-1)
        labels.append(indices.cpu().numpy())
        confidence.append(scores.cpu().numpy())
    return np.concatenate(labels).reshape(panels.shape[:2]), np.concatenate(confidence).reshape(panels.shape[:2])


def _decision(labels: Sequence[str], confidence: Sequence[float], threshold: float) -> tuple[str | None, str | None, float]:
    average = float(np.mean(confidence))
    if len(set(labels)) != 1:
        return None, "disagreeing_views", average
    label = labels[0]
    if label not in ATOMIC_LABELS:
        return None, "non_atomic_label", average
    if average < threshold:
        return None, "low_confidence", average
    return label, None, average


def _contact_sheet(records: Sequence[dict[str, Any]], panels: np.ndarray, destination: Path) -> None:
    columns, cell = 8, 128
    rows = max(1, (len(records) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell, rows * (cell + 34)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (record, panel) in enumerate(zip(records, panels, strict=True)):
        image = Image.fromarray(panel[0], "RGB")
        image.thumbnail((cell - 8, cell - 32))
        x, y = (index % columns) * cell, (index // columns) * (cell + 34)
        sheet.paste(image, (x + (cell - image.width) // 2, y))
        label = record["category"] or record["exclusion_reason"]
        draw.text((x + 3, y + cell - 28), str(label)[:19], fill="black")
        draw.text((x + 3, y + cell - 14), Path(record["path"]).stem[-18:], fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    if args.atlas_resolution <= 0 or args.panel_resolution <= 0:
        raise ValueError("image resolutions must be positive")
    if args.decode_workers <= 0 or args.render_batch_size <= 0 or args.clip_panel_batch_size <= 0:
        raise ValueError("batch and worker sizes must be positive")
    if not 0.0 < args.min_confidence <= 1.0:
        raise ValueError("--min-confidence must be in (0, 1]")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the native wardrobe classifier requires CUDA")
    device = torch.device("cuda")
    lookup = load_uv_lookup(args.lookup)
    root = args.texture_root.resolve()
    paths = _selection(root, args.limit)
    started = time.perf_counter()
    panels: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=args.decode_workers) as executor:
        for batch in _chunks(paths, args.render_batch_size):
            atlases = np.stack(list(executor.map(lambda path: _decode(path, args.atlas_resolution), batch)))
            panels.append(
                _render_panels(
                    atlases,
                    uv_grid=lookup.uv_grid,
                    visible=lookup.visible,
                    panel_resolution=args.panel_resolution,
                    device=device,
                )
            )
    rendered = np.concatenate(panels)
    label_indices, scores = _score_panels(rendered, args.model_path.resolve(), device, args.clip_panel_batch_size)
    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for path, row_labels, row_scores in zip(paths, label_indices, scores, strict=True):
        labels = [LABELS[index] for index in row_labels]
        category, reason, confidence = _decision(labels, row_scores.tolist(), args.min_confidence)
        counts[category or reason or "unknown"] += 1
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "category": category,
                "exclusion_reason": reason,
                "confidence": confidence,
                "views": {
                    view: {"label": label, "confidence": float(score)}
                    for view, label, score in zip(("front", "side", "back"), labels, row_scores, strict=True)
                },
            }
        )
    elapsed = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "smoke": args.limit is not None,
        "asset_count": len(records),
        "bedlam_manifest_sha256": _sha256(args.manifest) if args.manifest else None,
        "lookup": {"version": lookup.version, "metadata": dict(lookup.metadata)},
        "classifier": {"model_id": args.model_id, "revision": args.revision},
        "execution": {
            "device": torch.cuda.get_device_name(device),
            "render_batch_size": args.render_batch_size,
            "clip_panel_batch_size": args.clip_panel_batch_size,
            "elapsed_seconds": elapsed,
            "assets_per_second": len(records) / elapsed,
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
        "counts": dict(sorted(counts.items())),
        "entries": records,
    }
    (args.output_dir / "smoke-results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _contact_sheet(records, rendered, args.output_dir / "front-contact-sheet.png")
    print(json.dumps({"output_dir": str(args.output_dir), "counts": payload["counts"], "execution": payload["execution"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
