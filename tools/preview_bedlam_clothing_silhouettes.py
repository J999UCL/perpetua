"""Create a clothes-only mannequin contact sheet from BEDLAM RGBA overlays.

Run this with the dedicated host-native wardrobe environment, not the runtime
container.  It uses the static UV lookup cache and never starts Blender.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from perpetua.pipelines.shared.wardrobe_uv_lookup import load_uv_lookup
from perpetua.pipelines.shared.wardrobe_uv_sampling import grid_sample_coordinates


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atlas-resolution", type=int, default=512)
    return parser.parse_args(argv)


def _atlas(path: Path, resolution: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGBA").resize((resolution, resolution), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255.0


def _render(atlases: np.ndarray, uv_grid: np.ndarray, visible: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.from_numpy(atlases).permute(0, 3, 1, 2).to(device)
    views, height, width, _ = uv_grid.shape
    grid = torch.from_numpy(grid_sample_coordinates(uv_grid)).to(device)
    grid = grid.unsqueeze(0).expand(len(atlases), -1, -1, -1, -1).reshape(-1, height, width, 2)
    sampled = functional.grid_sample(
        source.repeat_interleave(views, dim=0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    sampled = sampled.reshape(len(atlases), views, 4, height, width).permute(0, 1, 3, 4, 2)
    alpha = sampled[..., 3:4] * torch.from_numpy(visible).to(device)[None, ..., None]
    rgb = sampled[..., :3] * alpha + (1.0 - alpha)
    return (rgb.clamp(0.0, 1.0).mul(255).byte().cpu().numpy())


def _contact_sheet(images: np.ndarray, overlays: Sequence[Path]) -> Image.Image:
    panel_height, panel_width = images.shape[2:4]
    label_height, row_gap = 28, 12
    sheet = Image.new(
        "RGB",
        (panel_width * 3, (panel_height + label_height + row_gap) * len(images)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    views = ("front", "side", "back")
    for row, (rendered, overlay) in enumerate(zip(images, overlays, strict=True)):
        top = row * (panel_height + label_height + row_gap)
        for column, (view, panel) in enumerate(zip(views, rendered, strict=True)):
            sheet.paste(Image.fromarray(panel, "RGB"), (column * panel_width, top))
            draw.text((column * panel_width + 6, top + 6), view, fill="black")
        draw.text((6, top + panel_height + 6), overlay.name, fill="black")
    return sheet


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    if args.atlas_resolution <= 0:
        raise ValueError("--atlas-resolution must be positive")
    lookup = load_uv_lookup(args.lookup)
    atlases = np.stack([_atlas(path, args.atlas_resolution) for path in args.overlay])
    rendered = _render(atlases, lookup.uv_grid, lookup.visible)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _contact_sheet(rendered, args.overlay).save(args.output)
    print({"output": str(args.output.resolve()), "overlays": [str(path) for path in args.overlay]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
