from pathlib import Path

import pytest

from perpetua.pipelines.indoor.route_stage import _write_contact_sheet
from perpetua.pipelines.indoor.route_types import trial_directory


def _cell(tmp_path: Path, name: str) -> Path:
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (400, 420), "white").save(path)
    return path


def test_contact_sheet_tiles_every_trial(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")
    cells = [(_cell(tmp_path, f"trial{index}"), f"cell {index}") for index in range(16)]

    destination = _write_contact_sheet(
        cells, tmp_path / "sheet.png", columns=4, title="sweep"
    )

    assert destination.is_file()
    with Image.open(destination) as sheet:
        # Four columns and four rows of fixed-size cells, plus the title strip.
        assert sheet.width == 4 * 520
        assert sheet.height == 4 * 560 + 36


def test_trial_directory_names_what_the_trial_varies() -> None:
    name = trial_directory({"seed_index": 3, "blur_seconds": 0.75})

    assert name == "optimizer_sweep/seed-03/blur-0.75"
