from pathlib import Path

import pytest

from perpetua.pipelines.indoor import cli


def test_indoor_cli_accepts_exactly_one_toml_config_path(tmp_path: Path) -> None:
    config_path = tmp_path / "indoor.toml"
    config_path.write_text("", encoding="utf-8")

    arguments = cli.build_parser().parse_args([str(config_path)])

    assert arguments.config == config_path


def test_indoor_cli_no_longer_accepts_generation_setting_flags(
    tmp_path: Path,
) -> None:
    parser = cli.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--output-dir",
                str(tmp_path / "output"),
                "--work-dir",
                str(tmp_path / "work"),
                "--blender",
                str(tmp_path / "blender"),
                "--kimodo-python",
                str(tmp_path / "kimodo"),
                "--smplx-addon-zip",
                str(tmp_path / "smplx.zip"),
                "--seed",
                "42",
            ]
        )
