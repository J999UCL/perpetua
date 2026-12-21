import sys
from types import SimpleNamespace

import pytest

from perpetua import cli


@pytest.mark.parametrize("command", sorted(cli.COMMAND_MODULES))
def test_unified_cli_lazily_dispatches_source_command(monkeypatch, command):
    received = []

    def import_module(name):
        assert name == cli.COMMAND_MODULES[command]
        return SimpleNamespace(main=lambda arguments: received.append(arguments) or 7)

    monkeypatch.setattr(cli.importlib, "import_module", import_module)
    assert cli.main([command, "--example", "value"]) == 7
    assert received == [["--example", "value"]]


def test_unified_cli_help_does_not_import_pipeline(monkeypatch, capsys):
    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda _name: pytest.fail("help must not import a pipeline"),
    )
    assert cli.main(["--help"]) == 0
    assert "indoor" in capsys.readouterr().out


def test_unified_cli_uses_process_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["perpetua", "track", "all"])
    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda name: SimpleNamespace(
            main=lambda arguments: 0
            if name == cli.COMMAND_MODULES["track"] and arguments == ["all"]
            else 1
        ),
    )
    assert cli.main() == 0


def test_unified_cli_routes_bedlam_wardrobe_classifier(monkeypatch):
    received = []
    command = "classify-bedlam-wardrobe"

    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda name: SimpleNamespace(
            main=lambda arguments: received.append(arguments) or 0
            if name == cli.COMMAND_MODULES[command]
            else pytest.fail(f"unexpected module: {name}")
        ),
    )

    assert cli.main([command, "--views-root", "/tmp/views"]) == 0
    assert received == [["--views-root", "/tmp/views"]]
