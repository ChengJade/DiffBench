from __future__ import annotations

from diffbench.cli import build_parser


def test_cli_exposes_modular_and_full_commands() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    for command in ("predict", "tag", "map", "evaluate", "run"):
        assert command in help_text
