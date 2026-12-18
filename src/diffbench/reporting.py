"""Aligned strict-accuracy console, Markdown, and JSON reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .dataset import require_relative_path
from .io import publish_json, publish_text
from .taxonomy import PRIMARY_DIMENSIONS, TAXONOMY


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    lines = [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)),
        "-|-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    )
    return "\n".join(lines)


def render_strict_report(metrics: dict[str, Any]) -> str:
    primary_rows = []
    for dimension in PRIMARY_DIMENSIONS:
        item = metrics["primary"]["dimensions"][dimension]
        primary_rows.append(
            [
                dimension,
                str(item["fully_clean"]),
                str(item["units"]),
                _percent(item["strict_accuracy"]),
            ]
        )
    micro = metrics["primary"]["micro"]
    macro = metrics["primary"]["macro"]
    primary_rows.extend(
        [
            [
                "Primary micro",
                str(micro["fully_clean"]),
                str(micro["units"]),
                _percent(micro["strict_accuracy"]),
            ],
            [
                "Primary macro",
                "—",
                str(macro["categories"]),
                _percent(macro["strict_accuracy"]),
            ],
        ]
    )
    child_rows = []
    for dimension in PRIMARY_DIMENSIONS:
        for child in TAXONOMY[dimension]:
            item = metrics["subdimensions"]["by_parent"][dimension][child]
            child_rows.append(
                [
                    dimension,
                    child,
                    str(item["fully_clean"]),
                    str(item["units"]),
                    _percent(item["strict_accuracy"]),
                ]
            )
    child_micro = metrics["subdimensions"]["micro"]
    child_macro = metrics["subdimensions"]["macro"]
    child_rows.extend(
        [
            [
                "All",
                "Subdimension micro",
                str(child_micro["fully_clean"]),
                str(child_micro["units"]),
                _percent(child_micro["strict_accuracy"]),
            ],
            [
                "All",
                "Subdimension macro",
                "—",
                str(child_macro["categories"]),
                _percent(child_macro["strict_accuracy"]),
            ],
        ]
    )
    return "\n".join(
        [
            f"# DiffBench Strict Accuracy — {metrics['prediction_model']}",
            "",
            "## Primary dimensions",
            "",
            _table(
                ["Dimension", "Fully Clean", "Units", "Strict Accuracy"],
                primary_rows,
            ),
            "",
            "## Subdimensions",
            "",
            _table(
                ["Parent", "Subdimension", "Fully Clean", "Units", "Strict Accuracy"],
                child_rows,
            ),
            "",
        ]
    )


def write_strict_report(
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    resume: bool = False,
    working_directory: Path | None = None,
) -> tuple[Path, Path, str]:
    cwd = (working_directory or Path.cwd()).resolve()
    root = (cwd / require_relative_path(output_dir, "output directory")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    model = str(metrics["prediction_model"])
    json_path = root / f"{model}_strict_results.json"
    markdown_path = root / f"{model}_strict_results.md"
    rendered = render_strict_report(metrics)
    publish_json(json_path, metrics, resume=resume)
    publish_text(markdown_path, rendered, resume=resume)
    return json_path, markdown_path, rendered
