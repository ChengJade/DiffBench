"""Deterministic strict-only DiffBench metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .dataset import require_relative_path
from .evidence import VALID_STATUSES
from .io import load_jsonl
from .taxonomy import PRIMARY_DIMENSIONS, TAXONOMY


def _summary(statuses: list[str]) -> dict[str, Any]:
    invalid = set(statuses) - set(VALID_STATUSES)
    if invalid:
        raise ValueError(f"Unknown evidence statuses: {sorted(invalid)}")
    counts = Counter(statuses)
    units = len(statuses)
    correct = counts["fully_clean"]
    return {
        "fully_clean": correct,
        "units": units,
        "strict_accuracy": correct / units if units else None,
        "status_counts": {status: counts[status] for status in VALID_STATUSES},
    }


def _aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    units = sum(item["units"] for item in items)
    correct = sum(item["fully_clean"] for item in items)
    return {
        "fully_clean": correct,
        "units": units,
        "strict_accuracy": correct / units if units else None,
    }


def _macro(items: list[dict[str, Any]]) -> dict[str, Any]:
    values = [item["strict_accuracy"] for item in items if item["strict_accuracy"] is not None]
    return {
        "categories": len(values),
        "strict_accuracy": sum(values) / len(values) if values else None,
    }


def compute_strict_metrics(
    mapping_rows: list[dict[str, Any]],
    subdimension_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if [row.get("pair_id") for row in mapping_rows] != [
        row.get("pair_id") for row in subdimension_rows
    ]:
        raise ValueError("Mapping and subdimension pair order differs")
    prediction_models = {
        str(row.get("prediction_model", ""))
        for row in mapping_rows + subdimension_rows
    }
    if len(prediction_models) != 1 or "" in prediction_models:
        raise ValueError("Evaluation artifacts must contain one prediction_model")
    prediction_model = prediction_models.pop()

    primary_statuses = {dimension: [] for dimension in PRIMARY_DIMENSIONS}
    primary_keys: set[tuple[str, str, str]] = set()
    for row in mapping_rows:
        pair_id = str(row["pair_id"])
        for result in row.get("primary_results", []):
            dimension = str(result.get("dimension", ""))
            key = (pair_id, str(result.get("difference_id", "")), dimension)
            if dimension not in primary_statuses or key in primary_keys:
                raise ValueError(f"Invalid or duplicate primary unit: {key}")
            primary_keys.add(key)
            primary_statuses[dimension].append(str(result.get("status", "")))
    primary_dimensions = {
        dimension: _summary(primary_statuses[dimension])
        for dimension in PRIMARY_DIMENSIONS
    }
    primary_items = list(primary_dimensions.values())

    child_statuses = {
        dimension: {child: [] for child in children}
        for dimension, children in TAXONOMY.items()
    }
    child_keys: set[tuple[str, str, str, str]] = set()
    for row in subdimension_rows:
        pair_id = str(row["pair_id"])
        for result in row.get("subdimension_results", []):
            dimension = str(result.get("dimension", ""))
            child = str(result.get("subdimension", ""))
            key = (
                pair_id,
                str(result.get("difference_id", "")),
                dimension,
                child,
            )
            if (
                dimension not in child_statuses
                or child not in child_statuses[dimension]
                or key in child_keys
            ):
                raise ValueError(f"Invalid or duplicate subdimension unit: {key}")
            child_keys.add(key)
            child_statuses[dimension][child].append(str(result.get("status", "")))
    child_results = {
        dimension: {
            child: _summary(child_statuses[dimension][child])
            for child in TAXONOMY[dimension]
        }
        for dimension in PRIMARY_DIMENSIONS
    }
    child_items = [
        child_results[dimension][child]
        for dimension in PRIMARY_DIMENSIONS
        for child in TAXONOMY[dimension]
    ]
    return {
        "schema_version": 1,
        "stage": "strict_accuracy",
        "prediction_model": prediction_model,
        "primary": {
            "dimensions": primary_dimensions,
            "micro": _aggregate(primary_items),
            "macro": _macro(primary_items),
        },
        "subdimensions": {
            "by_parent": child_results,
            "micro": _aggregate(child_items),
            "macro": _macro(child_items),
        },
    }


def load_and_compute_strict_metrics(
    mapping_path: Path,
    subdimension_path: Path,
    *,
    working_directory: Path | None = None,
) -> dict[str, Any]:
    cwd = (working_directory or Path.cwd()).resolve()
    mapping = (cwd / require_relative_path(mapping_path, "mapping file")).resolve()
    subdimensions = (
        cwd / require_relative_path(subdimension_path, "subdimension file")
    ).resolve()
    if not mapping.is_file() or not subdimensions.is_file():
        raise FileNotFoundError("Mapping or subdimension evidence file is missing")
    return compute_strict_metrics(load_jsonl(mapping), load_jsonl(subdimensions))
