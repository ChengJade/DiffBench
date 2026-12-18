"""Portable relative-path DiffBench dataset loader."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from .io import canonical_sha256
from .schemas import DatasetPair, GoldenDifference

REQUIRED_MANIFEST_FIELDS = (
    "pair_id",
    "reference_image",
    "candidate_image",
    "golden_differences_path",
)


def require_relative_path(value: str | Path, label: str) -> str:
    text = str(value).strip().replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a non-empty relative path without '..': {text!r}")
    return path.as_posix()


def _resolve_inside(root: Path, relative: str, label: str) -> Path:
    normalized = require_relative_path(relative, label)
    resolved = (root / normalized).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes the dataset root: {relative!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {relative}")
    return resolved


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        rows = payload.get("pairs") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Manifest must be JSONL, a JSON array, or {'pairs': [...]} object")
    return rows


def _load_golden(path: Path, pair_id: str) -> tuple[GoldenDifference, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        declared_pair = payload.get("pair_id")
        if declared_pair is not None and str(declared_pair) != pair_id:
            raise ValueError(f"Golden pair_id mismatch for {pair_id}")
        rows = payload.get("golden_differences")
    else:
        rows = None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Golden file for {pair_id} must contain an array")
    differences = tuple(GoldenDifference.from_mapping(row) for row in rows)
    identifiers = [item.difference_id for item in differences]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Duplicate Golden difference IDs for {pair_id}")
    return differences


def load_dataset(
    dataset_root: str | Path,
    manifest: str | Path,
    *,
    working_directory: Path | None = None,
) -> tuple[DatasetPair, ...]:
    cwd = (working_directory or Path.cwd()).resolve()
    root_relative = require_relative_path(dataset_root, "dataset root")
    root = (cwd / root_relative).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root_relative}")
    manifest_relative = require_relative_path(manifest, "manifest")
    manifest_path = _resolve_inside(root, manifest_relative, "manifest")

    output: list[DatasetPair] = []
    seen_pairs: set[str] = set()
    for index, row in enumerate(_read_manifest(manifest_path), 1):
        missing = [field for field in REQUIRED_MANIFEST_FIELDS if not row.get(field)]
        if missing:
            raise ValueError(f"Manifest row {index} is missing: {', '.join(missing)}")
        pair_id = str(row["pair_id"]).strip()
        if not pair_id or pair_id in seen_pairs:
            raise ValueError(f"Empty or duplicate pair_id at manifest row {index}: {pair_id!r}")
        seen_pairs.add(pair_id)
        reference = require_relative_path(row["reference_image"], "reference image")
        candidate = require_relative_path(row["candidate_image"], "candidate image")
        golden_path = require_relative_path(
            row["golden_differences_path"], "Golden differences path"
        )
        runtime_reference = _resolve_inside(root, reference, "reference image")
        runtime_candidate = _resolve_inside(root, candidate, "candidate image")
        runtime_golden = _resolve_inside(root, golden_path, "Golden differences path")
        output.append(
            DatasetPair(
                pair_id=pair_id,
                reference_image=reference,
                candidate_image=candidate,
                golden_differences_path=golden_path,
                runtime_reference_image=runtime_reference,
                runtime_candidate_image=runtime_candidate,
                runtime_golden_path=runtime_golden,
                golden_differences=_load_golden(runtime_golden, pair_id),
            )
        )
    return tuple(output)


def dataset_fingerprint(pairs: tuple[DatasetPair, ...]) -> str:
    return canonical_sha256(
        [
            {
                **pair.public_dict(),
                "golden_differences": [item.to_dict() for item in pair.golden_differences],
            }
            for pair in pairs
        ]
    )
