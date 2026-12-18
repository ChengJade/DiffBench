from __future__ import annotations

import json
from pathlib import Path

import pytest

from diffbench.dataset import load_dataset, require_relative_path
from tests.helpers import make_dataset


def test_load_relative_dataset_and_multilabel_golden(tmp_path: Path) -> None:
    make_dataset(tmp_path)
    pairs = load_dataset("dataset", "manifest.jsonl", working_directory=tmp_path)
    assert [pair.pair_id for pair in pairs] == ["pair_1", "pair_2", "pair_3"]
    assert pairs[0].golden_differences[0].evaluation_dimensions == (
        "relation",
        "visual_properties",
    )
    assert pairs[0].golden_differences[0].annotation_for("relation").subdimensions == (
        "position",
        "alignment",
    )
    assert pairs[2].golden_differences == ()
    assert not pairs[0].reference_image.startswith("/")


def test_reject_absolute_and_traversal_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        require_relative_path("/tmp/data", "dataset")
    with pytest.raises(ValueError):
        require_relative_path("../data", "dataset")
    make_dataset(tmp_path)
    manifest = tmp_path / "dataset" / "manifest.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    row["reference_image"] = "../outside.png"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset("dataset", "manifest.jsonl", working_directory=tmp_path)
