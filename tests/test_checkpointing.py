from __future__ import annotations

from pathlib import Path

import pytest

from diffbench.checkpointing import PairCheckpoint


def test_checkpoint_tolerates_only_truncated_tail(tmp_path: Path) -> None:
    checkpoint = PairCheckpoint(tmp_path / "pairs.jsonl", "stage", "run")
    checkpoint.append_success("p1", "f1", {"value": 1})
    with checkpoint.path.open("a", encoding="utf-8") as handle:
        handle.write('{"truncated"')
    assert checkpoint.completed()["p1"]["result"] == {"value": 1}


def test_checkpoint_rejects_fingerprint_mismatch(tmp_path: Path) -> None:
    first = PairCheckpoint(tmp_path / "pairs.jsonl", "stage", "run-1")
    first.append_success("p1", "f1", {"value": 1})
    with pytest.raises(ValueError):
        PairCheckpoint(tmp_path / "pairs.jsonl", "stage", "run-2").completed()
