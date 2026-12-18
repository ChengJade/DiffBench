"""Append-only pair checkpoints with strict run fingerprints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io import append_jsonl, load_jsonl


@dataclass
class PairCheckpoint:
    path: Path
    stage: str
    run_fingerprint: str

    def completed(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for row in load_jsonl(self.path, tolerate_truncated_tail=True):
            if row.get("stage") != self.stage:
                raise ValueError(f"Unexpected stage in checkpoint {self.path}")
            if row.get("run_fingerprint") != self.run_fingerprint:
                raise ValueError(f"Checkpoint fingerprint mismatch: {self.path}")
            pair_id = str(row.get("pair_id", ""))
            if not pair_id:
                raise ValueError(f"Checkpoint row is missing pair_id: {self.path}")
            latest[pair_id] = row
        return {
            pair_id: row
            for pair_id, row in latest.items()
            if row.get("succeeded") is True and isinstance(row.get("result"), dict)
        }

    def append_success(self, pair_id: str, pair_fingerprint: str, result: dict[str, Any]) -> None:
        append_jsonl(
            self.path,
            {
                "schema_version": 1,
                "stage": self.stage,
                "run_fingerprint": self.run_fingerprint,
                "pair_id": pair_id,
                "pair_fingerprint": pair_fingerprint,
                "succeeded": True,
                "result": result,
            },
        )

    def append_error(self, pair_id: str, pair_fingerprint: str, error: str) -> None:
        append_jsonl(
            self.path.with_name(self.path.stem + ".errors.jsonl"),
            {
                "schema_version": 1,
                "stage": self.stage,
                "run_fingerprint": self.run_fingerprint,
                "pair_id": pair_id,
                "pair_fingerprint": pair_fingerprint,
                "succeeded": False,
                "error": error,
            },
        )
