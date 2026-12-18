"""Deterministic and crash-safe file helpers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path, *, tolerate_truncated_tail: bool = False) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    output: list[dict[str, Any]] = []
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if tolerate_truncated_tail and index == len(lines):
                break
            raise ValueError(f"Invalid JSONL at {path}:{index}") from None
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row must be an object at {path}:{index}")
        output.append(value)
    return output


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_text(path: Path, text: str, *, resume: bool = False) -> None:
    data = text.encode("utf-8")
    if path.exists():
        if resume and path.read_bytes() == data:
            return
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".diffbench.tmp")
    with temporary.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite existing output: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_parent(path)


def publish_json(path: Path, value: Any, *, resume: bool = False) -> None:
    publish_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        resume=resume,
    )


def publish_jsonl(
    path: Path, rows: Iterable[dict[str, Any]], *, resume: bool = False
) -> None:
    publish_text(
        path,
        "".join(canonical_json(row) + "\n" for row in rows),
        resume=resume,
    )
