"""Frozen prompt loading and rendering."""

from __future__ import annotations

import hashlib
from pathlib import Path

_PROMPT_ROOT = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> str:
    path = _PROMPT_ROOT / f"{name}.txt"
    return path.read_text(encoding="utf-8").strip()


def prompt_sha256(name: str) -> str:
    return hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()


def render_prompt(name: str, **values: str) -> str:
    text = load_prompt(name)
    for key, value in values.items():
        token = "{" + key + "}"
        if token not in text:
            raise ValueError(f"Prompt {name} has no placeholder {token}")
        text = text.replace(token, value)
    if any("{" + key + "}" in text for key in values):
        raise ValueError(f"Prompt {name} rendering was incomplete")
    return text
