"""Credential-safe error rendering."""

from __future__ import annotations

import re
from collections.abc import Iterable

_GENERIC_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+"),
    re.compile(r"(?i)((?:api[-_]?key|token|secret)\s*[:=]\s*)[^\s,;]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)(https?://)[^/@\s]+@"),
)


def redact_text(value: object, secrets: Iterable[str] = ()) -> str:
    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    for pattern in _GENERIC_PATTERNS:
        if pattern.pattern.startswith("(?i)(https?"):
            text = pattern.sub(r"\1[REDACTED]@", text)
        elif pattern.groups:
            text = pattern.sub(r"\1[REDACTED]", text)
        else:
            text = pattern.sub("[REDACTED]", text)
    return text
