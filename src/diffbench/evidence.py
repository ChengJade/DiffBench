"""Strict evidence statuses shared by primary and child evaluation."""

from __future__ import annotations

VALID_SUPPORT = ("none", "partial", "full")
VALID_STATUSES = (
    "fully_clean",
    "fully_with_error",
    "partial_clean",
    "partial_with_error",
    "incorrect",
    "not_mentioned",
)
SUPPORT_RANK = {"none": 0, "partial": 1, "full": 2}


def status_from_evidence(support: str, same_target_error: bool) -> str:
    if support not in SUPPORT_RANK:
        raise ValueError(f"Unknown support value: {support}")
    if support == "full":
        return "fully_with_error" if same_target_error else "fully_clean"
    if support == "partial":
        return "partial_with_error" if same_target_error else "partial_clean"
    return "incorrect" if same_target_error else "not_mentioned"
