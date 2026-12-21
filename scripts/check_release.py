#!/usr/bin/env python3
"""Reject machine-local, secret-bearing, or generated files before release."""

from __future__ import annotations

import argparse
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRECTORIES = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
    ".json",
    ".gitignore",
    ".example",
}
FORBIDDEN_TEXT = (
    "/" + "home/",
    "/" + "Users/",
    "127.0.0.1:" + "4142",
    "localhost:" + "4142",
    "copilot" + "-api",
)
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)authorization\s*[:=]\s*bearer\s+[A-Za-z0-9._~+/-]{12,}"),
    re.compile(
        r"(?i)(?:api_key|token|secret)\s*=\s*['\"]"
        r"(?!(?:replace|example|placeholder|your)[A-Za-z0-9._~+/-]*)"
        r"[A-Za-z0-9._~+/-]{16,}['\"]"
    ),
)
GENERATED_SUFFIXES = (
    "_diff_prediction.jsonl",
    "_prediction_tags.jsonl",
    "_prediction_golden_mapping.jsonl",
    "_subdimension_evidence.jsonl",
    "_strict_results.json",
    "_strict_results.md",
)


def files_to_scan() -> list[Path]:
    output = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRECTORIES or part.endswith(".egg-info") for part in relative.parts):
            continue
        if relative.as_posix() == "scripts/check_release.py":
            continue
        output.append(path)
    return sorted(output)


def scan_tree() -> list[str]:
    errors = []
    for path in files_to_scan():
        relative = path.relative_to(ROOT).as_posix()
        if path.name == ".env":
            errors.append(f"Committed .env file: {relative}")
        if relative.startswith("tests/") is False and path.name.endswith(GENERATED_SUFFIXES):
            errors.append(f"Generated artifact is not releasable: {relative}")
        # Only the project page's named WebP previews belong in the source tree.
        gallery_preview = re.fullmatch(r"docs/images/[0-9]+-(ref|cand|thumb)\.webp", relative)
        if not gallery_preview and not relative.startswith("tests/") and path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".sqlite",
        }:
            errors.append(f"Dataset/runtime binary is not releasable: {relative}")
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore", ".env.example"}:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"Text file is not UTF-8: {relative}")
                continue
            errors.extend(_text_errors(text, relative))
    return errors


def archive_files(path: Path) -> list[tuple[str, bytes]]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return [
                (item.filename, archive.read(item))
                for item in archive.infolist()
                if not item.is_dir()
            ]
    if tarfile.is_tarfile(path):
        output = []
        with tarfile.open(path) as archive:
            for item in archive.getmembers():
                if not item.isfile():
                    continue
                extracted = archive.extractfile(item)
                if extracted is None:
                    raise ValueError(f"Cannot read archive member: {item.name}")
                output.append((item.name, extracted.read()))
        return output
    raise ValueError(f"Unsupported archive: {path}")


def _text_errors(text: str, label: str) -> list[str]:
    errors = []
    for literal in FORBIDDEN_TEXT:
        if literal in text:
            errors.append(f"Forbidden machine/proxy reference in {label}: {literal}")
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            errors.append(f"Potential credential in {label}: {pattern.pattern}")
    return errors


def scan_archive(path: Path) -> list[str]:
    errors = []
    for name, content in archive_files(path):
        member = PurePosixPath(name)
        parts = member.parts
        label = f"{path.name}:{name}"
        if member.is_absolute() or ".." in parts:
            errors.append(f"Unsafe archive member path in {label}")
        if any(part in {".env", ".diffbench", "outputs", "__pycache__"} for part in parts):
            errors.append(f"Unexpected archive member in {label}")
        if member.name.endswith(GENERATED_SUFFIXES):
            errors.append(f"Generated artifact is not releasable: {label}")
        if member.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".sqlite"}:
            errors.append(f"Dataset/runtime binary is not releasable: {label}")
        if member.suffix.lower() in TEXT_SUFFIXES or member.name in {
            ".gitignore",
            ".env.example",
        }:
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                errors.append(f"Text archive member is not UTF-8: {label}")
            else:
                errors.extend(_text_errors(text, label))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    errors = scan_tree()
    for archive in args.archives:
        errors.extend(scan_archive(archive))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"Release scan passed: {len(files_to_scan())} files checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
