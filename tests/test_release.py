from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

from scripts.check_release import scan_archive


def test_release_tree_scan_passes() -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/check_release.py")],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _write_archive(path: Path, name: str, content: bytes) -> None:
    with tarfile.open(path, "w:gz") as archive:
        item = tarfile.TarInfo(name)
        item.size = len(content)
        archive.addfile(item, io.BytesIO(content))


def test_archive_scan_allows_environment_example(tmp_path: Path) -> None:
    archive = tmp_path / "good.tar.gz"
    _write_archive(
        archive,
        "diffbench-0.1.0/.env.example",
        b"OPENAI_API_KEY=replace-with-your-key\n",
    )
    assert scan_archive(archive) == []


def test_archive_scan_rejects_credential_content(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar.gz"
    credential = b"api_" + b"key='" + b"not-a-real-credential-value" + b"'\n"
    _write_archive(archive, "diffbench-0.1.0/config.py", credential)
    errors = scan_archive(archive)
    assert any("Potential credential" in error for error in errors)
