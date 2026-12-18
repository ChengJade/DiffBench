from __future__ import annotations

from pathlib import Path

import pytest

from diffbench.config import load_provider_configuration, resolve_runtime_model


def test_default_openai_profile_uses_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    config = load_provider_configuration(None, ["model-a"])
    runtime = resolve_runtime_model(config, "model-a")
    assert runtime.profile.api_model == "model-a"
    assert "secret-value" not in repr(runtime)
    assert "secret-value" not in str(runtime.public_dict())


def test_provider_file_rejects_literal_keys(tmp_path: Path) -> None:
    path = tmp_path / "providers.toml"
    path.write_text(
        "[providers.bad]\nadapter='openai'\napi_key='secret'\n"
        "[models.m]\nprovider='bad'\napi_model='m'\nprotocol='responses'\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_provider_configuration(path, ["m"])
