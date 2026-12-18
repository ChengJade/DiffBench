"""Nonsecret provider and model profile configuration."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_ALIAS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ADAPTER_PROTOCOLS = {
    "openai": {"responses", "chat_completions"},
    "openai_compatible": {"responses", "chat_completions"},
    "anthropic": {"messages"},
    "google": {"generate_content"},
}


@dataclass(frozen=True)
class ProviderProfile:
    name: str
    adapter: str
    api_key_env: str
    base_url_env: str | None = None


@dataclass(frozen=True)
class ModelProfile:
    alias: str
    provider: str
    api_model: str
    protocol: str
    reasoning_effort: str = "none"


@dataclass(frozen=True)
class ProviderConfiguration:
    providers: dict[str, ProviderProfile]
    models: dict[str, ModelProfile]


@dataclass(frozen=True)
class RuntimeModel:
    profile: ModelProfile
    provider: ProviderProfile
    api_key: str = field(repr=False)
    base_url: str | None = None

    def public_dict(self) -> dict[str, str | None]:
        return {
            "model_name": self.profile.alias,
            "api_model": self.profile.api_model,
            "provider_profile": self.provider.name,
            "adapter": self.provider.adapter,
            "protocol": self.profile.protocol,
            "reasoning_effort": self.profile.reasoning_effort,
        }


def validate_model_alias(alias: str) -> str:
    if not MODEL_ALIAS.fullmatch(alias):
        raise ValueError(
            "Model aliases must match [A-Za-z0-9][A-Za-z0-9._-]*: " + repr(alias)
        )
    return alias


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a TOML table")
    return value


def load_provider_configuration(
    path: Path | None,
    requested_models: list[str] | tuple[str, ...],
) -> ProviderConfiguration:
    aliases = [validate_model_alias(str(alias)) for alias in requested_models]
    if path is None:
        provider = ProviderProfile("openai", "openai", "OPENAI_API_KEY")
        return ProviderConfiguration(
            providers={"openai": provider},
            models={
                alias: ModelProfile(alias, "openai", alias, "responses", "high")
                for alias in aliases
            },
        )
    if path.is_absolute():
        raise ValueError("Provider configuration path must be relative")
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    providers: dict[str, ProviderProfile] = {}
    for name, raw_value in _mapping(payload.get("providers"), "providers").items():
        raw = _mapping(raw_value, f"providers.{name}")
        if "api_key" in raw or "base_url" in raw:
            raise ValueError(
                f"providers.{name} must use environment-variable names, not literal secrets/URLs"
            )
        adapter = str(raw.get("adapter", "")).strip()
        key_env = str(raw.get("api_key_env", "")).strip()
        base_url_env = str(raw.get("base_url_env", "")).strip() or None
        if adapter not in ADAPTER_PROTOCOLS or not key_env:
            raise ValueError(f"Invalid provider profile: {name}")
        providers[name] = ProviderProfile(name, adapter, key_env, base_url_env)

    models: dict[str, ModelProfile] = {}
    for alias, raw_value in _mapping(payload.get("models"), "models").items():
        validate_model_alias(alias)
        raw = _mapping(raw_value, f"models.{alias}")
        provider_name = str(raw.get("provider", "")).strip()
        api_model = str(raw.get("api_model", "")).strip()
        protocol = str(raw.get("protocol", "")).strip()
        reasoning = str(raw.get("reasoning_effort", "none")).strip()
        if provider_name not in providers or not api_model:
            raise ValueError(f"Invalid model profile: {alias}")
        if protocol not in ADAPTER_PROTOCOLS[providers[provider_name].adapter]:
            raise ValueError(
                f"Protocol {protocol!r} is not valid for {providers[provider_name].adapter}"
            )
        models[alias] = ModelProfile(
            alias, provider_name, api_model, protocol, reasoning
        )
    missing = [alias for alias in aliases if alias not in models]
    if missing:
        raise ValueError(f"Models are absent from provider configuration: {missing}")
    return ProviderConfiguration(providers, models)


def resolve_runtime_model(
    configuration: ProviderConfiguration, alias: str
) -> RuntimeModel:
    profile = configuration.models[validate_model_alias(alias)]
    provider = configuration.providers[profile.provider]
    api_key = os.environ.get(provider.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Required credential environment variable is not set: {provider.api_key_env}"
        )
    base_url = None
    if provider.base_url_env:
        base_url = os.environ.get(provider.base_url_env, "").strip() or None
        if not base_url:
            raise RuntimeError(
                f"Required base URL environment variable is not set: {provider.base_url_env}"
            )
    return RuntimeModel(profile, provider, api_key, base_url)
