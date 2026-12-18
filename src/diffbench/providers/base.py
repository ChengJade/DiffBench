"""Provider-neutral model request contract."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from ..config import RuntimeModel
from ..image_encoding import EncodedImage
from ..redaction import redact_text
from ..schemas import ModelResponse


@dataclass(frozen=True)
class ModelRequest:
    system: str
    prompt: str
    images: tuple[EncodedImage, ...] = ()
    max_output_tokens: int = 32768
    temperature: float | None = 0.0


class ModelAdapter(Protocol):
    def complete(self, request: ModelRequest) -> ModelResponse: ...


def complete_with_retries(
    adapter: ModelAdapter,
    request: ModelRequest,
    *,
    attempts: int = 3,
    secrets: tuple[str, ...] = (),
) -> ModelResponse:
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = adapter.complete(request)
            if response.finish_reason in {"length", "max_tokens", "incomplete"}:
                raise RuntimeError(
                    f"Model response was truncated ({response.finish_reason})"
                )
            return response
        except Exception as error:  # provider SDKs expose different error classes
            last_error = error
            status = getattr(error, "status_code", None)
            if status in {400, 401, 403, 404, 422} or attempt == attempts:
                break
            retry_after = getattr(error, "retry_after", None)
            delay = min(float(retry_after), 60.0) if retry_after else 2 ** (attempt - 1)
            time.sleep(delay)
    raise RuntimeError(
        f"Model request failed after {attempts} attempts: "
        + redact_text(last_error, secrets)
    ) from None


def create_adapter(runtime: RuntimeModel, timeout: float = 600.0) -> ModelAdapter:
    adapter = runtime.provider.adapter
    if adapter in {"openai", "openai_compatible"}:
        from .openai_adapter import OpenAIAdapter

        return OpenAIAdapter(runtime, timeout=timeout)
    if adapter == "anthropic":
        from .anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(runtime, timeout=timeout)
    if adapter == "google":
        from .google_adapter import GoogleAdapter

        return GoogleAdapter(runtime, timeout=timeout)
    raise ValueError(f"Unsupported provider adapter: {adapter}")
