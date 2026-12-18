"""Anthropic Messages API adapter (optional dependency)."""

from __future__ import annotations

from typing import Any

from ..config import RuntimeModel
from ..schemas import ModelResponse
from .base import ModelRequest


class AnthropicAdapter:
    def __init__(self, runtime: RuntimeModel, timeout: float = 600.0):
        try:
            import anthropic
        except ImportError as error:
            raise RuntimeError(
                "Install DiffBench with the 'anthropic' extra to use this provider"
            ) from error
        kwargs: dict[str, Any] = {"api_key": runtime.api_key, "timeout": timeout}
        if runtime.base_url:
            kwargs["base_url"] = runtime.base_url
        self.runtime = runtime
        self.client = anthropic.Anthropic(**kwargs)

    def complete(self, request: ModelRequest) -> ModelResponse:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image.mime_type,
                    "data": image.base64_data,
                },
            }
            for image in request.images
        ]
        content.append({"type": "text", "text": request.prompt})
        kwargs: dict[str, Any] = {
            "model": self.runtime.profile.api_model,
            "max_tokens": request.max_output_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if request.system:
            kwargs["system"] = request.system
        if (
            self.runtime.profile.reasoning_effort != "none"
            and request.max_output_tokens > 2048
        ):
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": min(16000, request.max_output_tokens - 1024),
            }
        response = self.client.messages.create(**kwargs)
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        usage = {
            "input_tokens": getattr(response.usage, "input_tokens", None),
            "output_tokens": getattr(response.usage, "output_tokens", None),
        }
        return ModelResponse(text, usage, getattr(response, "stop_reason", None))
