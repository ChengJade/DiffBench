"""Official and compatible OpenAI adapters."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from ..config import RuntimeModel
from ..schemas import ModelResponse
from .base import ModelRequest


def _usage(value: Any) -> dict[str, int | float | str | None]:
    if value is None:
        return {}
    fields = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
    )
    return {
        field: getattr(value, field)
        for field in fields
        if getattr(value, field, None) is not None
    }


class OpenAIAdapter:
    def __init__(self, runtime: RuntimeModel, timeout: float = 600.0):
        self.runtime = runtime
        kwargs: dict[str, Any] = {
            "api_key": runtime.api_key,
            "timeout": timeout,
            "max_retries": 0,
        }
        if runtime.base_url:
            kwargs["base_url"] = runtime.base_url
        self.client = OpenAI(**kwargs)

    def complete(self, request: ModelRequest) -> ModelResponse:
        if self.runtime.profile.protocol == "responses":
            return self._responses(request)
        if self.runtime.profile.protocol == "chat_completions":
            return self._chat(request)
        raise ValueError(f"Unsupported OpenAI protocol: {self.runtime.profile.protocol}")

    def _responses(self, request: ModelRequest) -> ModelResponse:
        user_content: list[dict[str, Any]] = [
            {"type": "input_image", "image_url": image.data_url}
            for image in request.images
        ]
        user_content.append({"type": "input_text", "text": request.prompt})
        input_items: list[dict[str, Any]] = []
        if request.system:
            input_items.append(
                {
                    "role": "developer",
                    "content": [{"type": "input_text", "text": request.system}],
                }
            )
        input_items.append({"role": "user", "content": user_content})
        kwargs: dict[str, Any] = {
            "model": self.runtime.profile.api_model,
            "input": input_items,
            "max_output_tokens": request.max_output_tokens,
        }
        if self.runtime.profile.reasoning_effort != "none":
            kwargs["reasoning"] = {"effort": self.runtime.profile.reasoning_effort}
        response = self.client.responses.create(**kwargs)
        finish = getattr(response, "status", None)
        incomplete = getattr(response, "incomplete_details", None)
        if incomplete is not None:
            finish = getattr(incomplete, "reason", None) or "incomplete"
        return ModelResponse(
            text=response.output_text or "",
            usage=_usage(getattr(response, "usage", None)),
            finish_reason=finish,
        )

    def _chat(self, request: ModelRequest) -> ModelResponse:
        user_content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image.data_url}}
            for image in request.images
        ]
        user_content.append({"type": "text", "text": request.prompt})
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": user_content})
        kwargs: dict[str, Any] = {
            "model": self.runtime.profile.api_model,
            "messages": messages,
            "max_tokens": request.max_output_tokens,
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if self.runtime.profile.reasoning_effort != "none":
            kwargs["reasoning_effort"] = self.runtime.profile.reasoning_effort
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        if isinstance(content, list):
            content = "".join(
                str(getattr(item, "text", "")) for item in content
            )
        return ModelResponse(
            text=str(content),
            usage=_usage(getattr(response, "usage", None)),
            finish_reason=getattr(choice, "finish_reason", None),
        )
