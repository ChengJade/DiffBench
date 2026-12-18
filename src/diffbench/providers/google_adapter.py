"""Google GenerateContent adapter (optional dependency)."""

from __future__ import annotations

from ..config import RuntimeModel
from ..schemas import ModelResponse
from .base import ModelRequest


class GoogleAdapter:
    def __init__(self, runtime: RuntimeModel, timeout: float = 600.0):
        try:
            from google import genai
        except ImportError as error:
            raise RuntimeError(
                "Install DiffBench with the 'google' extra to use this provider"
            ) from error
        self.runtime = runtime
        self.client = genai.Client(api_key=runtime.api_key)

    def complete(self, request: ModelRequest) -> ModelResponse:
        from google.genai import types

        parts = [
            types.Part.from_bytes(data=image.data, mime_type=image.mime_type)
            for image in request.images
        ]
        parts.append(types.Part.from_text(text=request.prompt))
        config = types.GenerateContentConfig(
            system_instruction=request.system or None,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json",
        )
        response = self.client.models.generate_content(
            model=self.runtime.profile.api_model,
            contents=[types.Content(role="user", parts=parts)],
            config=config,
        )
        usage_metadata = getattr(response, "usage_metadata", None)
        usage = {
            "input_tokens": getattr(usage_metadata, "prompt_token_count", None),
            "output_tokens": getattr(usage_metadata, "candidates_token_count", None),
            "total_tokens": getattr(usage_metadata, "total_token_count", None),
        }
        finish = None
        if getattr(response, "candidates", None):
            finish = str(getattr(response.candidates[0], "finish_reason", "")) or None
        return ModelResponse(response.text or "", usage, finish)
