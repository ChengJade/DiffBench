"""Image encoding without resize, crop, or tiling."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


class PayloadTooLargeError(RuntimeError):
    pass


@dataclass(frozen=True)
class EncodedImage:
    data: bytes
    mime_type: str
    width: int
    height: int
    original_bytes: int

    @property
    def base64_data(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.base64_data}"


_FORMAT_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


def _verify_dimensions(data: bytes, expected: tuple[int, int]) -> None:
    with Image.open(io.BytesIO(data)) as decoded:
        if decoded.size != expected:
            raise RuntimeError("Image encoding changed pixel dimensions")


def _flatten_for_lossy(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def encode_image(path: Path, max_bytes: int = 2_000_000) -> EncodedImage:
    original = path.read_bytes()
    with Image.open(io.BytesIO(original)) as opened:
        opened.load()
        image = opened.copy()
        size = image.size
        source_format = (opened.format or "PNG").upper()
    if len(original) <= max_bytes and source_format in _FORMAT_MIME:
        return EncodedImage(
            original, _FORMAT_MIME[source_format], size[0], size[1], len(original)
        )

    candidates: list[tuple[int, bytes, str]] = []
    lossy = _flatten_for_lossy(image)
    for quality in (95, 90, 85, 80, 70, 60, 50, 40, 30):
        buffer = io.BytesIO()
        lossy.save(buffer, format="JPEG", quality=quality, optimize=True)
        data = buffer.getvalue()
        if len(data) <= max_bytes:
            candidates.append((len(data), data, "image/jpeg"))
            break
    for quality in (95, 85, 75, 65, 55, 50):
        buffer = io.BytesIO()
        image.save(buffer, format="WEBP", quality=quality, method=6)
        data = buffer.getvalue()
        if len(data) <= max_bytes:
            candidates.append((len(data), data, "image/webp"))
            break
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    data = buffer.getvalue()
    if len(data) <= max_bytes:
        candidates.append((len(data), data, "image/png"))

    if not candidates:
        raise PayloadTooLargeError(
            f"Image cannot fit within {max_bytes} bytes without resizing: {path.name}"
        )
    _, selected, mime_type = min(candidates, key=lambda item: item[0])
    _verify_dimensions(selected, size)
    return EncodedImage(selected, mime_type, size[0], size[1], len(original))
