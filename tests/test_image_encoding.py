from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from diffbench.image_encoding import encode_image


def test_same_dimensions_when_reencoding(tmp_path: Path) -> None:
    path = tmp_path / "large.png"
    image = Image.effect_noise((128, 96), 100).convert("RGB")
    image.save(path, format="PNG")
    encoded = encode_image(path, max_bytes=8_000)
    with Image.open(io.BytesIO(encoded.data)) as decoded:
        assert decoded.size == (128, 96)
    assert (encoded.width, encoded.height) == (128, 96)
