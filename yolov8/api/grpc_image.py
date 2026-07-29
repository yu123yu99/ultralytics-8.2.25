"""Isolated image decoding for the gRPC inference service."""

from __future__ import annotations

import io
import sys
from typing import Any, Callable

from PIL import Image


def resolve_pillow_open() -> Callable[..., Image.Image]:
    """Return Pillow's original opener when Ultralytics installed its lazy HEIF wrapper."""
    opener = Image.open
    patches = sys.modules.get("ultralytics.utils.patches")
    if patches is None:
        return opener

    patched_opener = getattr(patches, "image_open", None)
    original_opener = getattr(patches, "_image_open", None)
    if opener is patched_opener and callable(original_opener):
        return original_opener
    return opener


def decode_image_payload(
    image_data: Any,
    *,
    max_image_bytes: int,
    max_image_pixels: int,
) -> Image.Image:
    """Decode one bounded image without triggering dependency installation side effects."""
    if not isinstance(image_data, (bytes, bytearray, memoryview)):
        raise TypeError("image payload must be bytes")
    payload = bytes(image_data)
    if not payload:
        raise ValueError("image payload must not be empty")
    if len(payload) > max_image_bytes:
        raise ValueError("image payload exceeds the configured size limit")

    image_open = resolve_pillow_open()
    with image_open(io.BytesIO(payload)) as opened:
        width, height = opened.size
        if width <= 0 or height <= 0 or width * height > max_image_pixels:
            raise ValueError("image dimensions exceed the configured pixel limit")
        opened.load()
        return opened.convert("RGB")


__all__ = ["decode_image_payload", "resolve_pillow_open"]
