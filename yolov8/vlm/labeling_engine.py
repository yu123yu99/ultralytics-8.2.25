"""VLM-assisted image labeling."""

from __future__ import annotations

import logging
import math
from typing import Any

from yolov8.vlm.vlm_router import VLMRouter
from yolov8.vlm.vlm_schema import VLMBackend, VLMRequest

logger = logging.getLogger(__name__)


class VLMLabelingError(RuntimeError):
    """Raised when the selected VLM backend cannot label an image."""


class LabelingEngine:
    """Generate reviewable YOLO-format labels from a VLM response."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.router = VLMRouter(cfg)

    def label_image(
        self,
        image_path: str,
        *,
        prompt: str | None = None,
        backend: str | VLMBackend | None = None,
    ) -> list[dict[str, Any]]:
        """Label one image and return normalized YOLO ``cx, cy, w, h`` boxes."""
        request = VLMRequest(
            prompt=self._resolve_prompt(prompt),
            image_path=str(image_path),
            backend=self._resolve_backend(backend),
        )
        response = self.router.query(request)
        if not response.success:
            message = str(response.error_message or "VLM backend returned no result")
            logger.warning("VLM auto-labeling failed: %s", message)
            raise VLMLabelingError(message)
        return self._parse_vlm_response(response.raw_text)

    def _resolve_prompt(self, prompt: str | None) -> str:
        value = prompt
        if value is None:
            value = self.cfg.get("vlm.label_prompt", None)
        normalized = str(value or "").strip()
        if not normalized:
            raise ValueError("vlm.label_prompt must be configured")
        return normalized

    @staticmethod
    def _resolve_backend(
        backend: str | VLMBackend | None,
    ) -> VLMBackend | None:
        if backend is None or isinstance(backend, VLMBackend):
            return backend
        return VLMBackend(str(backend).strip().lower())

    @staticmethod
    def _parse_vlm_response(raw_text: str) -> list[dict[str, Any]]:
        """Parse ``class|confidence|x1|y1|x2|y2`` into YOLO boxes."""
        if not isinstance(raw_text, str):
            return []

        annotations: list[dict[str, Any]] = []
        for line in raw_text.splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) != 6 or not parts[0]:
                continue
            try:
                confidence = float(parts[1])
                x1, y1, x2, y2 = (float(value) for value in parts[2:])
            except (TypeError, ValueError):
                continue
            values = (confidence, x1, y1, x2, y2)
            if not all(math.isfinite(value) for value in values):
                continue
            if not 0.0 <= confidence <= 1.0:
                continue
            if not all(0.0 <= value <= 1.0 for value in (x1, y1, x2, y2)):
                continue
            if x1 >= x2 or y1 >= y2:
                continue

            annotations.append(
                {
                    "class_name": parts[0],
                    "confidence": confidence,
                    "bbox_norm": [
                        (x1 + x2) / 2.0,
                        (y1 + y2) / 2.0,
                        x2 - x1,
                        y2 - y1,
                    ],
                }
            )
        return annotations


__all__ = ["LabelingEngine", "VLMLabelingError"]
