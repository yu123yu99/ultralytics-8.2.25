"""Compatibility wrapper around the unified inference engine."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from yolov8.core.inference.inference_engine import InferenceEngine as UnifiedInferenceEngine
from yolov8.core.interfaces.base_model import BaseModel
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path

logger = logging.getLogger(__name__)


class InferenceEngine(BaseModel):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self._engine = UnifiedInferenceEngine(cfg)

    @property
    def model(self):
        return self._engine.model

    def load(self, path: Optional[str] = None) -> None:
        self._engine.load(path)

    def predict(self, image: np.ndarray = None, **kwargs) -> List[Dict]:
        source = image if image is not None else kwargs.pop("source", None)
        result = self._engine.predict(source=source, **kwargs)

        detections = []
        for box in getattr(result, "detections", []):
            detections.append(
                {
                    "class_id": int(box.class_id),
                    "class_name": box.class_name,
                    "confidence": round(float(box.confidence), 4),
                    "bbox": [
                        round(float(box.x1), 2),
                        round(float(box.y1), 2),
                        round(float(box.x2), 2),
                        round(float(box.y2), 2),
                    ],
                }
            )
        return detections

    def run(self, source: Optional[str] = None) -> None:
        from yolov8.core.predict import main as predict_main

        predict_kwargs = {}
        if source:
            predict_kwargs["source"] = source

        model_path = get_inference_model_path(self.cfg)
        inference_params = build_inference_params(self.cfg)

        if model_path:
            predict_kwargs["model"] = model_path
        if inference_params["conf"] is not None:
            predict_kwargs["conf"] = inference_params["conf"]
        if inference_params["iou"] is not None:
            predict_kwargs["iou"] = inference_params["iou"]

        predict_main(**predict_kwargs)

    def run_demo(self) -> None:
        logger.info("InferenceEngine demo mode now delegates to the real prediction pipeline.")
        self.run(source=self.cfg.get("inference.source"))
