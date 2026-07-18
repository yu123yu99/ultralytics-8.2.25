"""Background image inference for the ensemble dialog."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


_CLASS_COLORS = (
    (62, 207, 142),
    (239, 167, 55),
    (235, 99, 122),
    (91, 156, 235),
    (201, 125, 230),
    (60, 194, 212),
)


def _default_predictor_factory(
    model_paths: Sequence[str], *, fusion_method: str
) -> Any:
    from yolov8.core.ensemble_predictor import EnsembleHybridPredictor

    return EnsembleHybridPredictor(model_paths, fusion_method=fusion_method)


def _render_detections(image: Any, detections: Sequence[dict[str, Any]]) -> None:
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox"])
        class_id = int(detection["cls"])
        confidence = float(detection["conf"])
        color = _CLASS_COLORS[class_id % len(_CLASS_COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"C{class_id} {confidence:.2f}",
            (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


class EnsembleInferenceThread(QThread):
    result_ready = Signal(object, object)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_paths: Sequence[str],
        image_path: str,
        iou: float,
        conf: float,
        fusion_method: str,
        parent: Any = None,
        *,
        predictor_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_paths = tuple(model_paths)
        self.image_path = str(image_path)
        self.iou = float(iou)
        self.conf = float(conf)
        self.fusion_method = str(fusion_method)
        self._predictor_factory = predictor_factory or _default_predictor_factory

    def run(self) -> None:
        predictor: Any | None = None
        try:
            image = cv2.imread(self.image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取所选图像")
            if self.isInterruptionRequested():
                return

            predictor = self._predictor_factory(
                self.model_paths,
                fusion_method=self.fusion_method,
            )
            results = predictor.predict_hybrid(
                image,
                conf=self.conf,
                iou_threshold=self.iou,
                fusion_method=self.fusion_method,
            )
            if self.isInterruptionRequested():
                return

            _render_detections(image, results)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width, channels = image_rgb.shape
            qimage = QImage(
                image_rgb.data,
                width,
                height,
                width * channels,
                QImage.Format.Format_RGB888,
            ).copy()
            self.result_ready.emit(qimage, list(results))
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if predictor is not None:
                try:
                    predictor.shutdown()
                except Exception as exc:
                    self.error_occurred.emit(f"释放集成模型失败: {exc}")


__all__ = ["EnsembleInferenceThread"]
