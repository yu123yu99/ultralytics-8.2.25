from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Dict, List, Optional


class DetectionRecorderWriteMixin:
    def record_detection(
        self,
        results: Any,
        source_type: str = "image",
        source_path: Optional[str] = None,
        model_path: Optional[str] = None,
        model_name: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        processing_time: Optional[float] = None,
        fps: Optional[float] = None,
        device: str = "cpu",
    ) -> int | list[int] | None:
        result_list = results if isinstance(results, list) else [results]
        conn = self._get_connection()
        cursor = conn.cursor()
        detection_ids: list[int] = []
        all_detection_data: list[dict[str, Any]] = []

        try:
            for result in result_list:
                if result is None:
                    continue

                timestamp = datetime.now().isoformat()
                detection_data_list = self._extract_detection_data(result)
                total_detections = len(detection_data_list)
                all_detection_data.extend(detection_data_list)

                image_path = getattr(result, "path", None)
                if image_path is None:
                    image_path = getattr(result, "save_dir", None)

                cursor.execute(
                    """
                    INSERT INTO detections (
                        timestamp, source_type, source_path, image_path,
                        model_path, model_name, conf_threshold, iou_threshold,
                        total_detections, detection_data, processing_time, fps, device
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        source_type,
                        source_path,
                        str(image_path) if image_path is not None else None,
                        model_path,
                        model_name,
                        conf_threshold,
                        iou_threshold,
                        total_detections,
                        json.dumps(detection_data_list, ensure_ascii=False),
                        processing_time,
                        fps,
                        device,
                    ),
                )
                detection_id = int(cursor.lastrowid)

                for det in detection_data_list:
                    cursor.execute(
                        """
                        INSERT INTO detection_details (
                            detection_id, class_id, class_name, confidence,
                            bbox_x, bbox_y, bbox_w, bbox_h, area
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            detection_id,
                            det["class_id"],
                            det["class_name"],
                            det["confidence"],
                            det["bbox"][0],
                            det["bbox"][1],
                            det["bbox"][2],
                            det["bbox"][3],
                            det["area"],
                        ),
                    )

                detection_ids.append(detection_id)

            conn.commit()
        finally:
            self._return_connection(conn)

        if detection_ids:
            self._update_daily_stats(len(all_detection_data), all_detection_data)
            self.logger.debug("Recorded %s detection result(s)", len(detection_ids))
            return detection_ids[0] if len(detection_ids) == 1 else detection_ids
        return None

    def _extract_detection_data(self, result: Any) -> list[dict[str, Any]]:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        detections: list[dict[str, Any]] = []
        for index in range(len(boxes)):
            box = boxes[index]
            cls_id = self._scalar_value(getattr(box, "cls", -1), default=-1, cast=int)
            conf = self._scalar_value(getattr(box, "conf", 0.0), default=0.0, cast=float)
            names = getattr(result, "names", {}) or {}
            class_name = names.get(cls_id, f"class_{cls_id}") if isinstance(names, dict) else "unknown"
            bbox_x, bbox_y, bbox_w, bbox_h = self._box_xywh(box)
            area = bbox_w * bbox_h
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": conf,
                    "bbox": [bbox_x, bbox_y, bbox_w, bbox_h],
                    "area": area,
                }
            )
        return detections

    @staticmethod
    def _scalar_value(value: Any, *, default: Any, cast):
        try:
            if hasattr(value, "__getitem__"):
                value = value[0]
            if hasattr(value, "item"):
                value = value.item()
            return cast(value)
        except Exception:
            return default

    @staticmethod
    def _array_values(value: Any) -> list[float]:
        if hasattr(value, "__getitem__"):
            value = value[0]
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        if hasattr(value, "tolist"):
            value = value.tolist()
        return [float(item) for item in value]

    def _box_xywh(self, box: Any) -> tuple[float, float, float, float]:
        if hasattr(box, "xyxy"):
            values = self._array_values(box.xyxy)
            if len(values) >= 4:
                x1, y1, x2, y2 = values[:4]
                return float(x1), float(y1), float(x2 - x1), float(y2 - y1)
        if hasattr(box, "xywh"):
            values = self._array_values(box.xywh)
            if len(values) >= 4:
                cx, cy, width, height = values[:4]
                return float(cx - width / 2), float(cy - height / 2), float(width), float(height)
        return 0.0, 0.0, 0.0, 0.0

    def _update_daily_stats(self, num_detections: int, detection_data: List[Dict[str, Any]]):
        today = date.today().isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                SELECT total_detections, total_images FROM detection_stats
                WHERE stat_date = ?
                """,
                (today,),
            )
            row = cursor.fetchone()
            if row:
                cursor.execute(
                    """
                    UPDATE detection_stats
                    SET total_detections = ?, total_images = ?
                    WHERE stat_date = ?
                    """,
                    (row[0] + num_detections, row[1] + 1, today),
                )
            else:
                confidences = [float(item.get("confidence", 0.0)) for item in detection_data]
                avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
                cursor.execute(
                    """
                    INSERT INTO detection_stats
                    (stat_date, total_detections, total_images, avg_confidence)
                    VALUES (?, ?, ?, ?)
                    """,
                    (today, num_detections, 1, avg_conf),
                )
            conn.commit()
        except Exception as exc:
            self.logger.warning("Failed to update daily detection stats: %s", exc)
        finally:
            self._return_connection(conn)


__all__ = ["DetectionRecorderWriteMixin"]
