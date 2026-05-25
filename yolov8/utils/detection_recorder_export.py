from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

try:
    from yolov8.utils.common.error_management import handle_file_errors
except ImportError:

    def handle_file_errors(func):
        return func


class DetectionRecorderExportMixin:
    @handle_file_errors
    def export_to_json(
        self,
        output_path: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        **query_kwargs,
    ) -> bool:
        try:
            records = self.query_detections(start_time=start_time, end_time=end_time, **query_kwargs)
            for record in records:
                record["details"] = self.get_detection_details(record["id"])

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(records, file, ensure_ascii=False, indent=2, default=str)

            self.logger.info("Exported %s detection record(s) to %s", len(records), output_path)
            return True
        except Exception as exc:
            self.logger.error("Failed to export detection records as JSON: %s", exc)
            return False

    @handle_file_errors
    def export_to_csv(
        self,
        output_path: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        **query_kwargs,
    ) -> bool:
        try:
            records = self.query_detections(start_time=start_time, end_time=end_time, **query_kwargs)
            if not records:
                self.logger.warning("No detection records to export")
                return False

            csv_rows: list[dict] = []
            for record in records:
                details = self.get_detection_details(record["id"])
                if details:
                    for det in details:
                        csv_rows.append(self._csv_detail_row(record, det))
                else:
                    csv_rows.append(self._csv_empty_row(record))

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)

            self.logger.info("Exported %s detection row(s) to %s", len(csv_rows), output_path)
            return True
        except Exception as exc:
            self.logger.error("Failed to export detection records as CSV: %s", exc)
            return False

    @staticmethod
    def _csv_detail_row(record: dict, det: dict) -> dict:
        return {
            "timestamp": record["timestamp"],
            "source_type": record["source_type"],
            "source_path": record["source_path"] or "",
            "image_path": record["image_path"] or "",
            "model_name": record["model_name"] or "",
            "class_name": det["class_name"],
            "confidence": det["confidence"],
            "bbox_x": det["bbox_x"],
            "bbox_y": det["bbox_y"],
            "bbox_w": det["bbox_w"],
            "bbox_h": det["bbox_h"],
            "area": det["area"],
        }

    @staticmethod
    def _csv_empty_row(record: dict) -> dict:
        return {
            "timestamp": record["timestamp"],
            "source_type": record["source_type"],
            "source_path": record["source_path"] or "",
            "image_path": record["image_path"] or "",
            "model_name": record["model_name"] or "",
            "class_name": "",
            "confidence": 0.0,
            "bbox_x": 0.0,
            "bbox_y": 0.0,
            "bbox_w": 0.0,
            "bbox_h": 0.0,
            "area": 0.0,
        }

    def clear_old_records(self, days: int = 30) -> int:
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                DELETE FROM detection_details
                WHERE detection_id IN (
                    SELECT id FROM detections WHERE timestamp < ?
                )
                """,
                (cutoff_date,),
            )
            cursor.execute("DELETE FROM detections WHERE timestamp < ?", (cutoff_date,))
            deleted_count = cursor.rowcount
            conn.commit()
            self.logger.info("Cleared %s detection record(s) older than %s days", deleted_count, days)
            return deleted_count
        finally:
            self._return_connection(conn)


__all__ = ["DetectionRecorderExportMixin"]
