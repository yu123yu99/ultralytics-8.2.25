from __future__ import annotations

# All interpolated SQL fragments in this module are assembled from fixed predicates;
# caller-provided values are always passed separately as SQLite parameters.
# ruff: noqa: S608

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


class DetectionRecorderQueryMixin:
    def query_detections(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        source_type: Optional[str] = None,
        class_name: Optional[str] = None,
        min_confidence: Optional[float] = None,
        model_name: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        conn.row_factory = self._row_factory()
        cursor = conn.cursor()

        conditions: list[str] = []
        params: list[Any] = []

        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time)
        if source_type:
            conditions.append("source_type = ?")
            params.append(source_type)
        if model_name:
            conditions.append("model_name = ?")
            params.append(model_name)

        join_details = class_name is not None or min_confidence is not None
        if join_details:
            conditions.append("detection_details.detection_id = detections.id")
            if class_name:
                conditions.append("detection_details.class_name = ?")
                params.append(class_name)
            if min_confidence is not None:
                conditions.append("detection_details.confidence >= ?")
                params.append(min_confidence)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        if join_details:
            query = f"""
                SELECT DISTINCT detections.* FROM detections
                INNER JOIN detection_details ON detection_details.detection_id = detections.id
                {where_clause}
                ORDER BY detections.timestamp DESC
            """
        else:
            query = f"""
                SELECT * FROM detections
                {where_clause}
                ORDER BY timestamp DESC
            """

        if limit:
            query += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])

        try:
            cursor.execute(query, params)
            rows = cursor.fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                record = dict(row)
                if record.get("detection_data"):
                    record["detection_data"] = json.loads(record["detection_data"])
                results.append(record)
            return results
        finally:
            self._return_connection(conn)

    def get_detection_details(self, detection_id: int) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        conn.row_factory = self._row_factory()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                SELECT * FROM detection_details
                WHERE detection_id = ?
                ORDER BY confidence DESC
                """,
                (detection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            self._return_connection(conn)

    def get_statistics(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Dict[str, Any]:
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            time_condition = ""
            params: list[Any] = []
            if start_time:
                time_condition += " AND timestamp >= ?"
                params.append(start_time)
            if end_time:
                time_condition += " AND timestamp <= ?"
                params.append(end_time)

            cursor.execute(
                f"SELECT COUNT(*) FROM detections WHERE 1=1 {time_condition}",
                params,
            )
            total_detections = cursor.fetchone()[0]

            cursor.execute(
                f"SELECT SUM(total_detections) FROM detections WHERE 1=1 {time_condition}",
                params,
            )
            total_boxes = cursor.fetchone()[0] or 0

            cursor.execute(
                f"""
                SELECT class_name, COUNT(*) as count, AVG(confidence) as avg_conf
                FROM detection_details
                INNER JOIN detections ON detection_details.detection_id = detections.id
                WHERE 1=1 {time_condition}
                GROUP BY class_name
                ORDER BY count DESC
                """,
                params,
            )
            class_stats = {
                row[0]: {"count": row[1], "avg_confidence": row[2]}
                for row in cursor.fetchall()
            }

            cursor.execute(
                f"""
                SELECT source_type, COUNT(*) as count
                FROM detections
                WHERE 1=1 {time_condition}
                GROUP BY source_type
                """,
                params,
            )
            source_stats = {row[0]: row[1] for row in cursor.fetchall()}

            cursor.execute(
                f"""
                SELECT AVG(processing_time), AVG(fps)
                FROM detections
                WHERE 1=1 {time_condition} AND processing_time IS NOT NULL
                """,
                params,
            )
            avg_time_row = cursor.fetchone()
            avg_processing_time = avg_time_row[0] if avg_time_row and avg_time_row[0] else None
            avg_fps = avg_time_row[1] if avg_time_row and avg_time_row[1] else None

            cursor.execute(
                """
                SELECT stat_date, total_detections, total_images, avg_confidence
                FROM detection_stats
                ORDER BY stat_date DESC
                LIMIT 30
                """
            )
            daily_stats = [
                {
                    "date": row[0],
                    "total_detections": row[1],
                    "total_images": row[2],
                    "avg_confidence": row[3],
                }
                for row in cursor.fetchall()
            ]

            return {
                "total_detections": total_detections,
                "total_boxes": total_boxes,
                "class_statistics": class_stats,
                "source_statistics": source_stats,
                "avg_processing_time": avg_processing_time,
                "avg_fps": avg_fps,
                "daily_statistics": daily_stats,
            }
        finally:
            self._return_connection(conn)

    def get_database_statistics(self) -> Dict[str, Any]:
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            stats: dict[str, Any] = {}

            cursor.execute("SELECT COUNT(*) FROM detections")
            stats["total_detections"] = cursor.fetchone()[0]

            cursor.execute("SELECT SUM(total_detections) FROM detections")
            stats["total_boxes"] = cursor.fetchone()[0] or 0

            db_path = Path(self.db_path)
            if db_path.exists():
                stats["database_size_mb"] = round(db_path.stat().st_size / (1024 * 1024), 2)

            cursor.execute(
                """
                SELECT source_type, COUNT(*) as count
                FROM detections
                GROUP BY source_type
                """
            )
            stats["by_source_type"] = {row[0]: row[1] for row in cursor.fetchall()}

            cursor.execute(
                """
                SELECT model_name, COUNT(*) as count
                FROM detections
                WHERE model_name IS NOT NULL
                GROUP BY model_name
                """
            )
            stats["by_model"] = {row[0]: row[1] for row in cursor.fetchall()}

            week_ago = (datetime.now() - timedelta(days=7)).isoformat()
            cursor.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= ?", (week_ago,))
            stats["last_7_days"] = cursor.fetchone()[0]
            return stats
        finally:
            self._return_connection(conn)

    @staticmethod
    def _row_factory():
        import sqlite3

        return sqlite3.Row


__all__ = ["DetectionRecorderQueryMixin"]
