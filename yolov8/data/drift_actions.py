"""Alert and retraining actions for verified distribution drift results."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from yolov8.data.drift_config import DriftSettings
from yolov8.data.drift_evidence import DriftComparison
from yolov8.data.drift_store import DriftStore


logger = logging.getLogger(__name__)
_LEVEL_RANK = {"unknown": 0, "normal": 1, "moderate": 2, "severe": 3}


class DriftActionDispatcher:
    """Dispatch actions only when comparison evidence is conclusive."""

    def __init__(self, settings: DriftSettings, store: DriftStore) -> None:
        self.settings = settings
        self.store = store

    @staticmethod
    def _reaches(level: str, minimum: str) -> bool:
        return _LEVEL_RANK.get(level, 0) >= _LEVEL_RANK.get(minimum, 0)

    def _publish_alert(self, comparison: DriftComparison) -> dict[str, Any]:
        if not self.settings.alert_enabled:
            return {"status": "disabled", "published": False}
        if comparison.status != "ok" or not self._reaches(
            comparison.level, self.settings.alert_min_level
        ):
            return {"status": "not_required", "published": False}

        payload = {
            "action": "DATA_DRIFT_DETECTED",
            "status": comparison.level,
            "message": comparison.assessment,
            "comparison_id": comparison.comparison_id,
            "source": comparison.source.directory,
            "target": comparison.target.directory,
            "metric": comparison.primary_metric,
            "metric_value": comparison.primary_value,
            "warning_threshold": comparison.calibration.warning_threshold,
            "severe_threshold": comparison.calibration.severe_threshold,
            "source_coverage": comparison.source.coverage,
            "target_coverage": comparison.target.coverage,
            "report_path": comparison.report_path,
        }
        try:
            from yolov8.utils.common.event_bus import event_bus

            event_bus.publish(
                self.settings.alert_topic,
                payload,
                sender="DriftTracker",
            )
            return {
                "status": "published",
                "published": True,
                "topic": self.settings.alert_topic,
            }
        except Exception as exc:
            logger.error("发布数据漂移告警失败: %s", exc, exc_info=True)
            return {
                "status": "failed",
                "published": False,
                "error": str(exc),
            }

    def _request_retrain(self, comparison: DriftComparison) -> dict[str, Any]:
        if not self.settings.retrain_enabled:
            return {"status": "disabled", "requested": False}
        if comparison.status != "ok" or not self._reaches(
            comparison.level, self.settings.retrain_min_level
        ):
            return {"status": "not_required", "requested": False}

        data_config = self.settings.retrain_data_config
        if not data_config:
            return {
                "status": "not_configured",
                "requested": False,
                "reason": "data.drift.retrain.data_config 为空",
            }
        data_path = Path(data_config).expanduser()
        if not data_path.is_file():
            return {
                "status": "invalid_data_config",
                "requested": False,
                "reason": f"重训数据配置不存在: {data_path}",
            }

        reason = (
            f"data_drift({comparison.primary_metric}={comparison.primary_value:.6f})"
        )
        try:
            from yolov8.core.autonomous_mlops import AutonomousMLOps

            mlops = AutonomousMLOps.existing_instance()
            if mlops is not None:
                task = mlops.submit_data_drift_task(
                    reason=reason,
                    data_config=str(data_path.resolve()),
                )
                if task is None:
                    return {
                        "status": "blocked",
                        "requested": False,
                        "reason": "自治 MLOps 拒绝了重训请求",
                    }
                return {
                    "status": "queued",
                    "requested": True,
                    "task_id": task.task_id,
                }
        except Exception as exc:
            logger.warning("直接提交漂移重训任务失败，将写入持久化请求: %s", exc)

        request = {
            "schema_version": 1,
            "request_id": comparison.comparison_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "pending",
            "reason": reason,
            "data_config": str(data_path.resolve()),
            "source": comparison.source.directory,
            "target": comparison.target.directory,
            "metric": comparison.primary_metric,
            "metric_value": comparison.primary_value,
            "report_path": comparison.report_path,
        }
        try:
            ticket_path, created = self.store.queue_retrain(request)
            return {
                "status": "pending" if created else "pending_existing",
                "requested": created,
                "ticket_file": str(ticket_path),
            }
        except Exception as exc:
            logger.error("持久化漂移重训请求失败: %s", exc, exc_info=True)
            return {
                "status": "failed",
                "requested": False,
                "error": str(exc),
            }

    def dispatch(self, comparison: DriftComparison) -> dict[str, dict[str, Any]]:
        return {
            "alert": self._publish_alert(comparison),
            "retrain": self._request_retrain(comparison),
        }


__all__ = ["DriftActionDispatcher"]
