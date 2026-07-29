#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视觉黑匣子 (Vision Blackbox)
内存级环形缓冲区录影系统，支持异常回溯。
"""

from collections import deque
import cv2
import time
import logging
import numpy as np
from pathlib import Path
from typing import Any, Optional
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)


class VisionBlackbox:
    """全时段录影与回溯引擎"""

    _MISSING = object()

    def __init__(
        self,
        capacity: Optional[int] = None,
        output_dir: Optional[str] = None,
        max_files: Optional[int] = None,
        max_size_mb: Optional[float] = None,
        logger_override: Optional[logging.Logger] = None,
        cfg: Any = None,
    ):
        self.logger = logger_override or logger
        from yolov8.utils.common.env_config import get_config_manager

        self.cfg = cfg or get_config_manager()

        config_capacity = int(self._cfg_get("blackbox.capacity", 600))
        config_output_dir = str(
            self._cfg_get("blackbox.output_dir", "blackbox_records")
        )
        config_max_files = int(self._cfg_get("blackbox.max_files", 50))
        config_max_size_mb = float(self._cfg_get("blackbox.max_size_mb", 500.0))

        capacity_val = capacity if capacity is not None else config_capacity
        self.buffer = deque(
            maxlen=capacity_val
        )  # 约 20-30 秒视频 (存储的是 JPEG 字节流)
        self.output_dir = Path(
            output_dir if output_dir is not None else config_output_dir
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_files = max_files if max_files is not None else config_max_files
        self.max_size_mb = (
            max_size_mb if max_size_mb is not None else config_max_size_mb
        )
        # 懒加载 VLM 避免初始化负担
        self._vlm = None
        self.logger.info(
            "[VisionBlackbox] Shield active, dynamic compression on: capacity=%s, max_files=%s, max_size_mb=%s",
            capacity_val,
            self.max_files,
            self.max_size_mb,
        )

    def _cfg_get(self, key: str, default: Any) -> Any:
        if not self.cfg:
            return default
        legacy_key = f"vision.{key}" if key.startswith("blackbox.") else key
        for candidate in (key, legacy_key):
            try:
                value = self.cfg.get(candidate, self._MISSING)
            except Exception as exc:
                self.logger.debug("Vision blackbox config lookup failed for %s: %s", candidate, exc)
                continue
            if value not in (self._MISSING, None, ""):
                return value
        return default

    def _cfg_bool(self, key: str, default: bool) -> bool:
        value = self._cfg_get(key, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _vlm_report_config(self) -> Optional[dict]:
        if not self._cfg_bool("blackbox.vlm_report.enabled", True):
            return None
        return {
            "backend": str(self._cfg_get("blackbox.vlm_report.backend", "mock")),
            "timeout_sec": float(self._cfg_get("blackbox.vlm_report.timeout_sec", 5.0)),
        }

    def record_frame(self, frame: np.ndarray):
        """压入实时帧 (实时 JPEG 压缩以节省 90% 内存)"""
        try:
            jpeg_quality = int(self._cfg_get("blackbox.jpeg_quality", 80))
            # 压缩质量设定, 兼顾清晰度与体积
            _, img_encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            )
            self.buffer.append(img_encoded.tobytes())
        except Exception as e:
            self.logger.debug(
                "Vision blackbox frame encode failed: %s", e, exc_info=True
            )

    def record_encoded_frame(self, jpeg_bytes: bytes):
        """P8: SharedBuffer 优化 - 直接接收已压缩的字节流，消除二次压缩开销"""
        self.buffer.append(jpeg_bytes)

    def trigger_save(self, reason: str = "manual"):
        """异步将当前缓冲区视频持久化至磁盘 (防止 UI 卡死)"""
        if not self.buffer:
            return None

        # 复制当前缓冲区快照
        snapshot = list(self.buffer)

        import threading

        t = threading.Thread(
            target=self._async_save_worker, args=(snapshot, reason), daemon=True
        )
        t.start()
        return "EXPORT_STARTED"

    def _async_save_worker(self, snapshot, reason):
        """后台存档作业"""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"blackbox_{reason}_{timestamp}.mp4"
            save_path = str(self.output_dir / filename)

            # 解码第一帧获取尺寸
            first_frame = cv2.imdecode(
                np.frombuffer(snapshot[0], np.uint8), cv2.IMREAD_COLOR
            )
            h, w = first_frame.shape[:2]

            fps = float(self._cfg_get("blackbox.fps", 20.0))

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

            self.logger.info(
                "[VisionBlackbox] Background exporting %s compressed frames",
                len(snapshot),
            )
            for frame_data in snapshot:
                f = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
                if f is not None:
                    out.write(f)
            out.release()

            # 处理 VLM 报告 (后台进行，不卡主线程)
            try:
                from yolov8.utils.ai.vlm_reasoning import create_vlm_reasoner

                report_config = self._vlm_report_config()
                if report_config:
                    vlm = create_vlm_reasoner(config=report_config)
                    # 使用最后一帧作为描述基准
                    report = vlm.reason_scene(first_frame)
                    report_path = self.output_dir / f"{filename}.report.txt"
                    with open(report_path, "w", encoding="utf-8") as f:
                        f.write(
                            f"--- 异常回溯报告 ({timestamp}) ---\n触发原因: {reason}\n结论: {report}"
                        )
            except Exception as _e:
                self.logger.debug(
                    "Vision blackbox VLM report generation failed: %s",
                    _e,
                    exc_info=True,
                )
            self.logger.info("[VisionBlackbox] Work completed: %s", save_path)
            self._clean_old_records()
        except Exception as e:
            self.logger.debug("Vision blackbox async save failed: %s", e, exc_info=True)

    def _clean_old_records(self):
        """清理过期的黑匣子记录 (保持在 max_files 和 max_size_mb 限制内)"""
        try:
            # 1. 查找所有的视频文件
            mp4_files = list(self.output_dir.glob("blackbox_*.mp4"))
            # 按修改时间从旧到新排序
            mp4_files.sort(key=lambda x: x.stat().st_mtime)

            # 2. 基于数量进行清理 (确保视频数不超过 max_files)
            while len(mp4_files) > self.max_files:
                oldest_mp4 = mp4_files.pop(0)
                self._delete_record_pair(oldest_mp4)

            # 3. 基于总容量进行清理
            while True:
                all_files = list(self.output_dir.glob("blackbox_*"))
                total_size_mb = sum(f.stat().st_size for f in all_files) / (1024 * 1024)
                if total_size_mb <= self.max_size_mb:
                    break

                # 如果超标了，再次获取最新的 mp4 列表并排序，删掉最旧的
                mp4_files = list(self.output_dir.glob("blackbox_*.mp4"))
                if not mp4_files:
                    # 如果没有 mp4 了，但还有其他文件（如 report.txt），也直接删除最旧的
                    all_files.sort(key=lambda x: x.stat().st_mtime)
                    try:
                        all_files[0].unlink()
                    except Exception:
                        break
                    continue

                mp4_files.sort(key=lambda x: x.stat().st_mtime)
                oldest_mp4 = mp4_files.pop(0)
                self._delete_record_pair(oldest_mp4)

        except Exception as e:
            self.logger.debug("Vision blackbox cleanup failed: %s", e, exc_info=True)
            event_bus.publish(
                "FILE_OP",
                {
                    "action": "BLACKBOX_ERROR",
                    "status": "failed",
                    "message": f"Blackbox: Cleanup failed: {e}",
                    "params": {"error": str(e)},
                },
                sender="VisionBlackbox",
            )

    def _delete_record_pair(self, mp4_path: Path):
        """安全地删除视频及其可能对应的报告文件"""
        try:
            if mp4_path.exists():
                mp4_path.unlink()
                self.logger.info(
                    "[VisionBlackbox] Deleted old video: %s", mp4_path.name
                )
                event_bus.publish(
                    "FILE_OP",
                    {
                        "action": "BLACKBOX_CLEANUP",
                        "status": "success",
                        "message": f"Blackbox: Deleted old video {mp4_path.name} to free disk space.",
                        "params": {"deleted_file": mp4_path.name, "type": "video"},
                    },
                    sender="VisionBlackbox",
                )

            # 尝试删除对应的 report.txt
            report_path = mp4_path.with_name(f"{mp4_path.name}.report.txt")
            if report_path.exists():
                report_path.unlink()
                self.logger.info(
                    "[VisionBlackbox] Deleted old report: %s", report_path.name
                )
                event_bus.publish(
                    "FILE_OP",
                    {
                        "action": "BLACKBOX_CLEANUP",
                        "status": "success",
                        "message": f"Blackbox: Deleted old report {report_path.name} to free disk space.",
                        "params": {"deleted_file": report_path.name, "type": "report"},
                    },
                    sender="VisionBlackbox",
                )
        except Exception as e:
            self.logger.debug(
                "Vision blackbox record delete failed: %s", e, exc_info=True
            )


def example_usage() -> VisionBlackbox:
    blackbox = VisionBlackbox()
    # 在推理循环中
    # blackbox.record_frame(annotated_frame)
    # 在发生异常或点击按钮时
    # blackbox.trigger_save("detection_jump")
    return blackbox
