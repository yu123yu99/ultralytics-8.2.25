#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报警阈值覆盖层 (AlertOverlay)

当检测到的目标数量超过用户设定的阈值时，
在视频卡片边框上显示红色闪烁报警，并推送 Toast 和日志消息。
"""
from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore    import QTimer, QObject, Signal

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.utils.common.path             import get_path_helper

logger = logging.getLogger(__name__)


class AlertOverlay(QObject):
    """
    目标数量超阈值报警控制器。

    Args:
        video_card:  VideoCard 控件，用于应用红色边框样式。
        log_card:    LogCard 控件，用于追加报警日志。
        threshold:   目标数量触发阈值（默认 10）。
    """

    alert_triggered = Signal(int)   # 发射时携带当前目标数

    def __init__(self, video_card, log_card, threshold: int | None = None,
                 auto_screenshot: bool = True) -> None:
        super().__init__()
        self._video_card     = video_card
        self._log_card       = log_card
        self.threshold       = (
            get_gui_int_default("alert_overlay.threshold")
            if threshold is None
            else int(threshold)
        )
        self.auto_screenshot = auto_screenshot
        self._active         = False
        self._blink_on       = False
        self._last_alert_ts  = 0.0   # 防止连续报警刚截图
        self._screenshot_cooldown_sec = get_gui_int_default(
            "alert_overlay.screenshot_cooldown_sec"
        )
        self._alert_toast_duration_ms = get_gui_int_default(
            "alert_overlay.toast_duration_ms"
        )

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(get_gui_int_default("alert_overlay.blink_interval_ms"))
        self._blink_timer.timeout.connect(self._blink_step)
        self._apply_border(False)

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def set_threshold(self, value: int) -> None:
        """更新报警阈值。"""
        self.threshold = max(1, int(value))

    def check(self, stats: dict) -> None:
        """
        接收 stats_updated 信号字典，检查是否触发报警。

        Args:
            stats: {"count": int, "fps": float, ...}
        """
        count = int(stats.get("count", 0))
        if count >= self.threshold:
            if not self._active:
                self._trigger(count)
        else:
            if self._active:
                self._clear()

    # ------------------------------------------------------------------
    # 内部逻辑
    # ------------------------------------------------------------------

    def _trigger(self, count: int) -> None:
        import time
        now = time.time()
        self._active   = True
        self._blink_on = True
        self._blink_timer.start()
        self._apply_border(True)
        ToastNotification.show_message(
            f"⚠ 目标数超阈値！检测到 {count} 个目标（阈値: {self.threshold}）",
            level="ERROR", duration_ms=self._alert_toast_duration_ms,
        )
        self._log_card.append(
            f"[报警] 目标数 {count} ≥ 阈値 {self.threshold}，已触发报警", "ERROR"
        )
        self.alert_triggered.emit(count)
        logger.warning("AlertOverlay: 目标数 %d 超过阈値 %d", count, self.threshold)

        # 自动截图（限制 5 秒内不重复报警截图）
        if self.auto_screenshot and (now - self._last_alert_ts) > self._screenshot_cooldown_sec:
            self._last_alert_ts = now
            self._save_alert_screenshot(count)

    def _clear(self) -> None:
        self._active = False
        self._blink_timer.stop()
        self._apply_border(False)

    def _blink_step(self) -> None:
        """交替切换边框颜色实现闪烁。"""
        self._blink_on = not self._blink_on
        self._apply_border(self._blink_on)

    def _apply_border(self, red: bool) -> None:
        """为 VideoCard 应用/清除红色边框。"""
        self._video_card.setProperty("alert", "active" if red else "normal")
        style = self._video_card.style()
        style.unpolish(self._video_card)
        style.polish(self._video_card)
        self._video_card.update()

    def _save_alert_screenshot(self, count: int) -> None:
        """保存当前视频帧到 screenshots/alerts/ 目录。"""
        try:
            pix = self._video_card.current_pixmap()
            if pix is None or pix.isNull():
                return
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = get_path_helper().get_webcam_screenshot_dir(create=True).parent / "alerts"
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"alert_{ts}_cnt{count}.png"
            if pix.save(str(path)):
                self._log_card.append(f"[报警截图] 已保存: {path.name}", "WARN")
                logger.info("AlertOverlay: 报警截图 → %s", path)
        except Exception as exc:
            logger.debug("AlertOverlay: 截图失败 — %s", exc)
