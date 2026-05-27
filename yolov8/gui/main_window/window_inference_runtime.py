#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference runtime, media, and export actions for MainWindow."""

from __future__ import annotations

import logging
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from yolov8.utils.media_sources import is_image_source

if TYPE_CHECKING:
    from yolov8.gui.core.video_thread import VideoThread

logger = logging.getLogger(__name__)


def _window_attr(name: str):
    return getattr(import_module("yolov8.gui.main_window.window"), name)


def _on_start_requested(self, source: int | str) -> None:
        """创建并启动 VideoThread，同时重置导出缓冲和报警。"""
        if self._video_thread and self._video_thread.isRunning():
            return

        self._exporter.clear()

        thread = _window_attr('VideoThread')(None)
        thread.set_source(source)

        lm = self._layout_manager
        thread.frame_ready.connect(lm.video_card.update_frame)
        thread.frame_ready.connect(self._recorder.feed_pixmap)
        thread.stats_updated.connect(lm.stats_card.update_stats)
        thread.stats_updated.connect(self.status_bar.update_stats)
        thread.stats_updated.connect(self._exporter.record)
        thread.stats_updated.connect(lm.model_info_card.update_from_stats)  # ← 模型信息卡
        thread.stats_updated.connect(self._on_update_class_filter_names)    # ← 类别名称同步
        thread.status_changed.connect(self.status_bar.set_status)
        thread.error_occurred.connect(self._on_thread_error)
        thread.finished.connect(self._on_thread_finished)

        # 初始化报警覆盖层
        threshold = self._config.get("detection.alert_threshold", 10)
        self._alert = _window_attr('AlertOverlay')(lm.video_card, lm.log_card, threshold=threshold)
        thread.stats_updated.connect(self._alert.check)

        # BI 大屏：将推理 stats 喂入时序记录器
        try:
            bi_page = self._layout_manager.get_page("bi_dashboard")
            if bi_page is not None:
                thread.stats_updated.connect(
                    lambda s, _bi=bi_page: _bi.feed_stats(s, cam_id=0)
                )
        except Exception as _bi_e:
            logger.debug("BI 接入失败（页面未加载）: %s", _bi_e)

        # 生产驾驶舱：同步实时 FPS 等运行指标，供稳定性巡检生成真实运行报告。
        try:
            production_dashboard = self._layout_manager.get_page("production_dashboard")
            if production_dashboard is not None:
                thread.stats_updated.connect(
                    lambda s, _dashboard=production_dashboard: _dashboard.feed_stats(s, cam_id=0)
                )
        except Exception as _dashboard_e:
            logger.debug("生产驾驶舱接入失败（页面未加载）: %s", _dashboard_e)

        # 长期运行守护中心：同步实时 FPS，用于运行稳定性采样和中文诊断报告。
        try:
            runtime_guard = self._layout_manager.get_page("runtime_guard")
            if runtime_guard is not None:
                thread.stats_updated.connect(
                    lambda s, _guard=runtime_guard: _guard.feed_stats(s, cam_id=0)
                )
        except Exception as _guard_e:
            logger.debug("运行守护中心接入失败（页面未加载）: %s", _guard_e)

        if self._fullscreen_win and self._fullscreen_win.isVisible():
            thread.frame_ready.connect(self._fullscreen_win.update_frame)

        self._video_thread = thread
        thread.start()

        # VLM 当前帧按钮启用
        self._connect_vlm_live_bridge(thread)
        if self._tray:
            self._tray.set_running(True)
        _window_attr('ToastNotification').show_message("推理线程已启动", level="OK")
        logger.info("VideoThread 已启动，source=%s", source)

        # [方案F] 推理启动 → 自动切换大视频布局，HUD 目标数实时更新
        self._layout_manager.set_inference_mode(True)
        thread.stats_updated.connect(
            lambda s: lm.video_card.update_hud(s.get("count", 0))
        )


def _on_stop_requested(self) -> None:
        """安全停止 VideoThread。"""
        if self._video_thread and self._video_thread.isRunning():
            self._video_thread.stop()


def _on_conf_changed(self, value: float) -> None:
        """置信度变化时更新配置（不重启线程，下帧自动生效）。"""
        self._config.set("prediction.conf", value)


def _on_model_changed(self, text: str) -> None:
        """模型选择变化时更新配置并通知卡片刷新。"""
        model_path = self.control_bar._model_combo.currentData()
        if model_path:
            self._config.set_model_path(model_path)
            self._config.save()
            # 同步更新右下角模型信息卡片的显示内容
            if hasattr(self._layout_manager, "model_info_card"):
                self._layout_manager.model_info_card._load_static_info()


def _on_thread_error(self, msg: str) -> None:
        logger.error("VideoThread 错误: %s", msg)
        self._layout_manager.log_card.append(msg, "ERROR")
        self.control_bar.force_stop_ui()
        self.control_bar.force_stop_record_ui()
        # [方案F] 出错也恢复正常布局
        self._layout_manager.set_inference_mode(False)
        if self._tray:
            self._tray.set_running(False)
        _window_attr('ToastNotification').show_message(f"推理出错: {msg[:40]}", level="ERROR")


def _on_thread_finished(self) -> None:
        source = getattr(self._video_thread, "source", "")
        if is_image_source(source):
            self._layout_manager.log_card.append(f"图像推理完成: {source}", "OK")
        else:
            self._layout_manager.video_card.clear()
        self.control_bar.force_stop_ui()
        self.control_bar.force_stop_record_ui()
        if self._recorder.is_recording:
            self._recorder.stop_recording()
        if self._tray:
            self._tray.set_running(False)
        # VLM 当前帧按钮禁用
        self._disable_vlm_live_mode()
        # [方案F] 推理停止 → 自动恢复正常仪表盘布局
        self._layout_manager.set_inference_mode(False)
        _window_attr('ToastNotification').show_message("推理已停止", level="INFO")


def _loaded_vlm_page(self):
        pages = getattr(self._layout_manager, "_pages", {})
        return pages.get("vlm") if isinstance(pages, dict) else None


def _connect_vlm_live_bridge(self, thread: VideoThread) -> None:
        vlm = self._loaded_vlm_page()
        if vlm is None:
            logger.debug("VLM \u9875\u9762\u5c1a\u672a\u52a0\u8f7d\uff0c\u8df3\u8fc7\u5b9e\u65f6\u753b\u9762\u6865\u63a5")
            return
        try:
            thread.frame_ready.connect(vlm.feed_pixmap)
            vlm.set_live_mode(True)
        except Exception as exc:
            self._report_optional_bridge_error("VLM \u5b9e\u65f6\u753b\u9762\u6865\u63a5\u5931\u8d25", exc)


def _disable_vlm_live_mode(self) -> None:
        vlm = self._loaded_vlm_page()
        if vlm is None:
            return
        try:
            vlm.set_live_mode(False)
        except Exception as exc:
            self._report_optional_bridge_error("VLM \u5b9e\u65f6\u6a21\u5f0f\u5173\u95ed\u5931\u8d25", exc)


def _report_optional_bridge_error(self, title: str, exc: Exception) -> None:
        message = f"{title}: {exc}"
        logger.warning(message)
        self._append_log(message, "WARN")


def _on_filter_changed(self, class_ids) -> None:
        """类别过滤卡发出变刻时，动态更新 VideoThread 的推理类别过滤列表。"""
        if self._video_thread and self._video_thread.isRunning():
            self._video_thread.set_filter_classes(class_ids)


def _on_update_class_filter_names(self, stats: dict) -> None:
        """从推理 stats 中提取 model_names 并将中文类别名称同步到 ClassFilterCard。"""
        names = stats.get("model_names", {})
        if names:
            self._layout_manager.class_filter_card.load_names(names)


def _on_record_toggle(self) -> None:
        """切换录制状态（Ctrl+W 或录制按钮触发）。"""
        if not (self._video_thread and self._video_thread.isRunning()):
            _window_attr('ToastNotification').show_message("请先开始推理再进行录制", level="WARN")
            self.control_bar.force_stop_record_ui()
            return
        if self._recorder.is_recording:
            self._recorder.stop_recording()
        else:
            self._recorder.start_recording()


def _on_fullscreen_requested(self) -> None:
        """弹出全屏视频窗口并同步最新帧。"""
        if self._fullscreen_win is None:
            self._fullscreen_win = _window_attr('FullscreenVideo')()
            self._fullscreen_win.closed.connect(self._on_fullscreen_closed)

        # 立即显示最新帧（如果有）
        pix = self._layout_manager.video_card.current_pixmap()
        if pix:
            self._fullscreen_win.update_frame(pix)

        # 若推理线程运行中，接入实时帧
        if self._video_thread and self._video_thread.isRunning():
            try:
                self._video_thread.frame_ready.connect(self._fullscreen_win.update_frame)
            except RuntimeError:
                pass

        self._fullscreen_win.open_fullscreen()


def _on_fullscreen_closed(self) -> None:
        """全屏关闭后断开帧信号。"""
        if self._video_thread and self._fullscreen_win:
            try:
                self._video_thread.frame_ready.disconnect(self._fullscreen_win.update_frame)
            except RuntimeError:
                pass


def _on_screenshot(self) -> None:
        """将当前视频帧保存到 screenshots/ 目录。"""
        pix = self._layout_manager.video_card.current_pixmap()
        if pix is None or pix.isNull():
            _window_attr('ToastNotification').show_message("暂无画面可截图", level="WARN")
            return

        shot_dir = _window_attr('get_path_helper')().get_webcam_screenshot_dir(create=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:22]
        path = shot_dir / f"screenshot_{ts}.png"
        if pix.save(str(path)):
            _window_attr('ToastNotification').show_message(f"截图已保存：{path.name}", level="OK")
            self._layout_manager.log_card.append(f"截图保存: {path}", "OK")
        else:
            _window_attr('ToastNotification').show_message("截图保存失败", level="ERROR")


def _on_export_results(self) -> None:
        """弹出保存对话框，将已录制数据导出为 CSV 或 JSON。"""
        path, selected_filter = _window_attr('QFileDialog').getSaveFileName(
            self,
            "导出检测结果",
            str(_window_attr('get_path_helper')().get_report_dir(create=True) / f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
            "CSV 文件 (*.csv);;JSON 文件 (*.json)"
        )
        if not path:
            return

        out_path = Path(path)
        if "json" in selected_filter.lower() or out_path.suffix.lower() == ".json":
            saved = self._exporter.save_json(out_path)
        else:
            saved = self._exporter.save_csv(out_path)

        _window_attr('ToastNotification').show_message(f"已导出: {saved.name}", level="OK")
        self._layout_manager.log_card.append(f"结果已导出: {saved}", "OK")


_INFERENCE_METHODS = ('_on_start_requested', '_on_stop_requested', '_on_conf_changed', '_on_model_changed', '_on_thread_error', '_on_thread_finished', '_loaded_vlm_page', '_connect_vlm_live_bridge', '_disable_vlm_live_mode', '_report_optional_bridge_error', '_on_filter_changed', '_on_update_class_filter_names', '_on_record_toggle', '_on_fullscreen_requested', '_on_fullscreen_closed', '_on_screenshot', '_on_export_results')


def install_window_inference_runtime(window_cls) -> None:
    for name in _INFERENCE_METHODS:
        setattr(window_cls, name, globals()[name])


__all__ = ["install_window_inference_runtime"]
