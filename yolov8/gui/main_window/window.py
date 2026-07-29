#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主窗口 (MainWindow)

职责：
  - 持有 NavBar、ControlBar、StatusBarWidget 等骨架控件
  - 委托 LayoutManager 编排功能卡片
  - 管理 VideoThread 的生命周期
  - 通过 DialogFactory 弹出各类对话框

新增功能：
  - 全屏弹窗（双击视频或 F 键）
  - 一键截图（S 键）并 Toast 提示
  - 检测结果录制与导出（CSV/JSON）

架构约束：
  - 禁止在此文件中直接写入推理/训练业务逻辑
  - 所有配置参数通过 GUIConfigManager 读取
  - 必须保留 nav_bar / control_bar / video_display / status_bar / main_layout 属性（测试依赖）
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QPoint, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.core.video_thread import VideoThread
from yolov8.gui.core.inference_exporter import InferenceExporter
from yolov8.gui.core.video_recorder import VideoRecorder
from yolov8.gui.core.alert_overlay import AlertOverlay
from yolov8.gui.utils.font_manager import ensure_application_fonts
from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.utils.dialog_factory import DialogFactory
from yolov8.gui.utils.tray_manager import TrayManager
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets.control_bar import ControlBar
from yolov8.gui.widgets.status_bar import StatusBarWidget
from yolov8.gui.widgets.fullscreen_video import FullscreenVideo
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.shortcut_panel import ShortcutPanel
from yolov8.gui.widgets.command_palette_dialog import CommandPaletteDialog
from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.main_window.window_geometry import WindowGeometrySettings
from yolov8.gui.main_window.window_command_palette import (
    EXTRA_COMMAND_TARGETS,
    build_command_palette_entries,
)
from yolov8.gui.main_window.quick_actions import QUICK_ACTIONS, get_quick_action
from yolov8.gui.main_window.window_inference_runtime import WindowInferenceRuntimeMixin
from yolov8.gui.main_window.window_model_sync import WindowModelSyncMixin
from yolov8.gui.main_window.window_background_tasks import (
    WindowBackgroundTasksMixin,
    _StartupHealthCheckThread,
    _OpsPolicyScheduleThread,
)
from yolov8.gui.widgets.project_health_page_checks import (
    STATUS_FAIL,
    STATUS_WARN,
    collect_project_health,
    summarize_results,
)
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.ops_feature_hub import (
    run_due_ops_policy_digest_schedules,
    run_due_ops_policy_schedules,
)


__all__ = [
    "MainWindow",
    "STATUS_FAIL",
    "STATUS_WARN",
    "collect_project_health",
    "get_path_helper",
    "run_due_ops_policy_digest_schedules",
    "run_due_ops_policy_schedules",
    "summarize_results",
]

logger = logging.getLogger(__name__)


def _ensure_application_fonts() -> None:
    ensure_application_fonts(QApplication.instance())


class MainWindow(
    QMainWindow,
    WindowInferenceRuntimeMixin,
    WindowModelSyncMixin,
    WindowBackgroundTasksMixin,
):
    """
    Modular Command Center 主窗口。

    必须持有的公共属性（确保测试兼容）：
      nav_bar, control_bar, video_display, status_bar, main_layout
    """

    _EXTRA_COMMAND_TARGETS = EXTRA_COMMAND_TARGETS

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        _ensure_application_fonts()
        self._config = GUIConfigManager()
        self._video_thread: VideoThread | None = None
        self._exporter = InferenceExporter()
        self._recorder = VideoRecorder(self)
        self._fullscreen_win: FullscreenVideo | None = None
        self._alert: AlertOverlay | None = None
        self._tray: TrayManager | None = None
        self._drag_pos: QPoint | None = None
        self._startup_health_thread: _StartupHealthCheckThread | None = None
        self._startup_health_timer: QTimer | None = None
        self._startup_health_checked = False
        self._ops_policy_schedule_timer: QTimer | None = None
        self._ops_policy_schedule_thread: _OpsPolicyScheduleThread | None = None
        self._ops_policy_schedule_running = False
        self._train_page_model_sync_connected = False
        self._project_health_model_sync_connected = False
        self._model_library_signal_connected = False
        self._model_release_linkage_signal_connected = False

        self._setup_window()
        self._apply_stylesheet()
        self._build_ui()
        self._connect_signals()
        self._setup_shortcuts()
        self._setup_tray()
        self._setup_startup_health_check()
        self._setup_ops_policy_schedule_runner()

    # ------------------------------------------------------------------
    # 窗口初始化
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        self.setWindowTitle("YOLO 视觉中枢 — 指挥控制台")
        settings = WindowGeometrySettings.from_config(self._config)
        width, height = settings.width, settings.height
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            width, height = settings.fit_to_available(
                available.width(), available.height()
            )
        self.setMinimumSize(settings.min_width, settings.min_height)
        self.resize(width, height)

    def _apply_stylesheet(self) -> None:
        theme = self._config.get("gui.theme", "dark")
        style_name = "command_center_light" if theme == "light" else "command_center"
        qss = load_stylesheet(style_name)
        if qss:
            self.setStyleSheet(qss)

    def _build_ui(self) -> None:
        # 中央容器
        central = QWidget()
        central.setObjectName("CentralWidget")
        self.setCentralWidget(central)

        # 主垂直布局：控制栏 / 工作区 / 状态栏
        self.main_layout = QVBoxLayout(central)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # ─── 顶部控制栏 ────────────────────────────────────────────
        self.control_bar = ControlBar(central)
        self.main_layout.addWidget(self.control_bar)

        # ─── 中央工作区（导航栏 + 功能卡片网格）──────────────────
        work_area = QWidget()
        work_layout = QHBoxLayout(work_area)
        work_layout.setContentsMargins(0, 0, 0, 0)
        work_layout.setSpacing(0)

        # 左侧导航栏
        self.nav_bar = NavBar(work_area)
        work_layout.addWidget(self.nav_bar)

        # 卡片网格容器
        grid_container = QWidget()
        grid_container.setObjectName("CentralWidget")
        self._layout_manager = LayoutManager(
            grid_container, config_manager=self._config
        )
        self._layout_manager.quick_action_panel.action_requested.connect(
            self.open_quick_action
        )
        work_layout.addWidget(grid_container, 1)

        self.main_layout.addWidget(work_area, 1)

        # ─── 底部状态栏 ────────────────────────────────────────────
        self.status_bar = StatusBarWidget(central)
        self.main_layout.addWidget(self.status_bar)

        # 兼容测试：video_display 指向 VideoCard
        self.video_display = self._layout_manager.video_card

        # 快捷键面板（视觉层）
        self._shortcut_panel = ShortcutPanel(central)
        self._shortcut_panel.hide()

    # ------------------------------------------------------------------
    # 信号连接
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        # 导航栏切换页面
        self.nav_bar.page_changed.connect(self._on_page_changed)

        # 控制栏
        self.control_bar.start_requested.connect(self._on_start_requested)
        self.control_bar.stop_requested.connect(self._on_stop_requested)
        self.control_bar.conf_changed.connect(self._on_conf_changed)
        self.control_bar.model_changed.connect(self._on_model_changed)
        self.control_bar.record_requested.connect(self._on_record_toggle)

        # VideoCard 内嵌按钮
        vc = self._layout_manager.video_card
        vc.fullscreen_requested.connect(self._on_fullscreen_requested)
        vc.screenshot_requested.connect(self._on_screenshot)

        # 类别过滤卡→ VideoThread
        self._layout_manager.class_filter_card.filter_changed.connect(
            self._on_filter_changed
        )

        # 录制器
        self._recorder.recording_started.connect(
            lambda p: ToastNotification.show_message(f"录制中: {Path(p).name}", "INFO")
        )
        self._recorder.recording_stopped.connect(
            lambda p: ToastNotification.show_message(
                f"录制已保存: {Path(p).name}", "OK"
            )
        )
        self._recorder.error_occurred.connect(
            lambda e: ToastNotification.show_message(f"录制错误: {e}", "ERROR")
        )

        # 设置页“保存设置”信号 → 联动刷新各组件
        # 延迟连接防止 settings_page 在启动时被强制实例化，破坏延迟加载效果
        QTimer.singleShot(0, self._connect_settings_signal)

    def _connect_settings_signal(self) -> None:
        """(slot) 事件循环启动后才连接 settings_page 的信号（延迟实例化）。"""
        sp = self._layout_manager.settings_page
        if sp is not None:
            sp.settings_saved.connect(self._on_settings_saved)

    @staticmethod
    def _build_command_palette_entries() -> list[dict[str, str]]:
        return build_command_palette_entries(MainWindow._EXTRA_COMMAND_TARGETS)

    def _open_command_palette(self) -> None:
        dialog = CommandPaletteDialog(
            self._build_command_palette_entries(),
            self,
            config_manager=self._config,
        )
        dialog.target_selected.connect(self._open_command_target)
        dialog.exec()

    def _open_command_target(self, page_id: str) -> None:
        if self.open_quick_action(page_id):
            return

        target_page_id, _context = self._layout_manager._resolve_page_alias(page_id)
        signals_were_blocked = self.nav_bar.blockSignals(True)
        try:
            self.nav_bar.set_page(page_id)
        except Exception as exc:
            logger.warning("全局搜索选中导航失败: %s", exc)
        finally:
            self.nav_bar.blockSignals(signals_were_blocked)

        self._layout_manager.switch_page_with_context(page_id, {})
        if page_id == "model_library":
            self._ensure_model_library_signal_connected()
        elif page_id == "model_release_linkage":
            self._ensure_model_release_linkage_signal_connected()
        elif target_page_id == "project_health":
            self._ensure_project_health_model_sync_connected()
        elif page_id == "validate" or target_page_id == "model_evaluation_center":
            self._refresh_validate_page_preferred_model()

    def open_quick_action(self, action_id: str) -> bool:
        """Open one of the first-screen quick actions through the real main window."""
        action = get_quick_action(action_id)
        if action is None:
            return False

        if action.target_kind == "media_file":
            self._open_command_target(action.target)
            open_media_file = getattr(self.control_bar, "open_media_file", None)
            if callable(open_media_file):
                open_media_file()
            return True

        if action.target_kind == "page":
            self._open_command_target(action.target)
            return True

        if action.target_kind == "dialog":
            self.open_dialog_by_name(action.target)
            return True

        logger.warning("未知快速入口类型: %s", action.target_kind)
        return True

    def _setup_shortcuts(self) -> None:
        """注册全局键盘快捷键。"""
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(
            self.control_bar._on_start_stop
        )
        QShortcut(QKeySequence(Qt.Key.Key_F), self).activated.connect(
            self._on_fullscreen_requested
        )
        QShortcut(QKeySequence(Qt.Key.Key_F11), self).activated.connect(
            self._on_fullscreen_requested
        )
        QShortcut(QKeySequence(Qt.Key.Key_S), self).activated.connect(
            self._on_screenshot
        )
        QShortcut(QKeySequence("Ctrl+Shift+E"), self).activated.connect(
            self._on_export_results
        )
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(
            self._layout_manager.log_card.clear
        )
        QShortcut(QKeySequence("Ctrl+W"), self).activated.connect(
            self._on_record_toggle
        )
        QShortcut(QKeySequence("Ctrl+K"), self).activated.connect(
            self._open_command_palette
        )
        self._quick_action_shortcuts: dict[str, QShortcut] = {}
        for action in QUICK_ACTIONS:
            shortcut = QShortcut(QKeySequence(action.shortcut), self)
            shortcut.setObjectName(f"QuickActionShortcut_{action.action_id}")
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(
                lambda action_id=action.action_id: self.open_quick_action(action_id)
            )
            self._quick_action_shortcuts[action.action_id] = shortcut
        # ? 键 — 快捷键面板
        QShortcut(QKeySequence(Qt.Key.Key_Question), self).activated.connect(
            self._shortcut_panel.toggle
        )

    def _setup_tray(self) -> None:
        """初始化系统托盘。"""
        self._tray = TrayManager(self)
        self._tray.show_window.connect(self.showNormal)
        self._tray.show_window.connect(self.activateWindow)
        self._tray.start_requested.connect(self.control_bar._on_start_stop)
        self._tray.stop_requested.connect(self._on_stop_requested)
        self._tray.screenshot_requested.connect(self._on_screenshot)
        self._tray.quit_requested.connect(self.close)

    # ------------------------------------------------------------------
    # 槽函数
    # ------------------------------------------------------------------

    def _on_settings_saved(self) -> None:
        """设置保存后联动刷新各组件（ControlBar 模型列表、VideoThread 参数、TrainPage 超参）。"""
        self._apply_stylesheet()
        lm = self._layout_manager

        # 1. 刷新训练参数显示（若已初始化）
        try:
            tp = lm.train_page
            if tp is not None:
                tp.refresh_params()
        except Exception as exc:
            logger.warning("_on_settings_saved: 刷新 TrainPage 失败 — %s", exc)

        # 2. 刷新模型下拉框（重读 config.yaml 默认模型 + 重新扫描 weights/）
        try:
            self.control_bar.refresh_model_list()
        except Exception as exc:
            logger.warning("_on_settings_saved: 刷新 ControlBar 失败 — %s", exc)

        # 3. 动态更新推理参数（若线程正在运行，无需重启）
        if self._video_thread and self._video_thread.isRunning():
            try:
                prediction = self._config.get_prediction_params()
                new_conf = float(prediction["conf"])
                new_iou = float(prediction["iou"])
                self._video_thread.update_config(new_conf, new_iou)
                logger.info(
                    "_on_settings_saved: 动态更新推理 conf=%.2f iou=%.2f",
                    new_conf,
                    new_iou,
                )
            except Exception as exc:
                logger.warning("_on_settings_saved: 更新 VideoThread 失败 — %s", exc)

        # 4. Toast 提示
        ToastNotification.show_message("设置已保存并生效", level="OK")

    # ------------------------------------------------------------------
    # 类别过滤
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 录制控制
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 全屏视频
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 截图
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 检测结果导出
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 对话框接口（测试依赖此方法）
    # ------------------------------------------------------------------

    def open_dialog_by_name(self, name: str) -> None:
        """通过 DialogFactory 弹出对话框。"""
        dlg = DialogFactory.create_dialog(name, parent=self)
        if dlg is not None:
            try:
                dlg.exec()
            except Exception as exc:
                logger.warning("对话框 '%s' 执行失败: %s", name, exc)

    # ------------------------------------------------------------------
    # 窗口事件
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        """
        关闭前全量安全清理各后台任务：
          1. 停止录制
          2. 安全停止推理线程（最多等 2s）
          3. 强制停止训练线程（最多等 3s）
          4. 关闭全屏窗口
          5. 隐藏托盘图标
        """
        logger.info("MainWindow 正在关闭，清理所有后台任务...")

        try:
            pages = getattr(self._layout_manager, "_pages", {})
            project_health_page = (
                pages.get("project_health") if isinstance(pages, dict) else None
            )
            shutdown_health_tasks = getattr(
                project_health_page, "shutdown_background_tasks", None
            )
            if callable(shutdown_health_tasks) and not shutdown_health_tasks():
                logger.warning("项目健康后台任务尚未结束，本次关闭已取消")
                ToastNotification.show_message(
                    "项目健康后台任务仍在结束，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("清理项目健康后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            pages = getattr(self._layout_manager, "_pages", {})
            flywheel_page = (
                pages.get("flywheel") if isinstance(pages, dict) else None
            )
            shutdown_flywheel = getattr(
                flywheel_page,
                "shutdown_background_tasks",
                None,
            )
            if callable(shutdown_flywheel) and not shutdown_flywheel():
                logger.warning("数据飞轮后台任务尚未结束，本次关闭已取消")
                ToastNotification.show_message(
                    "数据飞轮仍在停止，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("清理数据飞轮后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            get_loaded_tab = getattr(
                self._layout_manager, "get_loaded_center_tab", None
            )
            market_page = (
                get_loaded_tab("plugin_ecosystem_center", "market")
                if callable(get_loaded_tab)
                else None
            )
            shutdown_market = getattr(market_page, "shutdown", None)
            if callable(shutdown_market) and not shutdown_market():
                logger.warning("插件市场后台任务尚未结束，本次关闭已取消")
                ToastNotification.show_message(
                    "插件设备仍在停止，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("清理插件市场后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            get_loaded_tab = getattr(
                self._layout_manager, "get_loaded_center_tab", None
            )
            validate_page = (
                get_loaded_tab("model_evaluation_center", "validate")
                if callable(get_loaded_tab)
                else None
            )
            shutdown_validation = getattr(
                validate_page, "shutdown_background_tasks", None
            )
            if callable(shutdown_validation) and not shutdown_validation():
                logger.warning("模型验证后台任务尚未结束，本次关闭已取消")
                ToastNotification.show_message(
                    "模型验证或难例导出仍在停止，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("清理模型验证后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            get_loaded_tab = getattr(
                self._layout_manager, "get_loaded_center_tab", None
            )
            for tab_id, label in (("export", "模型导出"), ("deploy", "边缘部署")):
                page = (
                    get_loaded_tab("model_delivery_center", tab_id)
                    if callable(get_loaded_tab)
                    else None
                )
                shutdown = getattr(page, "shutdown_background_tasks", None)
                if callable(shutdown) and not shutdown():
                    logger.warning("%s后台任务尚未结束，本次关闭已取消", label)
                    ToastNotification.show_message(
                        f"{label}仍在停止，请稍后再次关闭",
                        level="WARN",
                    )
                    event.ignore()
                    return
        except Exception as exc:
            logger.exception("清理模型交付中心后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            get_loaded_tab = getattr(
                self._layout_manager, "get_loaded_center_tab", None
            )
            for tab_id, label in (("compare", "模型对比"), ("profiler", "性能分析")):
                page = (
                    get_loaded_tab("model_evaluation_center", tab_id)
                    if callable(get_loaded_tab)
                    else None
                )
                shutdown = getattr(page, "shutdown_background_tasks", None)
                if callable(shutdown) and not shutdown():
                    logger.warning("%s后台任务尚未结束，本次关闭已取消", label)
                    ToastNotification.show_message(
                        f"{label}仍在停止，请稍后再次关闭",
                        level="WARN",
                    )
                    event.ignore()
                    return
        except Exception as exc:
            logger.exception("清理模型评估中心后台任务失败: %s", exc)
            event.ignore()
            return

        try:
            notification_page = self._layout_manager.get_loaded_center_tab(
                "safety_audit_center", "notification_hub"
            )
            shutdown_notifications = getattr(
                notification_page, "shutdown_background_tasks", None
            )
            if callable(shutdown_notifications) and not shutdown_notifications():
                logger.warning("测试通知仍在发送，本次关闭已取消")
                ToastNotification.show_message(
                    "测试通知仍在发送，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("清理通知中心测试任务失败: %s", exc)
            event.ignore()
            return

        try:
            alert_rule_page = self._layout_manager.get_loaded_center_tab(
                "safety_audit_center", "alert_rule"
            )
            if alert_rule_page is not None:
                alert_rule_page.close()
        except Exception as exc:
            logger.warning("清理告警规则页面失败: %s", exc)

        # 0. 停止策略编排自动排程轮询，避免窗口销毁后仍触发后台动作
        if self._ops_policy_schedule_timer is not None:
            self._ops_policy_schedule_timer.stop()
            self._ops_policy_schedule_timer = None
        if self._startup_health_timer is not None:
            self._startup_health_timer.stop()
            self._startup_health_timer = None
        if (
            self._ops_policy_schedule_thread
            and self._ops_policy_schedule_thread.isRunning()
        ):
            self._ops_policy_schedule_thread.quit()
            self._ops_policy_schedule_thread.wait(2000)
            self._ops_policy_schedule_thread = None

        # 1. 停止录制
        if self._recorder.is_recording:
            self._recorder.stop_recording()

        # 2. 安全停止推理线程
        video_thread = self._video_thread
        if video_thread is not None:
            try:
                if video_thread.isRunning():
                    video_thread.stop()
                    video_thread.wait(2000)
            finally:
                try:
                    still_running = bool(video_thread.isRunning())
                except RuntimeError:
                    still_running = False
                if still_running:
                    logger.warning("VideoThread did not stop within close timeout")
                else:
                    self._cleanup_video_thread(video_thread)

        alert_overlay = getattr(self, "_alert", None)
        if alert_overlay is not None:
            try:
                clear = getattr(alert_overlay, "_clear", None)
                if callable(clear):
                    clear()
                alert_overlay.deleteLater()
            except Exception as exc:
                logger.debug("清理告警覆盖层失败: %s", exc)
            finally:
                self._alert = None

        try:
            get_loaded_tab = getattr(
                self._layout_manager, "get_loaded_center_tab", None
            )
            radar_page = (
                get_loaded_tab("industrial_access_center", "radar_3d")
                if callable(get_loaded_tab)
                else None
            )
            if radar_page is not None:
                stop_sources = getattr(radar_page, "_stop_sources", None)
                if callable(stop_sources):
                    stop_sources()
                proc_thread = getattr(radar_page, "_proc_thread", None)
                if proc_thread is not None and proc_thread.isRunning():
                    proc_thread.wait(2000)
                cleanup = getattr(radar_page, "_cleanup_resources", None)
                if callable(cleanup):
                    cleanup()
        except Exception as exc:
            logger.warning("清理 3D 雷达页面后台资源失败: %s", exc)

        # 3. 等待启动健康检查线程收尾，避免窗口销毁时后台线程仍在发信号
        if self._startup_health_thread and self._startup_health_thread.isRunning():
            self._startup_health_thread.wait(2000)

        # 4. 强制停止训练线程（train_page 可能未初始化，延迟加载）
        try:
            train_page = self._layout_manager._pages.get("train")
            if train_page is not None:
                train_page.stop_all(force=True)
        except Exception as exc:
            logger.warning("停止训练线程失败: %s", exc)

        # 5. 关闭全屏窗口
        if self._fullscreen_win:
            self._fullscreen_win.close()

        # 6. 清理 ControlBar 后台扫描线程（摄像头/模型列表）
        try:
            for attr in ("_cam_scan_thread", "_model_scan_thread"):
                t = getattr(self.control_bar, attr, None)
                if t is not None and t.isRunning():
                    t.quit()
                    t.wait(1000)
        except Exception as exc:
            logger.warning("清理 ControlBar 后台线程失败: %s", exc)

        # 7. 停止 HardwareCard 轮询定时器
        try:
            hw = self._layout_manager.hardware_card
            if hw is not None:
                hw.stop()
        except Exception as exc:
            logger.warning("停止 HardwareCard 定时器失败: %s", exc)

        # 8. 停止状态栏内部定时器与视觉动画
        try:
            if getattr(self, "status_bar", None) is not None:
                self.status_bar.stop()
        except Exception as exc:
            logger.warning("停止状态栏定时器失败: %s", exc)

        # 9. 释放系统托盘，避免 GUI 回归或长时间运行中遗留 native 对象
        if self._tray:
            try:
                self._tray.shutdown()
            except Exception as exc:
                logger.warning("释放系统托盘失败: %s", exc)
                try:
                    self._tray.hide()
                except Exception as hide_exc:
                    logger.debug("隐藏系统托盘失败: %s", hide_exc)
            finally:
                self._tray = None

        # 9. 停止全局看门狗与推流器，确保测试间清理干净
        try:
            from yolov8.core.hardware_watchdog import HardwareWatchdog

            HardwareWatchdog.shutdown_instance()
        except Exception as exc:
            logger.warning("停止 HardwareWatchdog 失败: %s", exc)

        try:
            from yolov8.core.twin_websocket_streamer import TwinWebSocketStreamer

            TwinWebSocketStreamer.shutdown_instance()
        except Exception as exc:
            logger.warning("停止 TwinWebSocketStreamer 失败: %s", exc)

        try:
            from yolov8.core.notification_hub import NotificationHub

            if not NotificationHub.shutdown_instance():
                logger.warning("通知投递队列尚未排空，本次关闭已取消")
                ToastNotification.show_message(
                    "通知投递仍在收尾，请稍后再次关闭",
                    level="WARN",
                )
                event.ignore()
                return
        except Exception as exc:
            logger.exception("停止 NotificationHub 失败: %s", exc)
            event.ignore()
            return

        event.accept()

    def changeEvent(self, event) -> None:
        """最小化时隐藏到系统托盘（如果托盘可用）。"""
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized() and self._tray and self._tray._tray:
                event.ignore()
                self._tray.hide_to_tray(self)
                return
        super().changeEvent(event)


# ------------------------------------------------------------------
# 直接运行入口（调试用）
# ------------------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("YOLO 视觉中枢")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
