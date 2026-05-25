"""Background startup health and ops schedule tasks for MainWindow."""

from __future__ import annotations

from importlib import import_module

from PySide6.QtCore import QThread, QTimer, Signal

def _window_attr(name: str):
    return getattr(import_module("yolov8.gui.main_window.window"), name)

class _StartupHealthCheckThread(QThread):
    """后台执行启动健康检查，避免窗口刚打开时卡顿。"""

    check_done = Signal(object)
    check_failed = Signal(str)

    def run(self) -> None:
        try:
            self.check_done.emit(_window_attr("collect_project_health")())
        except Exception as exc:
            _window_attr("logger").exception("启动健康检查失败")
            self.check_failed.emit(str(exc))

class _OpsPolicyScheduleThread(QThread):
    """Run due ops policy schedules off the UI thread."""

    schedule_done = Signal(str)
    schedule_failed = Signal(str)

    def run(self) -> None:
        try:
            schedules = _window_attr("run_due_ops_policy_schedules")()
            digest_reports = _window_attr("run_due_ops_policy_digest_schedules")()
            if not schedules and not digest_reports:
                return
            produced_total = sum(int(getattr(item, "produced_count", 0) or 0) for item in schedules)
            delivered_total = sum(int(getattr(item, "delivered_message_count", 0) or 0) for item in digest_reports)
            message = (
                f"策略编排自动运行完成：触发 {len(schedules)} 条执行排程，命中 {produced_total} 条执行；"
                f"触发 {len(digest_reports)} 条报告排程，生成 {len(digest_reports)} 份报告，投递消息中心 {delivered_total} 条。"
            )
            self.schedule_done.emit(message)
        except Exception as exc:
            _window_attr("logger").exception("策略编排自动排程后台执行失败")
            self.schedule_failed.emit(str(exc))

def _setup_startup_health_check(self) -> None:
    """窗口显示后执行一次健康检查；发现提醒或异常时跳转健康中心。"""
    QTimer.singleShot(600, self._run_startup_health_check)

def _setup_ops_policy_schedule_runner(self) -> None:
    """启动策略编排排程轮询，让保存的自动运行计划真正落地。"""
    self._ops_policy_schedule_timer = QTimer(self)
    self._ops_policy_schedule_timer.setInterval(60_000)
    self._ops_policy_schedule_timer.timeout.connect(self._run_due_ops_policy_schedules_background)
    self._ops_policy_schedule_timer.start()

def _run_due_ops_policy_schedules_background(self) -> None:
    if self._ops_policy_schedule_running:
        return
    self._ops_policy_schedule_running = True
    thread = _OpsPolicyScheduleThread(self)
    self._ops_policy_schedule_thread = thread
    thread.schedule_done.connect(self._on_ops_policy_schedule_done)
    thread.schedule_failed.connect(self._on_ops_policy_schedule_failed)
    thread.finished.connect(self._on_ops_policy_schedule_finished)
    thread.start()

def _on_ops_policy_schedule_done(self, message: str) -> None:
    if not message:
        return
    _window_attr("ToastNotification").show_message(message, level="OK")
    self._append_log(message, "OK")

def _on_ops_policy_schedule_failed(self, message: str) -> None:
    warning = f"\u7b56\u7565\u7f16\u6392\u81ea\u52a8\u6392\u7a0b\u5931\u8d25\uff1a{message}"
    _window_attr("logger").warning(warning)
    self._append_log(warning, "WARN")

def _on_ops_policy_schedule_finished(self) -> None:
    self._ops_policy_schedule_running = False
    self._ops_policy_schedule_thread = None

def _append_log(self, message: str, level: str = "INFO") -> None:
    try:
        self._layout_manager.log_card.append(message, level)
    except Exception as exc:
        _window_attr("logger").debug("\u5199\u5165\u4e3b\u754c\u9762\u65e5\u5fd7\u5931\u8d25: %s", exc)

def _run_startup_health_check(self) -> None:
    if self._startup_health_checked:
        return
    self._startup_health_checked = True
    self._startup_health_thread = _StartupHealthCheckThread(self)
    self._startup_health_thread.check_done.connect(self._on_startup_health_checked)
    self._startup_health_thread.check_failed.connect(self._on_startup_health_check_failed)
    self._startup_health_thread.finished.connect(self._on_startup_health_check_finished)
    self._startup_health_thread.start()

def _on_startup_health_checked(self, results) -> None:
    summary = _window_attr("summarize_results")(results)
    warn_count = summary.get(_window_attr("STATUS_WARN"), 0)
    fail_count = summary.get(_window_attr("STATUS_FAIL"), 0)
    if fail_count <= 0 and warn_count <= 0:
        return

    self._open_project_health_from_startup()
    if fail_count:
        _window_attr("ToastNotification").show_message(
            f"启动自检发现 {fail_count} 项异常、{warn_count} 项提醒，已打开项目健康中心。",
            level="ERROR",
        )
    else:
        _window_attr("ToastNotification").show_message(
            f"启动自检发现 {warn_count} 项提醒，已打开项目健康中心。",
            level="WARN",
        )

def _on_startup_health_check_failed(self, message: str) -> None:
    self._open_project_health_from_startup()
    _window_attr("ToastNotification").show_message(
        f"启动健康检查失败，已打开项目健康中心：{message}",
        level="ERROR",
    )

def _on_startup_health_check_finished(self) -> None:
    self._startup_health_thread = None

def _open_project_health_from_startup(self) -> None:
    try:
        self.nav_bar.set_page("project_health")
    except Exception as exc:
        _window_attr("logger").warning("启动自检跳转项目健康中心失败: %s", exc)

_BACKGROUND_METHODS = (
    '_setup_startup_health_check',
    '_setup_ops_policy_schedule_runner',
    '_run_due_ops_policy_schedules_background',
    '_on_ops_policy_schedule_done',
    '_on_ops_policy_schedule_failed',
    '_on_ops_policy_schedule_finished',
    '_append_log',
    '_run_startup_health_check',
    '_on_startup_health_checked',
    '_on_startup_health_check_failed',
    '_on_startup_health_check_finished',
    '_open_project_health_from_startup',
)

def install_window_background_tasks(window_cls) -> None:
    for name in _BACKGROUND_METHODS:
        setattr(window_cls, name, globals()[name])

__all__ = [
    "_StartupHealthCheckThread",
    "_OpsPolicyScheduleThread",
    "install_window_background_tasks",
]
