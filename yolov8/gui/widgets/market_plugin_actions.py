"""Dispatch gesture and voice plugin actions to the active main window."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class PluginActionResult:
    success: bool
    message: str


class MarketPluginActionDispatcher:
    """Translate configured action ids into public main-window commands."""

    SUPPORTED_ACTIONS = ("start_detect", "stop_detect", "take_screenshot")

    def __init__(self, host: Any) -> None:
        self._host = host

    def dispatch(self, action: str) -> PluginActionResult:
        action_id = str(action).strip()
        window = self._host.window()
        if action_id == "start_detect":
            return self._dispatch_detection(window, start=True)
        if action_id == "stop_detect":
            return self._dispatch_detection(window, start=False)
        if action_id == "take_screenshot":
            take_screenshot = getattr(window, "take_screenshot", None)
            if not callable(take_screenshot):
                return PluginActionResult(False, "当前窗口不支持截图命令")
            take_screenshot()
            return PluginActionResult(True, "已执行截图命令")
        return PluginActionResult(False, f"不支持的插件动作: {action_id}")

    @staticmethod
    def resolve_voice_action(command: str, mapping: Mapping[str, Any]) -> str | None:
        normalized = "".join(str(command).split())
        candidates = sorted(
            (("".join(str(keyword).split()), str(action)) for keyword, action in mapping.items()),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        for keyword, action in candidates:
            if keyword and keyword in normalized:
                return action
        return None

    @staticmethod
    def _dispatch_detection(window: Any, *, start: bool) -> PluginActionResult:
        control_bar = getattr(window, "control_bar", None)
        method_name = "request_start" if start else "request_stop"
        command = getattr(control_bar, method_name, None)
        if not callable(command):
            label = "开始" if start else "停止"
            return PluginActionResult(False, f"当前窗口不支持{label}检测")
        changed = bool(command())
        if changed:
            label = "已开始检测" if start else "已停止检测"
            return PluginActionResult(True, label)
        label = "检测已在运行" if start else "检测已处于停止状态"
        return PluginActionResult(True, label)


__all__ = ["MarketPluginActionDispatcher", "PluginActionResult"]
