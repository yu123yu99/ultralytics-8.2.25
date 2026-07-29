#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/notification_hub.py — 工业报警人机推送总线

支持三个推送通道（可独立开关，互不影响）：
  - 企业微信机器人（WebHook POST，text 格式）
  - 钉钉机器人（WebHook POST，支持 @手机号）
  - SMTP 邮件（SSL/TLS，支持图片附件）

核心特性：
  - 异步发送（后台线程），不阻塞推理主线程
  - 防轰炸节流：同一 rule_id 冷却期内只推送一次
  - 消息模板变量替换：{rule_name} {triggered_at} {matched_classes} {clip_path}
  - test_send() 同步发送测试消息，供 GUI "测试发送"按钮调用

配置键（config.yaml）：
  notification.cooldown_min           冷却时间（分钟，默认 5）
  notification.template               消息模板（可自定义）
  notification.wxwork.enabled         企业微信开关（bool）
  notification.wxwork.webhook_url     企业微信 WebHook
  notification.dingtalk.enabled       钉钉开关（bool）
  notification.dingtalk.webhook_url   钉钉 WebHook
  notification.dingtalk.at_mobiles    @手机号（逗号分隔）
  notification.smtp.enabled           邮件开关（bool）
  notification.smtp.host              SMTP 服务器
  notification.smtp.port              SMTP 端口（默认 465）
  notification.smtp.username          发件人邮箱
  notification.smtp.password          SMTP 授权码
  notification.smtp.to                收件人邮箱

严禁引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import json
import logging
import smtplib
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from yolov8.apps.notification_dispatcher import (
    NotificationDispatcher,
    NotificationDispatchTask,
    NotificationRuntimeConfig,
)
from yolov8.utils.common.http_utils import build_http_request, open_http_url

logger = logging.getLogger(__name__)

_CHANNEL_NAMES = ("wxwork", "dingtalk", "smtp")


def _as_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return default
    return bool(value)


class NotificationDeliveryResults(dict[str, Optional[bool]]):
    """Dictionary-compatible channel results with measured channel latency."""

    def __init__(self) -> None:
        super().__init__()
        self.channel_latency_ms: Dict[str, float] = {}
        self.error = ""

# ── 默认消息模板 ─────────────────────────────────────────────────────────────
_DEFAULT_TEMPLATE = (
    "【工业AI报警】{rule_name}\n"
    "⏰ 时间：{triggered_at}\n"
    "🎯 触发类别：{matched_classes}\n"
    "📹 取证录像：{clip_path}\n"
    "─────────────────\n"
    "系统：YOLO 工业视觉中台"
)


class _TemplateValues(dict[str, str]):
    def __missing__(self, _key: str) -> str:
        return "-"


# ── 模板渲染 ──────────────────────────────────────────────────────────────────
def _render(template: str, **kwargs) -> str:
    """安全渲染消息模板，缺失变量用 '-' 填充，避免 KeyError。"""
    defaults = {
        "rule_name":       "未知规则",
        "triggered_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "matched_classes": "-",
        "clip_path":       "（无取证录像）",
    }
    defaults.update({k: str(v) for k, v in kwargs.items()})
    try:
        return template.format_map(_TemplateValues(defaults))
    except Exception:
        return template


# ── 节流器 ────────────────────────────────────────────────────────────────────
class _Throttle:
    """同一 rule_id 在冷却期内阻止重复推送（线程安全）。"""

    def __init__(self) -> None:
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def reserve(
        self,
        rule_id: str,
        cooldown_min: float,
        *,
        force: bool = False,
    ) -> float | None:
        now = time.monotonic()
        with self._lock:
            last = self._last.get(rule_id, 0.0)
            if not force and now - last < cooldown_min * 60:
                return None
            self._last[rule_id] = now
            return now

    def rollback(self, rule_id: str, reservation: float) -> None:
        with self._lock:
            if self._last.get(rule_id) == reservation:
                self._last.pop(rule_id, None)

    def reset(self, rule_id: str) -> None:
        """重置指定规则的节流状态（用于测试发送）。"""
        with self._lock:
            self._last.pop(rule_id, None)


# ── 推送总线 ──────────────────────────────────────────────────────────────────
class NotificationHub:
    """
    工业报警人机推送总线（全局单例，异步后台线程发送）。

    用法::

        hub = NotificationHub.instance(cfg)

        # 报警时调用（异步，不阻塞）：
        hub.send(
            rule_id="no_helmet",
            rule_name="未佩戴安全帽",
            triggered_at="2026-04-06 14:23:01",
            matched_classes="person",
            clip_path="/data/nvr/clip_xxx.mp4",
        )

        # GUI 测试按钮调用（同步，返回各通道结果）：
        results = hub.test_send()
        # {"wxwork": True, "dingtalk": True, "smtp": False}
    """

    _instance: Optional["NotificationHub"] = None
    _class_lock = threading.Lock()

    @classmethod
    def instance(cls, cfg: Any = None) -> "NotificationHub":
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            elif cfg is not None:
                cls._instance.reconfigure(cfg)
            return cls._instance

    @classmethod
    def existing_instance(cls) -> Optional["NotificationHub"]:
        with cls._class_lock:
            return cls._instance

    @classmethod
    def shutdown_instance(cls) -> bool:
        """Drain and release the singleton without creating one during shutdown."""
        with cls._class_lock:
            instance = cls._instance
        return True if instance is None else instance.close()

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = cfg
        self._throttle = _Throttle()
        self._state_lock = threading.Lock()
        self._runtime_config = NotificationRuntimeConfig.from_getter(self._c)
        self._dispatcher = NotificationDispatcher(self._runtime_config)
        self._closed = False

    # ------------------------------------------------------------------
    # 配置读取
    # ------------------------------------------------------------------

    def _c(self, key: str, default=None):
        cfg = self._cfg
        if cfg is None:
            try:
                from yolov8.utils.config import get_config
                cfg = get_config()
            except Exception as exc:
                logger.debug("Unable to load notification configuration: %s", exc)
        if cfg is None:
            return default

        try:
            val = cfg.get(key)
            if val is None:
                parts = key.split(".")
                curr = cfg
                for p in parts:
                    if hasattr(curr, "get"):
                        curr = curr.get(p)
                    elif isinstance(curr, dict):
                        curr = curr.get(p)
                    else:
                        curr = None
                        break
                val = curr

            if val is None and key.startswith("notification."):
                sub_key = key.replace("notification.", "")
                alt_key = f"gui.defaults.notification_hub.{sub_key}"
                parts = alt_key.split(".")
                curr = cfg
                for p in parts:
                    if hasattr(curr, "get"):
                        curr = curr.get(p)
                    elif isinstance(curr, dict):
                        curr = curr.get(p)
                    else:
                        curr = None
                        break
                val = curr

            return val if val is not None else default
        except Exception:
            return default

    @property
    def timeout_sec(self) -> float:
        return self._runtime_config.timeout_sec

    @property
    def cooldown_min(self) -> float:
        return self._runtime_config.cooldown_min

    @property
    def template(self) -> str:
        return str(self._c("notification.template", _DEFAULT_TEMPLATE) or _DEFAULT_TEMPLATE)

    # 企业微信
    @property
    def wxwork_enabled(self) -> bool:
        return _as_bool(self._c("notification.wxwork.enabled", False))

    @property
    def wxwork_url(self) -> str:
        return str(self._c("notification.wxwork.webhook_url", ""))

    # 钉钉
    @property
    def dingtalk_enabled(self) -> bool:
        return _as_bool(self._c("notification.dingtalk.enabled", False))

    @property
    def dingtalk_url(self) -> str:
        return str(self._c("notification.dingtalk.webhook_url", ""))

    @property
    def dingtalk_mobiles(self) -> List[str]:
        raw = self._c("notification.dingtalk.at_mobiles", "")
        if not raw:
            return []
        return [m.strip() for m in str(raw).split(",") if m.strip()]

    # SMTP 邮件
    @property
    def smtp_enabled(self) -> bool:
        return _as_bool(self._c("notification.smtp.enabled", False))

    @property
    def smtp_host(self) -> str:
        return str(self._c("notification.smtp.host", ""))

    @property
    def smtp_port(self) -> int:
        return self._runtime_config.smtp_port

    @property
    def smtp_user(self) -> str:
        return str(self._c("notification.smtp.username", ""))

    @property
    def smtp_pass(self) -> str:
        return str(self._c("notification.smtp.password", ""))

    @property
    def smtp_to(self) -> str:
        return str(self._c("notification.smtp.to", ""))

    @property
    def smtp_recipients(self) -> List[str]:
        normalized = self.smtp_to.replace(";", ",")
        return [value.strip() for value in normalized.split(",") if value.strip()]

    @property
    def smtp_subject(self) -> str:
        return str(
            self._c("notification.smtp.subject", "【工业AI】安全报警通知")
            or "【工业AI】安全报警通知"
        )

    @property
    def smtp_security(self) -> str:
        security = str(self._c("notification.smtp.security", "ssl") or "ssl")
        normalized = security.strip().lower()
        return normalized if normalized in {"ssl", "starttls", "plain"} else "ssl"

    @property
    def smtp_auth_enabled(self) -> bool:
        return _as_bool(self._c("notification.smtp.auth_enabled", True), True)

    @property
    def smtp_verify_tls(self) -> bool:
        return _as_bool(self._c("notification.smtp.verify_tls", True), True)

    @property
    def smtp_timeout_sec(self) -> float:
        return self._runtime_config.smtp_timeout_sec

    def _smtp_tls_context(self) -> ssl.SSLContext:
        context = ssl.create_default_context()
        if not self.smtp_verify_tls:
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        return context

    def channel_readiness(self) -> Dict[str, Optional[bool]]:
        """Return channel configuration readiness without sending a message."""
        return {
            "wxwork": None if not self.wxwork_enabled else bool(self.wxwork_url),
            "dingtalk": (
                None if not self.dingtalk_enabled else bool(self.dingtalk_url)
            ),
            "smtp": (
                None
                if not self.smtp_enabled
                else bool(
                    self.smtp_host
                    and self.smtp_user
                    and self.smtp_recipients
                    and (self.smtp_pass or not self.smtp_auth_enabled)
                )
            ),
        }

    def has_ready_channel(self) -> bool:
        """Whether at least one enabled channel has complete configuration."""
        return any(value is True for value in self.channel_readiness().values())

    def reconfigure(self, cfg: Any) -> None:
        """Apply new channel settings when no accepted delivery is in flight."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("NotificationHub is closed")
            pending = self._dispatcher.snapshot()["pending_tasks"]
            if pending and cfg is not self._cfg:
                raise RuntimeError(
                    "NotificationHub cannot change configuration while deliveries are pending"
                )
            previous_cfg = self._cfg
            self._cfg = cfg
            try:
                runtime = NotificationRuntimeConfig.from_getter(self._c)
            except Exception:
                self._cfg = previous_cfg
                raise
            if (
                runtime.dispatcher_signature
                != self._runtime_config.dispatcher_signature
            ):
                if not self._dispatcher.close():
                    self._cfg = previous_cfg
                    raise RuntimeError("NotificationHub workers did not stop for reconfiguration")
                self._dispatcher = NotificationDispatcher(runtime)
            self._runtime_config = runtime

    def get_delivery_stats(self) -> Dict[str, Any]:
        stats = self._dispatcher.snapshot()
        stats["closed"] = self._closed
        return stats

    @property
    def pending_task_count(self) -> int:
        return int(self._dispatcher.snapshot()["pending_tasks"])

    def close(self) -> bool:
        with self._state_lock:
            self._closed = True
        stopped = self._dispatcher.close()
        if stopped:
            with type(self)._class_lock:
                if type(self)._instance is self:
                    type(self)._instance = None
        return stopped

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def send(
        self,
        rule_id: str = "",
        *,
        force: bool = False,
        throttle_key: str | None = None,
        channels: Iterable[str] | None = None,
        on_complete: Callable[[Dict[str, Optional[bool]]], None] | None = None,
        **kwargs,
    ) -> bool:
        """
        异步推送报警消息（派发到后台线程，不阻塞调用方）。

        Args:
            rule_id:  规则 ID，用于节流去重
            force: 跳过规则冷却，用于显式重试。
            throttle_key: 可选节流键；多摄像头可按通道独立冷却。
            channels: 仅发送到这些通道；为空时发送所有已启用通道。
            on_complete: 后台发送完成后的逐通道结果回调。
            **kwargs: 模板变量（rule_name, triggered_at, matched_classes, clip_path）

        Returns:
            是否已提交到后台发送线程。
        """
        readiness = self.channel_readiness()
        selected_channels = self._normalize_channels(channels, readiness)
        if not selected_channels or not any(
            readiness.get(channel) is True for channel in selected_channels
        ):
            logger.warning("[NotificationHub] 没有配置完整的可用通知通道")
            return False
        with self._state_lock:
            if self._closed:
                logger.warning("[NotificationHub] 已关闭，拒绝通知任务")
                return False
        effective_throttle_key = str(throttle_key or rule_id or "").strip()
        reservation = self._throttle.reserve(
            effective_throttle_key,
            self.cooldown_min,
            force=force,
        )
        if reservation is None:
            logger.debug(
                "[NotificationHub] 节流键 %s 冷却中，本次跳过",
                effective_throttle_key,
            )
            return False
        msg = _render(self.template, **kwargs)
        task = NotificationDispatchTask(
            run=lambda: self._send_with_callback(
                msg,
                selected_channels,
                on_complete,
            ),
            fail=lambda error: self._complete_unexpected_failure(
                selected_channels,
                on_complete,
                error,
            ),
        )
        accepted = self._dispatcher.submit(task)
        if not accepted:
            self._throttle.rollback(effective_throttle_key, reservation)
            logger.error("[NotificationHub] 通知任务队列已满或正在关闭")
        return accepted

    def test_send(self) -> Dict[str, Optional[bool]]:
        """
        同步测试发送（各通道均发送一条测试消息），供 GUI 按钮调用。

        Returns:
            {"wxwork": True/False/None, "dingtalk": ..., "smtp": ...}
            None 表示该通道未启用。
        """
        msg = _render(
            self.template,
            rule_name="测试推送报警",
            triggered_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            matched_classes="person（测试）",
            clip_path="（这是一条测试消息，无实际录像）",
        )
        return self._send_all(msg, _CHANNEL_NAMES)

    # ------------------------------------------------------------------
    # 内部发送逻辑
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_channels(
        channels: Iterable[str] | None,
        readiness: Dict[str, Optional[bool]],
    ) -> tuple[str, ...]:
        if channels is None:
            values = [name for name, state in readiness.items() if state is not None]
        else:
            values = [str(name or "").strip().lower() for name in channels]
        return tuple(dict.fromkeys(name for name in values if name in _CHANNEL_NAMES))

    def _send_with_callback(
        self,
        msg: str,
        channels: tuple[str, ...],
        on_complete: Callable[[Dict[str, Optional[bool]]], None] | None,
    ) -> bool:
        try:
            results = self._send_all(msg, channels)
        except Exception as exc:
            results = self._failure_results(channels, str(exc))
        if on_complete is None:
            return self._results_succeeded(results)
        try:
            on_complete(results)
        except Exception as exc:
            logger.error("[NotificationHub] 发送结果回调异常: %s", exc, exc_info=True)
        return self._results_succeeded(results)

    def _complete_unexpected_failure(
        self,
        channels: tuple[str, ...],
        on_complete: Callable[[Dict[str, Optional[bool]]], None] | None,
        error: str,
    ) -> None:
        if on_complete is None:
            return
        try:
            on_complete(self._failure_results(channels, error))
        except Exception as exc:
            logger.error("[NotificationHub] 失败结果回调异常: %s", exc, exc_info=True)

    @staticmethod
    def _failure_results(
        channels: Iterable[str],
        error: str,
    ) -> NotificationDeliveryResults:
        results = NotificationDeliveryResults()
        results.update({channel: False for channel in channels})
        results.error = str(error or "notification worker failure")
        return results

    @staticmethod
    def _results_succeeded(results: Dict[str, Optional[bool]]) -> bool:
        values = [value for value in results.values() if value is not None]
        return bool(values) and all(value is True for value in values)

    def _send_all(
        self,
        msg: str,
        channels: Iterable[str] | None = None,
    ) -> NotificationDeliveryResults:
        selected = set(channels or _CHANNEL_NAMES)
        results = NotificationDeliveryResults()

        def send_channel(name: str, sender):
            started_at = time.perf_counter()
            try:
                succeeded = bool(sender(msg))
                error = "" if succeeded else f"{name}: delivery rejected or failed"
            except Exception as exc:
                succeeded = False
                error = f"{name}: {exc}"
                logger.error(
                    "[NotificationHub] %s sender raised unexpectedly: %s",
                    name,
                    exc,
                    exc_info=True,
                )
            latency_ms = round(
                max((time.perf_counter() - started_at) * 1000.0, 0.0),
                1,
            )
            return name, succeeded, latency_ms, error

        specifications = (
            ("wxwork", self.wxwork_enabled, self._send_wxwork),
            ("dingtalk", self.dingtalk_enabled, self._send_dingtalk),
            ("smtp", self.smtp_enabled, self._send_smtp),
        )
        active = []
        for name, enabled, sender in specifications:
            if name not in selected:
                continue
            if not enabled:
                results[name] = None
                continue
            active.append((name, sender))

        if len(active) == 1:
            outcomes = [send_channel(*active[0])]
        elif active:
            with ThreadPoolExecutor(
                max_workers=len(active),
                thread_name_prefix="NotificationChannel",
            ) as executor:
                outcomes = list(executor.map(lambda item: send_channel(*item), active))
        else:
            outcomes = []

        errors = []
        for name, succeeded, latency_ms, error in outcomes:
            results[name] = succeeded
            results.channel_latency_ms[name] = latency_ms
            if error:
                errors.append(error)
        results.error = "; ".join(errors)
        return results

    def _send_wxwork(self, msg: str) -> bool:
        """企业微信机器人 WebHook 推送（text 类型）。"""
        url = self.wxwork_url
        if not url:
            logger.warning("[NotificationHub] 企业微信 WebHook URL 未配置")
            return False
        try:
            payload = json.dumps(
                {"msgtype": "text", "text": {"content": msg}}
            ).encode("utf-8")
            req = build_http_request(
                url, data=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            with open_http_url(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode())
            ok = body.get("errcode", -1) == 0
            if ok:
                logger.info("[NotificationHub] 企业微信推送成功")
            else:
                logger.warning(f"[NotificationHub] 企业微信推送失败: {body}")
            return ok
        except Exception as exc:
            logger.error(f"[NotificationHub] 企业微信推送异常: {exc}")
            return False

    def _send_dingtalk(self, msg: str) -> bool:
        """钉钉机器人 WebHook 推送（text 类型，支持 @手机号）。"""
        url = self.dingtalk_url
        if not url:
            logger.warning("[NotificationHub] 钉钉 WebHook URL 未配置")
            return False
        try:
            at = {"atMobiles": self.dingtalk_mobiles, "isAtAll": False}
            payload = json.dumps(
                {"msgtype": "text", "text": {"content": msg}, "at": at},
                ensure_ascii=False,
            ).encode("utf-8")
            req = build_http_request(
                url, data=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            with open_http_url(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode())
            ok = body.get("errcode", -1) == 0
            if ok:
                logger.info("[NotificationHub] 钉钉推送成功")
            else:
                logger.warning(f"[NotificationHub] 钉钉推送失败: {body}")
            return ok
        except Exception as exc:
            logger.error(f"[NotificationHub] 钉钉推送异常: {exc}")
            return False

    def _send_smtp(self, msg: str, image_path: Optional[str] = None) -> bool:
        """SMTP email delivery with configured transport security and authentication."""
        if not (
            self.smtp_host
            and self.smtp_user
            and self.smtp_recipients
            and (self.smtp_pass or not self.smtp_auth_enabled)
        ):
            logger.warning("[NotificationHub] SMTP 配置不完整，跳过邮件发送")
            return False
        try:
            mail = MIMEMultipart()
            mail["From"]    = self.smtp_user
            mail["To"]      = ", ".join(self.smtp_recipients)
            mail["Subject"] = self.smtp_subject
            mail.attach(MIMEText(msg, "plain", "utf-8"))
            # 可选：附图
            if image_path and Path(image_path).exists():
                with open(image_path, "rb") as f:
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    f'attachment; filename="{Path(image_path).name}"',
                )
                mail.attach(part)
            if self.smtp_security == "ssl":
                client = smtplib.SMTP_SSL(
                    self.smtp_host,
                    self.smtp_port,
                    timeout=self.smtp_timeout_sec,
                    context=self._smtp_tls_context(),
                )
            else:
                client = smtplib.SMTP(
                    self.smtp_host,
                    self.smtp_port,
                    timeout=self.smtp_timeout_sec,
                )
            with client as s:
                if self.smtp_security == "starttls":
                    s.starttls(context=self._smtp_tls_context())
                if self.smtp_auth_enabled:
                    s.login(self.smtp_user, self.smtp_pass)
                s.sendmail(self.smtp_user, self.smtp_recipients, mail.as_string())
            logger.info("[NotificationHub] 邮件发送成功")
            return True
        except Exception as exc:
            logger.error(f"[NotificationHub] 邮件发送异常: {exc}")
            return False


__all__ = ["NotificationHub"]
