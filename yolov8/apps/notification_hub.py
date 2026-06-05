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
import threading
import time
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

logger = logging.getLogger(__name__)

# ── 默认消息模板 ─────────────────────────────────────────────────────────────
_DEFAULT_TEMPLATE = (
    "【工业AI报警】{rule_name}\n"
    "⏰ 时间：{triggered_at}\n"
    "🎯 触发类别：{matched_classes}\n"
    "📹 取证录像：{clip_path}\n"
    "─────────────────\n"
    "系统：YOLO 工业视觉中台"
)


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
        return template.format(**defaults)
    except Exception:
        return template


# ── 节流器 ────────────────────────────────────────────────────────────────────
class _Throttle:
    """同一 rule_id 在冷却期内阻止重复推送（线程安全）。"""

    def __init__(self) -> None:
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, rule_id: str, cooldown_min: float) -> bool:
        now = time.time()
        with self._lock:
            last = self._last.get(rule_id, 0.0)
            if now - last < cooldown_min * 60:
                return False
            self._last[rule_id] = now
            return True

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
            return cls._instance

    def __init__(self, cfg: Any = None) -> None:
        self._cfg      = cfg
        self._throttle = _Throttle()
        self._send_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 配置读取
    # ------------------------------------------------------------------

    def _c(self, key: str, default=None):
        cfg = self._cfg
        if cfg is None:
            try:
                from yolov8.utils.config import get_config
                cfg = get_config()
            except Exception:
                pass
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
        return float(self._c("notification.timeout_sec", 10.0))

    @property
    def cooldown_min(self) -> float:
        return float(self._c("notification.cooldown_min", 5.0))

    @property
    def template(self) -> str:
        return str(self._c("notification.template", _DEFAULT_TEMPLATE))

    # 企业微信
    @property
    def wxwork_enabled(self) -> bool:
        return bool(self._c("notification.wxwork.enabled", False))

    @property
    def wxwork_url(self) -> str:
        return str(self._c("notification.wxwork.webhook_url", ""))

    # 钉钉
    @property
    def dingtalk_enabled(self) -> bool:
        return bool(self._c("notification.dingtalk.enabled", False))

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
        return bool(self._c("notification.smtp.enabled", False))

    @property
    def smtp_host(self) -> str:
        return str(self._c("notification.smtp.host", ""))

    @property
    def smtp_port(self) -> int:
        return int(self._c("notification.smtp.port", 465))

    @property
    def smtp_user(self) -> str:
        return str(self._c("notification.smtp.username", ""))

    @property
    def smtp_pass(self) -> str:
        return str(self._c("notification.smtp.password", ""))

    @property
    def smtp_to(self) -> str:
        return str(self._c("notification.smtp.to", ""))

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def send(self, rule_id: str = "", **kwargs) -> None:
        """
        异步推送报警消息（派发到后台线程，不阻塞调用方）。

        Args:
            rule_id:  规则 ID，用于节流去重
            **kwargs: 模板变量（rule_name, triggered_at, matched_classes, clip_path）
        """
        if not self._throttle.allow(rule_id, self.cooldown_min):
            logger.debug(f"[NotificationHub] 规则 {rule_id} 冷却中，本次跳过")
            return
        msg = _render(self.template, **kwargs)
        t = threading.Thread(
            target=self._send_all, args=(msg,), daemon=True, name="NotifSend"
        )
        t.start()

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
        results: Dict[str, Optional[bool]] = {
            "wxwork":   None,
            "dingtalk": None,
            "smtp":     None,
        }
        if self.wxwork_enabled:
            results["wxwork"] = self._send_wxwork(msg)
        if self.dingtalk_enabled:
            results["dingtalk"] = self._send_dingtalk(msg)
        if self.smtp_enabled:
            results["smtp"] = self._send_smtp(msg)
        return results

    # ------------------------------------------------------------------
    # 内部发送逻辑
    # ------------------------------------------------------------------

    def _send_all(self, msg: str) -> None:
        with self._send_lock:
            if self.wxwork_enabled:
                self._send_wxwork(msg)
            if self.dingtalk_enabled:
                self._send_dingtalk(msg)
            if self.smtp_enabled:
                self._send_smtp(msg)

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
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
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
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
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
        """SMTP 邮件推送（SSL），可选附图。"""
        if not all([self.smtp_host, self.smtp_user, self.smtp_pass, self.smtp_to]):
            logger.warning("[NotificationHub] SMTP 配置不完整，跳过邮件发送")
            return False
        try:
            mail = MIMEMultipart()
            mail["From"]    = self.smtp_user
            mail["To"]      = self.smtp_to
            mail["Subject"] = "【工业AI】安全报警通知"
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
            with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=self.timeout_sec + 5.0) as s:
                s.login(self.smtp_user, self.smtp_pass)
                s.sendmail(self.smtp_user, [self.smtp_to], mail.as_string())
            logger.info("[NotificationHub] 邮件发送成功")
            return True
        except Exception as exc:
            logger.error(f"[NotificationHub] 邮件发送异常: {exc}")
            return False


__all__ = ["NotificationHub"]
