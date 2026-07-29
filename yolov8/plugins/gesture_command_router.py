#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/plugins/gesture_command_router.py — 手势/语音 → 工业指令路由器

职责：
  - 将 GestureEngine.action_triggered 和 VoiceAssistant 的意图识别结果
    翻译为标准工业指令（Modbus 寄存器写 / MQTT 发布 / TTS 反馈）
  - 路由映射表完全由 config.yaml 驱动，零硬编码
  - 提供 on_command_executed 回调供 GUI 实时显示执行结果
  - 严禁引入任何 Qt/GUI 依赖，仅作为纯逻辑翻译层

架构位置::

    [GestureEngine] --gesture_action-->  ┐
                                         ├─ GestureCommandRouter ─→ [ModbusTCPClient]
    [VoiceAssistant] --voice_intent-->   ┘                       ─→ [MQTTClient]
                                                                  ─→ [TTSPlugin]

config.yaml 配置示例::

    gesture_command_router:
      enabled: true
      commands:
        # 意图名 → 工业指令列表
        thumbs_up:
          - {type: modbus, host: 192.168.1.200, address: 40, value: 1}
          - {type: tts, text: "已启动生产线"}
        open_palm:
          - {type: modbus, host: 192.168.1.200, address: 40, value: 0}
          - {type: tts, text: "已停止生产线"}
        voice_start_conveyor:
          - {type: mqtt, topic: factory/conveyor, payload: START}
        voice_stop_conveyor:
          - {type: mqtt, topic: factory/conveyor, payload: STOP}
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from yolov8.core.protocol_runtime_config import (
    load_runtime_config,
    modbus_defaults,
    mqtt_defaults,
)

logger = logging.getLogger(__name__)


# ── 指令执行记录 ──────────────────────────────────────────────────────────────

@dataclass
class CommandExecRecord:
    """单次指令执行的完整记录。"""
    intent: str           # 触发意图（如 "thumbs_up" 或 "voice_start_conveyor"）
    source: str           # 触发来源："gesture" / "voice"
    executed_at: float
    actions_done: List[str]
    success: bool
    error: Optional[str] = None


# ── 路由器主体 ────────────────────────────────────────────────────────────────

class GestureCommandRouter:
    """
    手势/语音 → 工业指令路由器（线程安全，单例友好）。

    支持以回调方式接入 GestureEngine::

        router = GestureCommandRouter.instance(cfg=cfg)
        router.on_command_executed(lambda rec: print(rec))

        # 与 GestureEngine 的 Qt Signal 连接（在 GUI 层做）:
        gesture_engine.action_triggered.connect(
            lambda action: router.dispatch(action, source="gesture")
        )

        # 与 VoiceAssistant 的意图识别连接（在 GUI 层做）:
        voice_assistant.intent_signal.connect(
            lambda intent: router.dispatch(intent, source="voice")
        )
    """

    _instance: Optional["GestureCommandRouter"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "GestureCommandRouter":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(self, cfg=None) -> None:
        self._cfg = load_runtime_config(cfg)
        self._modbus_defaults = modbus_defaults(self._cfg)
        self._mqtt_defaults = mqtt_defaults(self._cfg)
        self._enabled = self._read_cfg("gesture_command_router.enabled", True)
        # 从 config 加载意图→指令映射表
        self._command_map: Dict[str, List[Dict[str, Any]]] = self._load_command_map()
        self._lock = threading.Lock()
        self._exec_cbs: List[Callable[[CommandExecRecord], None]] = []
        # 防重入锁：同一意图在 cooldown_sec 内不重复触发
        self._cooldowns: Dict[str, float] = {}
        self._cooldown_sec: float = float(self._read_cfg("gesture_command_router.cooldown_sec", 2.0))
        logger.info(
            f"[GestureCommandRouter] 初始化完成，已注册 {len(self._command_map)} 条意图映射，"
            f"enabled={self._enabled}"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def on_command_executed(self, cb: Callable[[CommandExecRecord], None]) -> None:
        """注册执行结果回调（GUI 可用于更新状态栏/日志）。"""
        self._exec_cbs.append(cb)

    def dispatch(self, intent: str, source: str = "gesture") -> None:
        """
        路由分发入口（线程安全，异步执行不阻塞调用方）。

        Args:
            intent: 意图标识字符串（需与 command_map 的键匹配）
            source: 来源标识 "gesture" / "voice"
        """
        if not self._enabled:
            return

        intent = intent.strip()
        if not intent:
            return

        # 冷却检查（防止同一动作在短时间内重复触发）
        now = time.time()
        with self._lock:
            last = self._cooldowns.get(intent, 0.0)
            if now - last < self._cooldown_sec:
                logger.debug(f"[GestureCommandRouter] 意图 '{intent}' 冷却中，跳过")
                return
            self._cooldowns[intent] = now

        actions = self._command_map.get(intent)
        if not actions:
            logger.debug(f"[GestureCommandRouter] 意图 '{intent}' 无映射，忽略")
            return

        threading.Thread(
            target=self._execute,
            args=(intent, source, actions),
            daemon=True,
            name=f"GCR-{intent}",
        ).start()

    def reload_from_config(self) -> None:
        """热重载映射表（在 GUI 修改配置后调用）。"""
        new_map = self._load_command_map()
        with self._lock:
            self._command_map = new_map
        logger.info(f"[GestureCommandRouter] 映射表已热重载，共 {len(new_map)} 条")

    def get_command_map(self) -> Dict[str, List[Dict[str, Any]]]:
        with self._lock:
            return dict(self._command_map)

    def set_command_map(self, mapping: Dict[str, List[Dict[str, Any]]]) -> None:
        """直接设置映射表（适合单元测试或运行时动态注入）。"""
        with self._lock:
            self._command_map = mapping
        logger.info(f"[GestureCommandRouter] 映射表已更新，共 {len(mapping)} 条")

    # ------------------------------------------------------------------
    # 内部：执行层
    # ------------------------------------------------------------------

    def _execute(self, intent: str, source: str, actions: List[Dict[str, Any]]) -> None:
        done: List[str] = []
        error: Optional[str] = None
        try:
            for action in actions:
                atype = action.get("type", "")
                try:
                    if atype == "modbus":
                        self._do_modbus(action)
                        done.append(f"modbus:{action.get('address')}")
                    elif atype == "mqtt":
                        self._do_mqtt(action)
                        done.append(f"mqtt:{action.get('topic')}")
                    elif atype == "tts":
                        self._do_tts(action.get("text", intent))
                        done.append("tts")
                    elif atype == "webhook":
                        self._do_webhook(action, intent)
                        done.append(f"webhook:{action.get('url', '')[:30]}")
                    else:
                        logger.warning(f"[GestureCommandRouter] 未知动作类型: {atype}")
                except Exception as exc:
                    logger.error(f"[GestureCommandRouter] 动作 {atype} 执行失败: {exc}")
                    error = str(exc)

            logger.info(
                f"[GestureCommandRouter] ✅ [{source}] '{intent}' "
                f"→ 执行: {done}"
            )
        except Exception as exc:
            error = str(exc)
            logger.error(f"[GestureCommandRouter] 意图 '{intent}' 执行异常: {exc}", exc_info=True)

        rec = CommandExecRecord(
            intent=intent,
            source=source,
            executed_at=time.time(),
            actions_done=done,
            success=error is None,
            error=error,
        )
        for cb in self._exec_cbs:
            try:
                cb(rec)
            except Exception as exc:
                logger.debug(f"[GestureCommandRouter] 回调异常: {exc}")

    # ------------------------------------------------------------------
    # 内部：工业动作实现
    # ------------------------------------------------------------------

    def _do_modbus(self, action: dict) -> None:
        from yolov8.core.protocols.modbus_client import ModbusTCPClient
        host = str(action.get("host") or self._modbus_defaults.get("host") or "")
        port = int(action.get("port") or self._modbus_defaults.get("port") or 0)
        unit_id = int(action.get("unit_id") or self._modbus_defaults.get("unit_id") or 1)
        client = ModbusTCPClient(
            host=host,
            port=port,
            unit_id=unit_id,
        )
        if not client.connect():
            raise ConnectionError(f"Modbus connection failed: {host}:{port}")
        addr  = int(action.get("address", 0))
        value = action.get("value", 0)
        try:
            if isinstance(value, bool):
                ok = client.write_single_coil(addr, value)
            else:
                ok = client.write_single_register(addr, int(value))
            if not ok:
                raise RuntimeError(f"写入失败: addr={addr}")
            logger.info(f"[GestureCommandRouter] Modbus ← addr={addr}, value={value}")
        finally:
            client.close()

    def _do_mqtt(self, action: dict) -> None:
        client = None
        try:
            from yolov8.core.protocols.mqtt_client import MQTTClient, MQTTConfig
            topic = action.get("topic") or self._mqtt_defaults.get("topic") or ""
            qos = int(action.get("qos", self._mqtt_defaults.get("qos", 0)) or 0)
            client = MQTTClient(
                MQTTConfig(
                    host=str(
                        action.get("host")
                        or action.get("broker")
                        or self._mqtt_defaults.get("broker")
                        or ""
                    ),
                    port=int(
                        action.get("port")
                        or self._mqtt_defaults.get("port")
                        or 0
                    ),
                    client_id=str(
                        self._mqtt_defaults.get("client_id")
                        or "gesture_command_router"
                    ),
                    keepalive=self._mqtt_defaults.get("keepalive", 60),
                    username=str(self._mqtt_defaults.get("username") or ""),
                    password=str(self._mqtt_defaults.get("password") or ""),
                    use_tls=self._mqtt_defaults.get("use_tls", False),
                    qos_default=qos,
                    clean_session=self._mqtt_defaults.get(
                        "clean_session",
                        True,
                    ),
                    tls_ca_file=str(
                        self._mqtt_defaults.get("tls_ca_file") or ""
                    ),
                    tls_cert_file=str(
                        self._mqtt_defaults.get("tls_cert_file") or ""
                    ),
                    tls_key_file=str(
                        self._mqtt_defaults.get("tls_key_file") or ""
                    ),
                    tls_insecure=self._mqtt_defaults.get(
                        "tls_insecure",
                        False,
                    ),
                    will_topic=str(
                        self._mqtt_defaults.get("will_topic") or ""
                    ),
                    will_payload=self._mqtt_defaults.get("will_payload", ""),
                    will_qos=self._mqtt_defaults.get("will_qos", 0),
                    will_retain=self._mqtt_defaults.get(
                        "will_retain",
                        False,
                    ),
                )
            )
            if not client.connect():
                raise RuntimeError("MQTT connect failed")
            if not client.publish(topic=topic, payload=str(action.get("payload", "")), qos=qos):
                raise RuntimeError(f"MQTT publish failed: {topic}")
            logger.info(
                f"[GestureCommandRouter] MQTT → {topic}: "
                f"{action.get('payload')}"
            )
        except ImportError:
            logger.warning("[GestureCommandRouter] MQTT 模块未安装，跳过")
        finally:
            if client is not None:
                try:
                    client.disconnect()
                except Exception as exc:
                    logger.warning("[GestureCommandRouter] MQTT disconnect failed: %s", exc)

    def _do_tts(self, text: str) -> None:
        try:
            from yolov8.plugins.tts import TTSPlugin
            tts = TTSPlugin(cfg=self._cfg)
            threading.Thread(target=tts.speak, args=(text,), daemon=True).start()
        except Exception as exc:
            logger.debug(f"[GestureCommandRouter] TTS 失败: {exc}")

    def _do_webhook(self, action: dict, intent: str) -> None:
        import json

        from yolov8.utils.common.http_utils import build_http_request, open_http_url
        url = action.get("url", "")
        if not url:
            return
        payload = json.dumps({
            "intent": intent,
            "ts": time.time(),
            "source": "gesture_command_router",
        }).encode()
        req = build_http_request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            open_http_url(req, timeout=5)
        except Exception as exc:
            logger.debug(f"[GestureCommandRouter] Webhook 失败: {exc}")

    # ------------------------------------------------------------------
    # 内部：配置加载
    # ------------------------------------------------------------------

    def _load_command_map(self) -> Dict[str, List[Dict[str, Any]]]:
        """从 config.yaml 读取 gesture_command_router.commands 映射表。"""
        try:
            raw = self._read_cfg("gesture_command_router.commands", {})
            if not isinstance(raw, dict):
                return self._default_command_map()
            return raw
        except Exception as exc:
            logger.warning(f"[GestureCommandRouter] 映射表加载失败，使用内置默认: {exc}")
            return self._default_command_map()

    def _default_command_map(self) -> Dict[str, List[Dict[str, Any]]]:
        """内置默认映射表（当 config.yaml 未配置时使用）。"""
        return {
            "thumbs_up": [
                {"type": "tts", "text": "确认，已接收拇指上扬指令"},
            ],
            "open_palm": [
                {"type": "tts", "text": "确认，已接收开掌停止指令"},
            ],
        }

    def _read_cfg(self, key: str, default: Any) -> Any:
        try:
            return self._cfg.get(key, default=default) if self._cfg else default
        except Exception:
            return default


__all__ = ["GestureCommandRouter", "CommandExecRecord"]
