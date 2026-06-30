#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工控报警规则联动引擎 (AlertRuleEngine)
由核心业务层维护 — 严禁在此引入任何 GUI 或 Qt 依赖

职责：
  - 维护一套可热更新的规则表（JSON 持久化）
  - 每帧接收检测结果列表，对规则逐条求值，命中时触发动作
  - 动作执行器：TTS 语音播报 / 日志告警 / 串口 PLC 发令 / HTTP Webhook
  - 冷却（Cooldown）机制防止同一规则重复触发刷屏

规则 JSON 格式:
  {
    "id": "rule_001",
    "name": "未戴安全帽报警",
    "enabled": true,
    "condition": {
      "class_name": "no_helmet",   # 必须命中的类名（支持部分匹配）
      "min_count": 1,              # 最少检测到几个实例
      "min_conf": 0.40             # 最低置信度
    },
    "actions": ["tts", "log", "webhook"],
    "tts_text": "警告！检测到未戴安全帽人员，请立即整改！",
    "webhook_url": "http://localhost:9000/alert",
    "cooldown_sec": 15             # 两次触发最短间隔（秒）
  }
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 规则数据结构
# ---------------------------------------------------------------------------

@dataclass
class AlertCondition:
    class_name: str = ""        # 类名关键字（空 = 任意）
    min_count: int = 1          # 最少命中数量
    min_conf: float = 0.0       # 最低置信度阈值
    # ── 空间约束（可选）────────────────────────────────────────
    roi_polygon: Optional[List] = None   # 多边形电子围栏：[[x,y],...] 归一化
    tripwire:    Optional[List] = None   # 绊线：[[x1,y1],[x2,y2]] 归一化
    mask_zones:  Optional[List] = None   # 盲区列表：[[[x,y],...],...]

@dataclass
class AlertRule:
    id: str
    name: str
    enabled: bool
    condition: AlertCondition
    actions: List[str]          # tts / log / webhook / serial
    tts_text: str = ""
    webhook_url: str = ""
    serial_command: str = ""    # 向串口发送的 HEX 指令
    modbus_action: Optional[dict] = None
    mqtt_action: Optional[dict] = None
    cooldown_sec: float = 10.0
    _last_trigger: Dict[int, float] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: dict) -> "AlertRule":
        cond = d.get("condition", {})
        return cls(
            id=d.get("id", ""),
            name=d.get("name", "未命名规则"),
            enabled=d.get("enabled", True),
            condition=AlertCondition(
                class_name=cond.get("class_name", ""),
                min_count=int(cond.get("min_count", 1)),
                min_conf=float(cond.get("min_conf", 0.0)),
                roi_polygon=cond.get("roi_polygon"),
                tripwire=cond.get("tripwire"),
                mask_zones=cond.get("mask_zones"),
            ),
            actions=d.get("actions", ["log"]),
            tts_text=d.get("tts_text", d.get("name", "")),
            webhook_url=d.get("webhook_url", ""),
            serial_command=d.get("serial_command", ""),
            modbus_action=d.get("modbus_action"),
            mqtt_action=d.get("mqtt_action"),
            cooldown_sec=float(d.get("cooldown_sec", 10.0)),
        )

    def to_dict(self) -> dict:
        cond: dict = {
            "class_name": self.condition.class_name,
            "min_count":  self.condition.min_count,
            "min_conf":   self.condition.min_conf,
        }
        if self.condition.roi_polygon is not None:
            cond["roi_polygon"] = self.condition.roi_polygon
        if self.condition.tripwire is not None:
            cond["tripwire"] = self.condition.tripwire
        if self.condition.mask_zones is not None:
            cond["mask_zones"] = self.condition.mask_zones
        return {
            "id":           self.id,
            "name":         self.name,
            "enabled":      self.enabled,
            "condition":    cond,
            "actions":      self.actions,
            "tts_text":     self.tts_text,
            "webhook_url":  self.webhook_url,
            "serial_command": self.serial_command,
            "modbus_action":  self.modbus_action,
            "mqtt_action":    self.mqtt_action,
            "cooldown_sec":   self.cooldown_sec,
        }


# ---------------------------------------------------------------------------
# 触发事件（传递给 GUI 或其他监听方）
# ---------------------------------------------------------------------------

@dataclass
class AlertEvent:
    rule_id: str
    rule_name: str
    triggered_at: float         # time.time()
    matched_count: int
    matched_classes: List[str]
    actions_executed: List[str]
    cam_id: int = 0             # 触发告警的摄像头 ID


# ---------------------------------------------------------------------------
# 报警规则引擎
# ---------------------------------------------------------------------------

class AlertRuleEngine:
    """
    工控报警规则联动引擎（单例友好，线程安全）。

    使用示例::

        engine = AlertRuleEngine.instance()
        engine.load_rules()

        # 每帧推理后：
        detections = [{"class_name": "no_helmet", "conf": 0.87, ...}]
        events = engine.evaluate(detections)
        for ev in events:
            print(ev.rule_name, ev.matched_count)
    """

    _instance: Optional["AlertRuleEngine"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "AlertRuleEngine":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    # 规则文件默认路径（从 config.yaml 读取可覆盖）
    _DEFAULT_RULES_FILE = "yolov8/config/alert_rules.json"

    def __init__(self, rules_file: Optional[str] = None, cfg: Any = None) -> None:
        self._cfg = cfg
        self._rules: List[AlertRule] = []
        self._lock = threading.Lock()
        self._rules_file = Path(
            rules_file
            or self._get_cfg("alert.rules_file", self._DEFAULT_RULES_FILE)
        )
        self._last_loaded_mtime = 0.0
        # 事件监听回调（GUI 页面注册）
        self._listeners: List[Callable[[AlertEvent], None]] = []
        # 串口句柄（延迟加载）
        self._serial = None
        # NVR 取证切片：是否启用（可通过 enable_nvr() 控制）
        self._nvr_enabled = False
        # 绊线状态追踪：{rule_id: {track_key: prev_center}}
        self._tripwire_states: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def load_rules(self) -> int:
        """从 JSON 文件加载规则，返回已加载数量。"""
        if not self._rules_file.exists():
            self._create_default_rules()

        try:
            with open(self._rules_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            with self._lock:
                self._rules = [AlertRule.from_dict(d) for d in raw]
            try:
                self._last_loaded_mtime = self._rules_file.stat().st_mtime
            except Exception as exc:
                logger.debug(f"[AlertEngine] rule mtime probe failed: file={self._rules_file} error={exc}", exc_info=True)
            logger.info(f"[AlertEngine] 已加载 {len(self._rules)} 条规则")
            return len(self._rules)
        except Exception as exc:
            logger.error(f"[AlertEngine] 加载规则失败: {exc}")
            return 0

    def save_rules(self) -> bool:
        """将当前规则持久化到 JSON 文件。"""
        try:
            self._rules_file.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                data = [r.to_dict() for r in self._rules]
            with open(self._rules_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"[AlertEngine] 规则已保存 → {self._rules_file}")
            return True
        except Exception as exc:
            logger.error(f"[AlertEngine] 保存规则失败: {exc}")
            return False

    def get_rules(self) -> List[AlertRule]:
        with self._lock:
            return list(self._rules)

    def add_rule(self, rule: AlertRule) -> None:
        with self._lock:
            self._rules.append(rule)

    def remove_rule(self, rule_id: str) -> bool:
        with self._lock:
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.id != rule_id]
            return len(self._rules) < before

    def update_rule(self, rule: AlertRule) -> None:
        with self._lock:
            for i, r in enumerate(self._rules):
                if r.id == rule.id:
                    self._rules[i] = rule
                    return
            self._rules.append(rule)

    def enable_nvr(self, enabled: bool = True) -> None:
        """开关 NVR 取证切片功能（默认关闭，由 GUI 手动激活）。"""
        self._nvr_enabled = enabled
        logger.info(f"[AlertEngine] NVR 取证切片: {'ON' if enabled else 'OFF'}")

    def register_listener(self, callback: Callable[[AlertEvent], None]) -> None:
        """注册事件监听器（GUI 用于更新 UI）。"""
        self._listeners.append(callback)

    def evaluate(self, detections: List[dict], cam_id: int = 0) -> List[AlertEvent]:
        """
        对一帧检测结果求值，返回本帧内触发的所有报警事件列表。

        Args:
            detections: List[dict]，每个元素含 "class_name" 和 "conf" 字段。
            cam_id: 视频源/摄像头 ID（用于矩阵弹屏追溯，默认为 0）。
        """
        # --- 热更新检测（零停机即时生效） ---
        try:
            if self._rules_file.exists():
                mtime = self._rules_file.stat().st_mtime
                if mtime > self._last_loaded_mtime + 0.5: # 增加 0.5s 防抖阻尼
                    logger.info(f"[AlertEngine] 检测到规则变化，触发无感热重载 (cam_id={cam_id})")
                    self.load_rules()
        except Exception as exc:
            logger.debug(f"[AlertEngine] hot reload check failed: cam_id={cam_id} file={self._rules_file} error={exc}", exc_info=True)

        events: List[AlertEvent] = []
        now = time.time()

        with self._lock:
            rules_snapshot = list(self._rules)

        for rule in rules_snapshot:
            if not rule.enabled:
                continue
            # 冷却检查（按摄像头通道独立隔离）
            last_t = rule._last_trigger.get(cam_id, 0.0)
            if now - last_t < rule.cooldown_sec:
                continue
            # 条件匹配
            matched = self._match(rule, detections)
            if not matched:
                continue

            # 更新当前摄像头冷却时间戳
            rule._last_trigger[cam_id] = now
            actions_done = self._execute_actions(rule)
            event = AlertEvent(
                rule_id=rule.id,
                rule_name=rule.name,
                triggered_at=now,
                matched_count=len(matched),
                matched_classes=[d["class_name"] for d in matched],
                actions_executed=actions_done,
                cam_id=cam_id,
            )
            # 为 ActionTrigger 挂载联动配置
            event._modbus_action = rule.modbus_action
            event._mqtt_action   = rule.mqtt_action

            events.append(event)
            # 通知监听器
            for cb in self._listeners:
                try:
                    cb(event)
                except Exception as exc:
                    logger.warning(f"[AlertEngine] listener callback failed: rule_id={event.rule_id} cam_id={cam_id} error={exc}", exc_info=True)
            # 异步写入审计日志，并联动 NVR 切片
            self._audit_log_with_nvr(event)

        return events

    def _audit_log_with_nvr(self, event: AlertEvent) -> None:
        """
        异步将报警事件写入 SQLite 审计数据库，
        并在 NVR 序列记录开关打开时自动触发取证切片。
        """
        def _task():
            try:
                import json
                from yolov8.core.audit_logger import AuditLogger, AlertLogRecord
                al = AuditLogger.instance()
                record = AlertLogRecord(
                    rule_id=event.rule_id,
                    rule_name=event.rule_name,
                    triggered_at=event.triggered_at,
                    matched_count=event.matched_count,
                    matched_classes=json.dumps(event.matched_classes, ensure_ascii=False),
                    actions_executed=json.dumps(event.actions_executed, ensure_ascii=False),
                )
                al.log_alert(record)

                # NVR 取证切片
                if self._nvr_enabled:
                    import time as _t
                    _t.sleep(0.1)  # 等待异步队列落库
                    alert_db_id = al.get_last_alert_id()
                    if alert_db_id is not None:
                        try:
                            from yolov8.core.nvr_clipper import NVRClipper
                            clipper = NVRClipper.instance()
                            clipper.trigger_clip(
                                alert_db_id=alert_db_id,
                                rule_id=event.rule_id,
                                rule_name=event.rule_name,
                                triggered_at=event.triggered_at,
                                on_done=al.patch_clip_path,
                            )
                        except Exception as nvr_exc:
                            logger.warning(f"[AlertEngine] NVR 切片触发失败: {nvr_exc}")

                # ── 人机推送通告（NotificationHub）────────────────────
                try:
                    import datetime as _dt
                    from yolov8.core.notification_hub import NotificationHub
                    NotificationHub.instance().send(
                        rule_id=event.rule_id,
                        rule_name=event.rule_name,
                        triggered_at=_dt.datetime.fromtimestamp(
                            event.triggered_at
                        ).strftime("%Y-%m-%d %H:%M:%S"),
                        matched_classes=", ".join(event.matched_classes),
                        clip_path=getattr(event, "clip_path", "（待生成）"),
                    )
                except Exception as notif_exc:
                    logger.debug(f"[AlertEngine] 推送通告失败（非致命）: {notif_exc}")

            except Exception as exc:
                logger.warning(f"[AlertEngine] audit/NVR notification task failed: rule_id={event.rule_id} error={exc}", exc_info=True)

        threading.Thread(target=_task, daemon=True).start()

    # ------------------------------------------------------------------
    # 条件匹配
    # ------------------------------------------------------------------

    def _match(self, rule: AlertRule, detections: List[dict]) -> List[dict]:
        """返回满足规则条件的检测子集（空表示未命中）。

        匹配流程：
        1. 盲区屏蔽：过滤掉落在 mask_zones 内的目标
        2. 类名/置信度过滤
        3. ROI 多边形过滤：目标中心必须在围栏内
        4. 绊线检测：目标轨迹穿越绊线时触发（独立于数量门槛）
        """
        from yolov8.core.roi_geometry import (
            filter_in_mask_zones, filter_outside_roi,
            bbox_center, tripwire_crossed,
        )
        cond = rule.condition

        # ── 1. 盲区屏蔽 ──────────────────────────────────────
        working = filter_in_mask_zones(
            detections, cond.mask_zones or []
        )

        # ── 2. 类名 + 置信度过滤 ──────────────────────────────
        candidates = []
        for d in working:
            cls  = d.get("class_name", "").lower()
            conf = float(d.get("conf", 0.0) or d.get("confidence", 0.0))
            if conf < cond.min_conf:
                continue
            if cond.class_name and cond.class_name.lower() not in cls:
                continue
            candidates.append(d)

        # ── 3. ROI 多边形过滤（若配置了围栏）────────────────
        if cond.roi_polygon:
            # roi_polygon 可以是单个多边形或多边形列表
            polys = cond.roi_polygon
            if polys and not isinstance(polys[0], list):
                polys = [polys]  # 单个多边形包装成列表
            candidates = filter_outside_roi(candidates, polys)

        # ── 4. 绊线穿越检测 ──────────────────────────────────
        if cond.tripwire and len(cond.tripwire) >= 2:
            wire = cond.tripwire          # [[x1,y1],[x2,y2]]
            w_p1 = tuple(wire[0])
            w_p2 = tuple(wire[1])
            state = self._tripwire_states.setdefault(rule.id, {})
            crossed = []
            for d in candidates:
                bbox = d.get("bbox") or d.get("box")
                if bbox is None:
                    continue
                cur_c = bbox_center(bbox)
                # 优先使用 track_id 作为跟踪 Key。无跟踪 ID 时，才降级使用绝对坐标
                track_id = d.get("track_id") or d.get("id")
                if track_id is not None:
                    tkey = f"track_{track_id}"
                else:
                    tkey = f"{round(cur_c[0],2)}_{round(cur_c[1],2)}"
                prev_c = state.get(tkey)
                if prev_c is not None and tripwire_crossed(
                    prev_c, cur_c, w_p1, w_p2
                ):
                    crossed.append(d)
                state[tkey] = cur_c
            # 绊线模式：有穿越即触发（忽略 min_count 门槛）
            if crossed:
                return crossed
            # 更新完状态后，若无穿越则不触发
            return []

        # ── 常规数量门槛 ──────────────────────────────────────
        return candidates if len(candidates) >= cond.min_count else []

    # ------------------------------------------------------------------
    # 动作执行器
    # ------------------------------------------------------------------

    def _execute_actions(self, rule: AlertRule) -> List[str]:
        done: List[str] = []
        for action in rule.actions:
            try:
                if action == "log":
                    logger.warning(f"[ALERT] {rule.name}")
                    done.append("log")
                elif action == "tts":
                    self._do_tts(rule.tts_text or rule.name)
                    done.append("tts")
                elif action == "webhook":
                    self._do_webhook(rule)
                    done.append("webhook")
                elif action == "serial":
                    self._do_serial(rule.serial_command)
                    done.append("serial")
                elif action == "modbus":
                    self._do_modbus(rule)
                    done.append("modbus")
                elif action == "mqtt":
                    self._do_mqtt(rule)
                    done.append("mqtt")
            except Exception as exc:
                logger.debug(f"[AlertEngine] 动作 {action} 执行失败: {exc}")
        return done

    def _do_modbus(self, rule: AlertRule) -> None:
        """联动 Modbus 写入指令。"""
        if not rule.modbus_action:
            return
        try:
            from yolov8.core.action_trigger import ActionTrigger, ModbusAction
            trigger = ActionTrigger.instance(cfg=self._cfg)
            action_obj = ModbusAction.from_dict(rule.modbus_action)
            # 异步非阻塞下发指令，保证主推理线程零延迟
            threading.Thread(
                target=trigger.dispatch_modbus,
                args=(action_obj,),
                daemon=True,
                name="AlertRuleModbusAction"
            ).start()
        except Exception as exc:
            logger.debug(f"[AlertEngine] Modbus 执行失败: {exc}")

    def _do_mqtt(self, rule: AlertRule) -> None:
        """联动 MQTT 消息发布。"""
        if not rule.mqtt_action:
            return
        try:
            from yolov8.core.action_trigger import ActionTrigger, MQTTAction
            trigger = ActionTrigger.instance(cfg=self._cfg)
            action_obj = MQTTAction.from_dict(rule.mqtt_action)
            extra = {
                "rule_id": rule.id,
                "rule_name": rule.name,
                "ts": time.time()
            }
            threading.Thread(
                target=trigger.dispatch_mqtt,
                args=(action_obj, extra),
                daemon=True,
                name="AlertRuleMQTTAction"
            ).start()
        except Exception as exc:
            logger.debug(f"[AlertEngine] MQTT 发布失败: {exc}")

    def _do_tts(self, text: str) -> None:
        """通过 TTS 插件播报语音。"""
        try:
            from yolov8.plugins.tts import TTSPlugin
            tts = TTSPlugin(cfg=self._cfg)
            threading.Thread(target=tts.speak, args=(text,), daemon=True).start()
        except Exception as exc:
            logger.debug(f"[AlertEngine] TTS 失败: {exc}")

    def _do_webhook(self, rule: AlertRule) -> None:
        """向 Webhook URL 发送 POST 请求。"""
        import urllib.request
        url = rule.webhook_url
        if not url:
            return
        payload = json.dumps({
            "rule_id": rule.id,
            "rule_name": rule.name,
            "ts": time.time(),
        }).encode()
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        timeout = float(self._get_cfg("alert.webhook_timeout_sec", 3.0))
        def _post():
            try:
                urllib.request.urlopen(req, timeout=timeout)
            except Exception as exc:
                logger.debug(f"[AlertEngine] Webhook 请求失败: {exc}")
        threading.Thread(target=_post, daemon=True).start()

    def _do_serial(self, hex_cmd: str) -> None:
        """向已配置串口发送 HEX 命令（如 'FF 01 00'）。"""
        if not hex_cmd:
            return
        try:
            import serial
            port = str(self._get_cfg("alert.serial_port", "") or "")
            baud  = int(self._get_cfg("alert.serial_baud", 9600))
            timeout = float(self._get_cfg("alert.serial_timeout_sec", 1.0))
            if not port:
                logger.debug("[AlertEngine] serial action skipped because alert.serial_port is empty")
                return
            if self._serial is None or not self._serial.is_open:
                self._serial = serial.Serial(port, baud, timeout=timeout)
            cmd = bytes.fromhex(hex_cmd.replace(" ", ""))
            self._serial.write(cmd)
        except Exception as exc:
            logger.debug(f"[AlertEngine] 串口发令失败: {exc}")

    # ------------------------------------------------------------------
    # 工厂方法：默认规则
    # ------------------------------------------------------------------

    def _create_default_rules(self) -> None:
        """若规则文件不存在，自动生成一套典型工业场景示例规则。"""
        defaults = [
            {
                "id": "rule_001",
                "name": "未戴安全帽报警",
                "enabled": True,
                "condition": {"class_name": "no_helmet", "min_count": 1, "min_conf": 0.40},
                "actions": ["tts", "log"],
                "tts_text": "警告！检测到未戴安全帽人员，请立即整改！",
                "cooldown_sec": 15,
            },
            {
                "id": "rule_002",
                "name": "火焰检测告警",
                "enabled": True,
                "condition": {"class_name": "fire", "min_count": 1, "min_conf": 0.50},
                "actions": ["tts", "log", "webhook"],
                "tts_text": "紧急警报！检测到火焰，请立即启动应急预案！",
                "webhook_url": "",
                "cooldown_sec": 10,
            },
            {
                "id": "rule_003",
                "name": "未经授权车辆入侵",
                "enabled": False,
                "condition": {"class_name": "car", "min_count": 1, "min_conf": 0.60},
                "actions": ["log"],
                "cooldown_sec": 30,
            },
        ]
        self._rules_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self._rules_file, "w", encoding="utf-8") as f:
            json.dump(defaults, f, ensure_ascii=False, indent=2)
        with self._lock:
            self._rules = [AlertRule.from_dict(d) for d in defaults]
        logger.info(f"[AlertEngine] 已生成默认规则文件: {self._rules_file}")

    def _get_cfg(self, key: str, default: Any) -> Any:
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
                if "." in key:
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
                    if curr is not None:
                        val = curr
            return val if val is not None else default
        except Exception as exc:
            logger.debug(f"[AlertEngine] config lookup failed: key={key} error={exc}", exc_info=True)
            return default


__all__ = ["AlertRuleEngine", "AlertRule", "AlertCondition", "AlertEvent"]
