#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/radar_alarm_controller.py — 3D越界警报手势语音联动控制器

职责：
  1. 从全局配置中动态加载警报参数，杜绝硬编码参数。
  2. 监听 3D 测距/雷达目标列表，判定是否有危险类别侵入警戒区。
  3. 联动语音插件 TTS 播报警报内容，应用自适应时间戳进行 cooldown 冷却消峰。
  4. 整合手势识别信号槽，提供紧急消音/重置的底层联动入口。
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from yolov8.utils.common.env_config import ConfigManager
from yolov8.plugins.tts import TTSPlugin

logger = logging.getLogger(__name__)


class RadarAlarmController:
    """越界-手势-语音三位一体联动控制器"""

    _instance: Optional["RadarAlarmController"] = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls, cfg: Optional[ConfigManager] = None) -> "RadarAlarmController":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            return cls._instance

    @classmethod
    def _reset(cls) -> None:
        """重置单例实例（主要用于单元测试隔离）"""
        with cls._lock:
            cls._instance = None

    def __init__(self, cfg: Optional[ConfigManager] = None) -> None:
        self.cfg = cfg if cfg is not None else ConfigManager()
        
        # 1. 从配置文件读取联动控制参数，完全避免硬编码
        self.enabled = self.cfg.get("plugins.alarm_linkage.enabled", True)
        self.warning_dist_m = float(self.cfg.get("plugins.alarm_linkage.warning_dist_m", 2.5))
        self.warning_classes = self.cfg.get("plugins.alarm_linkage.warning_classes", ["person", "forklift"])
        self.tts_cooldown_sec = float(self.cfg.get("plugins.alarm_linkage.tts_cooldown_sec", 5.0))
        self.mute_gesture = self.cfg.get("plugins.alarm_linkage.mute_gesture", "open_palm")
        self.modbus_action = self.cfg.get("plugins.alarm_linkage.modbus_action")
        self.mqtt_action = self.cfg.get("plugins.alarm_linkage.mqtt_action")

        # 2. 状态控制变量
        self.muted = False
        self.last_tts_time = 0.0
        
        # 3. 初始化并拉起 TTS 语音服务
        self.tts_plugin = TTSPlugin(self.cfg)
        try:
            self.tts_plugin.start()
        except Exception as e:
            logger.warning(f"[RadarAlarm] TTS 插件拉起失败 (可优雅降级): {e}")

    def update_detections_3d(self, detections_3d: List[Dict[str, Any]]) -> None:
        """
        每帧调用：输入带有 3D 世界坐标的物体检测列表，判定是否触发语音告警
        """
        if not self.enabled:
            return

        active_violations = []
        
        for det in detections_3d:
            # 过滤插值帧 (插值轨迹目标不触发越界警报，防止跳变抖动)
            if det.get("is_interpolated"):
                continue

            # 过滤危险物体类别 (不区分大小写以提升容错性)
            cls_name = det.get("class_name", "")
            lower_classes = [c.lower() for c in self.warning_classes]
            if cls_name.lower() not in lower_classes:
                continue
                
            # 提取 3D 世界坐标中的深度（Z轴）
            pos_3d = det.get("position_3d")
            if not pos_3d:
                continue
                
            z_m = pos_3d.get("z_m")
            if z_m is None:
                continue
                
            # 判定越界：如果小于设定警报距离，记录为越界
            if z_m <= self.warning_dist_m:
                x_m = pos_3d.get("x_m", 0.0)
                active_violations.append((cls_name, x_m, z_m))

        if not active_violations:
            # 当前帧无危险，若已被手动消音，自动恢复静音保护以备下一次警报
            if self.muted:
                self.muted = False
            return

        # 若已处于静音状态，拦截本次报警播报与硬件联动
        if self.muted:
            return

        # 触发语音播报与硬件联动 (添加 cooldown 防重入控制，以免发生爆音与网络阻塞)
        now = time.time()
        if now - self.last_tts_time >= self.tts_cooldown_sec:
            # 组织播报文本（选择距离最近的目标播报）
            active_violations.sort(key=lambda item: item[2])
            cls_name, x_m, z_m = active_violations[0]
            
            text = f"警告！检测到 {cls_name} 侵入危险警戒区，距离 {z_m:.1f} 米！"
            logger.warning(f"[RadarAlarm] ⚠️ {text}")
            
            # 异步非阻塞播报，防止卡死推理流
            threading.Thread(
                target=self._announce,
                args=(text,),
                daemon=True,
                name="RadarAlarmAnnounce"
            ).start()
            self.last_tts_time = now

            # 联动工控物理 PLC (Modbus) 与 MQTT
            self._trigger_industrial_actions(active_violations)

    def handle_gesture(self, gesture: str) -> None:
        """
        手势输入联动槽：接收手势引擎的识别信号
        """
        if not self.enabled:
            return
            
        logger.info(f"[RadarAlarm] 接收到手势交互输入: {gesture}")
        if gesture == self.mute_gesture:
            if not self.muted:
                self.muted = True
                logger.info(f"[RadarAlarm] 🔕 已触发手势紧急消音 ({self.mute_gesture})，清除当前告警")
                # 播放消音提示
                threading.Thread(
                    target=self._announce,
                    args=("已接收手势消音指令，警报静音",),
                    daemon=True,
                    name="RadarAlarmAnnounceMute"
                ).start()

                # 手势联动：物理复位清除 PLC 报警
                self._clear_industrial_alerts()
            else:
                logger.info("[RadarAlarm] 当前已经处于静音状态，无需重复静音")

    def _trigger_industrial_actions(self, violations: List[Tuple[str, float, float]]) -> None:
        try:
            from yolov8.core.action_trigger import ActionTrigger
            from yolov8.core.alert_rule_engine import AlertEvent
            
            if self.modbus_action or self.mqtt_action:
                trigger = ActionTrigger.instance(cfg=self.cfg)
                classes = [item[0] for item in violations]
                event = AlertEvent(
                    rule_id="radar_3d_violation",
                    rule_name="3D全息雷达越界报警",
                    triggered_at=time.time(),
                    matched_count=len(violations),
                    matched_classes=classes,
                    actions_executed=["modbus" if self.modbus_action else "", "mqtt" if self.mqtt_action else ""],
                    cam_id=0
                )
                event._modbus_action = self.modbus_action
                event._mqtt_action = self.mqtt_action
                trigger.on_alert_event(event)
        except Exception as e:
            logger.warning(f"[RadarAlarm] 联动工控硬件失败 (可优雅降级): {e}")

    def _clear_industrial_alerts(self) -> None:
        try:
            from yolov8.core.action_trigger import ActionTrigger, ModbusAction
            
            if self.modbus_action:
                trigger = ActionTrigger.instance(cfg=self.cfg)
                reset_action = dict(self.modbus_action)
                original_value = reset_action.get("value", True)
                if isinstance(original_value, bool):
                    reset_action["value"] = False
                elif isinstance(original_value, (int, float)):
                    reset_action["value"] = 0
                else:
                    reset_action["value"] = False
                
                action_obj = ModbusAction.from_dict(reset_action)
                # 异步发送清除指令
                threading.Thread(
                    target=trigger.dispatch_modbus,
                    args=(action_obj,),
                    daemon=True,
                    name="RadarAlarmModbusMute"
                ).start()
                logger.info(f"[RadarAlarm] 已向 ActionTrigger 投递 PLC 报警复位指令: val={reset_action['value']}")
        except Exception as e:
            logger.warning(f"[RadarAlarm] 手势消音 PLC 物理复位失败: {e}")

    def _announce(self, text: str) -> None:
        try:
            self.tts_plugin.speak(text)
        except Exception as e:
            logger.debug(f"[RadarAlarm] TTS 语音合成失败: {e}")


__all__ = ["RadarAlarmController"]
