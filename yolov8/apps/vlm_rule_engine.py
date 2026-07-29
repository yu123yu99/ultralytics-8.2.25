#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/vlm_rule_engine.py — VLM 视觉推理联动引擎

职责：
  - 为 AlertRuleEngine 提供 VLM 二次核验能力
  - 支持用户通过自然语言描述复杂联动条件（如"检测到未戴安全帽且吊钩正在移动"）
  - 基于 VLM 语义分析结果决定是否执行 Modbus / MQTT 工业动作
  - 全程异步执行，不阻塞实时推理主线程
  - 严禁引入任何 Qt/GUI 依赖

设计说明：
  VLM 规则是普通 AlertRule 的"超集"扩展——在基础条件命中后，
  追加一次 VLM 图像语义分析作为第二道门槛，只有两道门槛都通过才执行工业动作。

使用示例::

    engine = VLMRuleEngine()
    engine.register_rule(VLMRule(
        rule_id="vlm_001",
        base_class="no_helmet",
        vlm_prompt="图中是否有工人在高空作业区域且未佩戴安全帽？只回答是或否。",
        expected_keyword="是",
        industrial_actions=[
            {"type": "modbus", "host": "192.168.1.200", "address": 40, "value": 1},
        ],
    ))
    engine.evaluate(frame_path="snap.jpg", detections=[...], cam_id=0)
"""

from __future__ import annotations

import logging
import numpy as np
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any

from yolov8.core.protocol_runtime_config import (
    load_runtime_config,
    modbus_defaults,
    mqtt_defaults,
)
from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)


# ── VLM 规则数据结构 ──────────────────────────────────────────────────────────


@dataclass
class VLMRule:
    """VLM 视觉推理规则。"""

    rule_id: str
    name: str = "未命名VLM规则"
    enabled: bool = True

    # ── 第一道门：基础 YOLO 检测条件 ─────────────────────────────
    base_class: str = ""  # 触发类名关键字（空 = 任意检测到目标即触发）
    base_min_conf: float = 0.40  # 最低置信度

    # ── 第二道门：VLM 语义核验 ────────────────────────────────────
    vlm_prompt: str = "描述图中的异常情况。"
    expected_keyword: str = "是"  # VLM 回答中必须包含的关键词（大小写不敏感）

    # ── 提示词动态参数 ──────────────────────────────────────────────
    prompt_kwargs: Dict[str, Any] = field(default_factory=dict)

    # ── 命中后执行的工业动作 ──────────────────────────────────────
    # 格式示例:
    # {"type": "modbus", "host": "192.168.1.200", "port": 502,
    #  "unit_id": 1, "address": 40, "value": 1}
    # {"type": "mqtt", "topic": "factory/alert", "payload": "STOP"}
    # {"type": "tts", "text": "警告！VLM 确认危险行为！"}
    # {"type": "webhook", "url": "http://localhost:9000/vlm_alert"}
    industrial_actions: List[Dict[str, Any]] = field(default_factory=list)

    cooldown_sec: float = 30.0
    _last_trigger: float = field(default=0.0, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "enabled": self.enabled,
            "base_class": self.base_class,
            "base_min_conf": self.base_min_conf,
            "vlm_prompt": self.vlm_prompt,
            "prompt_kwargs": self.prompt_kwargs,
            "expected_keyword": self.expected_keyword,
            "industrial_actions": self.industrial_actions,
            "cooldown_sec": self.cooldown_sec,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VLMRule":
        try:
            from yolov8.utils.config import get_config

            cfg = get_config()
        except Exception:
            cfg = None

        def g(key, default):
            if cfg is None:
                return default
            try:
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
                return curr if curr is not None else default
            except Exception:
                return default

        default_min_conf = float(g("vlm_rule_engine.default_min_conf", 0.40))
        default_prompt = str(
            g("vlm_rule_engine.default_prompt", "描述图中的异常情况。")
        )
        default_keyword = str(g("vlm_rule_engine.default_keyword", "是"))
        default_cooldown = float(g("vlm_rule_engine.default_cooldown_sec", 30.0))

        return cls(
            rule_id=d.get("rule_id", ""),
            name=d.get("name", "未命名VLM规则"),
            enabled=d.get("enabled", True),
            base_class=d.get("base_class", ""),
            base_min_conf=float(d.get("base_min_conf", default_min_conf)),
            vlm_prompt=d.get("vlm_prompt", default_prompt),
            prompt_kwargs=d.get("prompt_kwargs", {}),
            expected_keyword=d.get("expected_keyword", default_keyword),
            industrial_actions=d.get("industrial_actions", []),
            cooldown_sec=float(d.get("cooldown_sec", default_cooldown)),
        )


# ── VLM 评估结果 ──────────────────────────────────────────────────────────────


@dataclass
class VLMEvalResult:
    """VLM 规则评估结果（供日志/GUI 消费）。"""

    rule_id: str
    rule_name: str
    triggered_at: float
    vlm_response: str
    keyword_matched: bool
    actions_executed: List[str]
    cam_id: int = 0


# ── VLM 规则引擎 ──────────────────────────────────────────────────────────────


class VLMRuleEngine:
    """
    VLM 视觉推理联动引擎（线程安全，单例友好）。

    工作流程：
      1. 每帧推理后，evaluate() 被调用，传入当前帧截图路径 + YOLO 检测列表
      2. 遍历所有已注册 VLMRule，对通过"第一道门"的规则异步启动 VLM 二次核验
      3. VLM 回答中包含 expected_keyword → 执行工业动作（Modbus/MQTT/TTS/Webhook）
      4. 评估结果通过回调通知外部（GUI/审计日志）
    """

    _instance: Optional["VLMRuleEngine"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "VLMRuleEngine":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(self, cfg=None) -> None:
        self._cfg = load_runtime_config(cfg)
        if self._cfg is None:
            try:
                from yolov8.utils.config import get_config

                self._cfg = get_config()
            except Exception as exc:
                logger.debug("Unable to load VLM configuration: %s", exc)
        self._modbus_defaults = modbus_defaults(self._cfg)
        self._mqtt_defaults = mqtt_defaults(self._cfg)
        self._rules: List[VLMRule] = []
        self._lock = threading.Lock()
        self._listeners: List[Callable[[VLMEvalResult], None]] = []
        self._listeners_lock = threading.Lock()
        # VLM 管理器（延迟加载，避免堵塞主线程启动）
        self._vlm: Optional[Any] = None
        self._vlm_lock = threading.Lock()
        # 懒加载线程池，防止瞬间并发网络请求压爆 API
        self._executor = None
        self._executor_lock = threading.Lock()

        # 并发队列任务控制
        self._pending_tasks_count = 0
        self._pending_tasks_lock = threading.Lock()

        # 决策去重缓存与锁，防止高并发下对同一摄像头和规则发起重复调用
        self._decision_cache: Dict[str, tuple[float, bool, str]] = {}
        self._cache_lock = threading.Lock()

        logger.info("[VLMRuleEngine] 初始化完成，等待 VLM 后端接入")

    # ------------------------------------------------------------------
    # 规则管理
    # ------------------------------------------------------------------

    def register_rule(self, rule: VLMRule) -> None:
        with self._lock:
            # 若已存在同 ID 规则则覆盖
            self._rules = [r for r in self._rules if r.rule_id != rule.rule_id]
            self._rules.append(rule)
        logger.info(f"[VLMRuleEngine] 规则已注册: {rule.rule_id} — {rule.name}")

    def remove_rule(self, rule_id: str) -> bool:
        with self._lock:
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.rule_id != rule_id]
            return len(self._rules) < before

    def get_rules(self) -> List[VLMRule]:
        with self._lock:
            return list(self._rules)

    def register_listener(self, cb: Callable[[VLMEvalResult], None]) -> None:
        """注册结果监听器（GUI 页面可在此接收评估结果）。"""
        with self._listeners_lock:
            self._listeners.append(cb)

    def _get_executor(self):
        """延迟加载并发线程池，防止瞬间并发网络请求压爆 API。"""
        with self._executor_lock:
            if self._executor is None:
                from concurrent.futures import ThreadPoolExecutor

                max_workers = 3
                if self._cfg:
                    try:
                        max_workers = int(self._cfg.get("vlm.max_workers", 3))
                    except Exception as exc:
                        logger.warning("Invalid VLM worker count; using default: %s", exc)
                self._executor = ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="VLMVerify"
                )
                logger.info(
                    f"[VLMRuleEngine] 已初始化并发线程池，最大并发数: {max_workers}"
                )
            return self._executor

    # ------------------------------------------------------------------
    # 核心评估入口
    # ------------------------------------------------------------------

    def evaluate(
        self,
        frame_path: Optional[str] = None,
        detections: List[dict] = None,
        cam_id: int = 0,
        frame_image: Optional[np.ndarray] = None,
    ) -> None:
        """
        对一帧检测结果进行 VLM 联动评估（异步，不阻塞调用方）。

        Args:
            frame_path: 当前帧截图路径（可选，若提供则作为核验输入）
            detections: YOLO 检测结果列表，每项含 class_name / conf
            cam_id: 摄像头 ID
            frame_image: 内存级图像 ndarray（优先，若提供则在后台异步保存，实现主线程 0ms 阻塞）
        """
        # 定期清理缓存以避免 7x24 小时运行下的内存泄露
        self._clean_decision_cache()
        now = time.time()
        with self._lock:
            rules = [r for r in self._rules if r.enabled]

        # 冷却与第一道门快速过滤，减少不需要的并发任务提交
        rules_to_run = []
        for rule in rules:
            if now - rule._last_trigger < rule.cooldown_sec:
                continue
            if not self._first_gate(rule, detections):
                continue
            rules_to_run.append(rule)

        if not rules_to_run:
            return

        # 队列积压控制
        max_pending = 3
        if self._cfg:
            try:
                max_pending = int(self._cfg.get("vlm.max_pending_tasks", 3))
            except Exception as exc:
                logger.warning("Invalid VLM pending-task limit; using default: %s", exc)

        with self._pending_tasks_lock:
            if self._pending_tasks_count >= max_pending:
                logger.warning(
                    f"[VLMRuleEngine] 当前挂起 VLM 任务数 {self._pending_tasks_count} 达到上限 {max_pending}，"
                    f"对当前帧执行丢帧抛弃，保障主线程实时运行。"
                )
                return

        # 并发任务提交
        for rule in rules_to_run:
            rule._last_trigger = now  # 乐观锁定冷却

            with self._pending_tasks_lock:
                self._pending_tasks_count += 1

            # 如果提供内存图像，执行深度拷贝，确保数据线程安全，避免后台异步写图片时主线程仍在修改
            copied_image = frame_image.copy() if frame_image is not None else None

            try:
                executor = self._get_executor()
                executor.submit(
                    self._vlm_verify_and_act, rule, frame_path, cam_id, copied_image
                )
            except Exception as e:
                with self._pending_tasks_lock:
                    self._pending_tasks_count = max(0, self._pending_tasks_count - 1)
                logger.error(
                    f"[VLMRuleEngine] 提交 VLM 异步核验任务失败: {e}", exc_info=True
                )

    # ------------------------------------------------------------------
    # 内部：两道门逻辑
    # ------------------------------------------------------------------

    def _first_gate(self, rule: VLMRule, detections: List[dict]) -> bool:
        """第一道门：基础 YOLO 类名 + 置信度过滤。"""
        for d in detections:
            cls = d.get("class_name", "").lower()
            conf = float(d.get("conf", 0.0) or d.get("confidence", 0.0))
            if conf < rule.base_min_conf:
                continue
            if rule.base_class and rule.base_class.lower() not in cls:
                continue
            return True
        return False

    def _vlm_verify_and_act(
        self,
        rule: VLMRule,
        frame_path: Optional[str],
        cam_id: int,
        frame_image: Optional[np.ndarray] = None,
    ) -> None:
        """第二道门：VLM 语义核验，通过则执行工业动作。"""
        vlm_response = ""
        keyword_matched = False
        actions_done: List[str] = []

        # 检查决策去重缓存，在进入磁盘和API网络层之前先进行拦截
        cache_key = f"{cam_id}_{rule.rule_id}"
        dedup_sec = 5.0
        if self._cfg:
            try:
                dedup_sec = float(self._cfg.get("vlm.deduplication_cooldown_sec", 5.0))
            except Exception as exc:
                logger.warning("Invalid VLM deduplication cooldown; using default: %s", exc)

        with self._cache_lock:
            if cache_key in self._decision_cache:
                last_time, last_matched, last_response = self._decision_cache[cache_key]
                if time.time() - last_time < dedup_sec:
                    logger.info(
                        f"[VLMRuleEngine] 缓存命中: 规则 {rule.rule_id} 在摄像头 {cam_id} 的最近决策尚在去重冷却期内 ({dedup_sec}s)。"
                        f"直接复用最近的 VLM 核验判定: matched={last_matched}"
                    )
                    vlm_response = last_response + " (复用去重缓存决策)"
                    keyword_matched = last_matched

                    # 释放挂起任务数
                    with self._pending_tasks_lock:
                        self._pending_tasks_count = max(
                            0, self._pending_tasks_count - 1
                        )

                    if keyword_matched:
                        actions_done = self._execute_industrial_actions(rule)

                    # 通知监听器并直接返回
                    result = VLMEvalResult(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        triggered_at=time.time(),
                        vlm_response=vlm_response,
                        keyword_matched=keyword_matched,
                        actions_executed=actions_done,
                        cam_id=cam_id,
                    )
                    with self._listeners_lock:
                        listeners_copy = list(self._listeners)
                    for cb in listeners_copy:
                        try:
                            cb(result)
                        except Exception as exc:
                            logger.exception("VLM verification callback failed: %s", exc)
                    return

        conservative_fallback = True
        retry_max_attempts = 3
        retry_initial_delay_sec = 0.5
        retry_backoff_factor = 2.0
        fallback_triggered = False

        if self._cfg:
            try:
                conservative_fallback = bool(
                    self._cfg.get("vlm.conservative_fallback_on_failure", True)
                )
                retry_max_attempts = int(self._cfg.get("vlm.retry_max_attempts", 3))
                retry_initial_delay_sec = float(
                    self._cfg.get("vlm.retry_initial_delay_sec", 0.5)
                )
                retry_backoff_factor = float(
                    self._cfg.get("vlm.retry_backoff_factor", 2.0)
                )
            except Exception as exc:
                logger.warning("Invalid VLM retry configuration; using defaults: %s", exc)

        is_temp_file = False
        target_path = frame_path

        try:
            # 异步线程写入，消减主推理线程的磁盘写压力
            if frame_image is not None:
                import uuid
                import cv2

                temp_dir = Path("temp")
                temp_dir.mkdir(parents=True, exist_ok=True)
                unique_name = f"vlm_verify_{uuid.uuid4().hex}.jpg"
                target_path = str((temp_dir / unique_name).resolve())

                success = cv2.imwrite(target_path, frame_image)
                if not success:
                    raise RuntimeError(f"无法将内存图像写入临时路径: {target_path}")
                is_temp_file = True

            if not target_path or not Path(target_path).exists():
                logger.debug(f"[VLMRuleEngine] 截图路径不存在: {target_path}")
                return

            # 引入并使用 VLM 提示词模板管理器渲染 Prompt
            from yolov8.vlm.prompt_templates import VLMPromptTemplateManager

            rendered_prompt = VLMPromptTemplateManager.instance(self._cfg).render(
                rule.vlm_prompt, **rule.prompt_kwargs
            )

            logger.info(
                f"[VLMRuleEngine] 规则 {rule.rule_id} 触发 VLM 核验: "
                f"prompt='{rendered_prompt[:40]}...'"
            )
            event_bus.publish(
                "SYSTEM_OP",
                {
                    "action": "VLM_TRIGGER",
                    "status": "triggered",
                    "message": f"VLM: Rule {rule.rule_id} triggered. Prompt: {rendered_prompt[:40]}...",
                    "params": {
                        "rule_id": rule.rule_id,
                        "prompt": rendered_prompt,
                        "cam_id": cam_id,
                    },
                },
                sender="VLMRuleEngine",
            )

            # 懒加载 VLM 管理器
            vlm = self._get_vlm()
            if vlm is None:
                raise RuntimeError("VLM 懒加载返回 None")

            from yolov8.vlm.vlm_manager import MockBackend

            is_mock = isinstance(vlm.backend, MockBackend)

            if is_mock and conservative_fallback:
                vlm_response = "[网络不可达/本地VLM不可用] 拒绝使用 Mock 模拟，触发保守型安全报警兜底。"
                keyword_matched = True
                fallback_triggered = True
                logger.warning(f"[VLMRuleEngine] {vlm_response}")
            else:
                last_err_msg = ""
                for attempt in range(retry_max_attempts):
                    try:
                        vlm_response = vlm.analyze(target_path, rendered_prompt)

                        # 判断返回结果中是否包含失败标识
                        is_failed = (
                            "API 调用失败" in vlm_response
                            or "Error" in vlm_response
                            or "[Mock]" in vlm_response
                        )
                        if is_failed:
                            raise RuntimeError(vlm_response)
                        break
                    except Exception as e:
                        last_err_msg = str(e)
                        if attempt < retry_max_attempts - 1:
                            delay = retry_initial_delay_sec * (
                                retry_backoff_factor**attempt
                            )
                            logger.warning(
                                f"[VLMRuleEngine] 规则 {rule.rule_id} 第 {attempt + 1} 次核验失败: {e}。将在 {delay:.2f}s 后进行指数退避重试..."
                            )
                            time.sleep(delay)
                        else:
                            raise RuntimeError(
                                f"VLM 请求在重试 {retry_max_attempts} 次后依然失败。最后一次错误: {last_err_msg}"
                            ) from e

                keyword_matched = rule.expected_keyword.lower() in vlm_response.lower()

            # 写入决策缓存
            with self._cache_lock:
                self._decision_cache[f"{cam_id}_{rule.rule_id}"] = (
                    time.time(),
                    keyword_matched,
                    vlm_response,
                )

            logger.info(
                f"[VLMRuleEngine] 规则 {rule.rule_id} VLM 结果: "
                f"response='{vlm_response[:60]}...', matched={keyword_matched}"
            )
            if keyword_matched:
                if fallback_triggered:
                    actions_done = self._execute_fallback_actions(rule)
                else:
                    actions_done = self._execute_industrial_actions(rule)

            event_bus.publish(
                "DETECTION_OP",
                {
                    "action": "VLM_DECISION",
                    "status": "success",
                    "message": f"VLM: Rule {rule.rule_id} evaluated. Response: {vlm_response[:40]}... Matched={keyword_matched}.",
                    "params": {
                        "rule_id": rule.rule_id,
                        "response": vlm_response,
                        "keyword_matched": keyword_matched,
                        "actions_executed": actions_done,
                        "cam_id": cam_id,
                    },
                },
                sender="VLMRuleEngine",
            )

        except Exception as exc:
            logger.error(
                f"[VLMRuleEngine] 规则 {rule.rule_id} VLM 核验异常: {exc}",
                exc_info=True,
            )
            if conservative_fallback:
                vlm_response = f"[网络与模型异常/VLM核验崩溃] 触发保守型安全报警兜底。异常信息: {exc}"
                keyword_matched = True
                logger.warning(f"[VLMRuleEngine] {vlm_response}")
                try:
                    actions_done = self._execute_fallback_actions(rule)
                except Exception as act_exc:
                    logger.error(f"[VLMRuleEngine] 兜底报警动作执行失败: {act_exc}")
                event_bus.publish(
                    "SECURITY_ALERT",
                    {
                        "action": "VLM_FALLBACK_TRIGGERED",
                        "severity": "CRITICAL",
                        "message": f"VLM: Rule {rule.rule_id} fallback triggered. Error: {exc}",
                        "params": {
                            "rule_id": rule.rule_id,
                            "error": str(exc),
                            "actions_executed": actions_done,
                        },
                    },
                    sender="VLMRuleEngine",
                )

        finally:
            # 释放挂起任务数
            with self._pending_tasks_lock:
                self._pending_tasks_count = max(0, self._pending_tasks_count - 1)

            # 防爆盘物理删除截图（仅限引擎生成的临时文件）
            if is_temp_file and target_path and Path(target_path).exists():
                try:
                    import os

                    os.remove(target_path)
                    logger.debug(
                        f"[VLMRuleEngine] 已物理清理临时核验截图: {target_path}"
                    )
                except Exception as cleanup_exc:
                    logger.debug(f"[VLMRuleEngine] 清理临时核验截图失败: {cleanup_exc}")

            # 通知监听器
            result = VLMEvalResult(
                rule_id=rule.rule_id,
                rule_name=rule.name,
                triggered_at=time.time(),
                vlm_response=vlm_response,
                keyword_matched=keyword_matched,
                actions_executed=actions_done,
                cam_id=cam_id,
            )
            with self._listeners_lock:
                listeners_copy = list(self._listeners)
            for cb in listeners_copy:
                try:
                    cb(result)
                except Exception as exc:
                    logger.debug(f"[VLMRuleEngine] 监听器回调异常: {exc}")

    # ------------------------------------------------------------------
    # 内部：工业动作执行器
    # ------------------------------------------------------------------

    def _execute_industrial_actions(self, rule: VLMRule) -> List[str]:
        """执行 VLM 核验通过后的工业动作列表。"""
        done: List[str] = []
        for action in rule.industrial_actions:
            atype = action.get("type", "")
            try:
                if atype == "modbus":
                    self._do_modbus(action)
                    done.append(f"modbus:{action.get('address')}")
                elif atype == "mqtt":
                    self._do_mqtt(action)
                    done.append(f"mqtt:{action.get('topic')}")
                elif atype == "tts":
                    self._do_tts(action.get("text", rule.name))
                    done.append("tts")
                elif atype == "webhook":
                    self._do_webhook(action, rule)
                    done.append(f"webhook:{action.get('url', '')[:30]}")
                else:
                    logger.debug(f"[VLMRuleEngine] 未知动作类型: {atype}")
            except Exception as exc:
                logger.error(f"[VLMRuleEngine] 动作 {atype} 执行失败: {exc}")
        logger.info(f"[VLMRuleEngine] 规则 {rule.rule_id} 工业动作已执行: {done}")
        return done

    def _fallback_allowed_action_types(self) -> set[str]:
        raw = None
        if self._cfg:
            try:
                raw = self._cfg.get("vlm.fallback_allowed_action_types", None)
            except Exception:
                raw = None
        if raw is None:
            return {"tts", "webhook"}
        if isinstance(raw, str):
            return {item.strip().lower() for item in raw.split(",") if item.strip()}
        try:
            return {str(item).strip().lower() for item in raw if str(item).strip()}
        except TypeError:
            return {"tts", "webhook"}

    def _fallback_safe_rule(self, rule: VLMRule) -> VLMRule:
        allowed = self._fallback_allowed_action_types()
        safe_actions = [
            action
            for action in rule.industrial_actions
            if str(action.get("type", "")).strip().lower() in allowed
        ]
        if len(safe_actions) != len(rule.industrial_actions):
            logger.warning(
                "[VLMRuleEngine] Conservative fallback filtered unsafe industrial actions: "
                "allowed=%s dropped=%s",
                sorted(allowed),
                len(rule.industrial_actions) - len(safe_actions),
            )
        return replace(rule, industrial_actions=safe_actions)

    def _execute_fallback_actions(self, rule: VLMRule) -> List[str]:
        return self._execute_industrial_actions(self._fallback_safe_rule(rule))

    def _do_modbus(self, action: dict) -> None:
        try:
            from yolov8.core.action_trigger import ActionTrigger, ModbusAction

            act = ModbusAction.from_dict(action, self._modbus_defaults)
            ActionTrigger.instance().dispatch_modbus(act)
        except Exception as exc:
            logger.error(f"[VLMRuleEngine] Modbus 执行失败: {exc}")

    def _do_mqtt(self, action: dict) -> None:
        try:
            from yolov8.core.action_trigger import ActionTrigger, MQTTAction

            act = MQTTAction.from_dict(action, self._mqtt_defaults)
            ActionTrigger.instance().dispatch_mqtt(act)
        except Exception as exc:
            logger.error(f"[VLMRuleEngine] MQTT 执行失败: {exc}")

    def _do_tts(self, text: str) -> None:
        try:
            from yolov8.plugins.tts import TTSPlugin

            tts = TTSPlugin(cfg=self._cfg)
            threading.Thread(target=tts.speak, args=(text,), daemon=True).start()
        except Exception as exc:
            logger.debug(f"[VLMRuleEngine] TTS 失败: {exc}")

    def _do_webhook(self, action: dict, rule: VLMRule) -> None:
        # 将同步的 HTTP Webhook 请求移入独立的后台子线程执行，防止网络超时卡死 VLM 工作线程池
        threading.Thread(
            target=self._execute_webhook_async,
            args=(action, rule),
            daemon=True,
            name=f"vlm-webhook-{rule.rule_id}",
        ).start()

    def _execute_webhook_async(self, action: dict, rule: VLMRule) -> None:
        import json

        from yolov8.utils.common.http_utils import build_http_request, open_http_url

        url = action.get("url", "")
        if not url:
            return
        payload = json.dumps(
            {
                "rule_id": rule.rule_id,
                "rule_name": rule.name,
                "ts": time.time(),
                "source": "vlm_rule_engine",
            }
        ).encode()
        req = build_http_request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        timeout = 5.0
        if self._cfg:
            try:
                timeout = float(self._cfg.get("vlm.webhook_timeout_sec", 5.0))
            except Exception as exc:
                logger.warning("Invalid VLM webhook timeout; using default: %s", exc)
        try:
            open_http_url(req, timeout=timeout)
            logger.info(f"[VLMRuleEngine] 成功异步发送 Webhook 至: {url}")
        except Exception as exc:
            logger.debug(f"[VLMRuleEngine] Webhook 请求失败: {exc}")

    # ------------------------------------------------------------------
    # 内部：VLM 管理器懒加载
    # ------------------------------------------------------------------

    def _get_vlm(self):
        with self._vlm_lock:
            if self._vlm is not None:
                return self._vlm
            try:
                from yolov8.vlm.vlm_manager import VLMManager

                self._vlm = VLMManager(backend="auto", logger=logger)
                logger.info("[VLMRuleEngine] VLM 管理器已懒加载")
            except Exception as exc:
                logger.warning(f"[VLMRuleEngine] VLM 管理器加载失败: {exc}")
                self._vlm = None
            return self._vlm

    def _clean_decision_cache(self) -> None:
        """清理过期的缓存记录以防内存泄漏。"""
        now = time.time()
        dedup_sec = 5.0
        if self._cfg:
            try:
                dedup_sec = float(self._cfg.get("vlm.deduplication_cooldown_sec", 5.0))
            except Exception as exc:
                logger.warning("Invalid VLM cache cooldown; using default: %s", exc)

        with self._cache_lock:
            # 清理两倍去重周期以上的过期缓存
            expired = [
                k for k, v in self._decision_cache.items() if now - v[0] > dedup_sec * 2
            ]
            for k in expired:
                self._decision_cache.pop(k, None)


__all__ = ["VLMRuleEngine", "VLMRule", "VLMEvalResult"]
