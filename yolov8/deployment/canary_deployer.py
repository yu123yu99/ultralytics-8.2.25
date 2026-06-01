#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/deployment/canary_deployer.py — 灰度发布与 A/B 测试调度器

职责：
  - 在新模型部署时保留旧模型并行运行（Canary 模式）
  - 通过 DriftSentinel 的置信度指标对两个模型进行量化对比
  - 当新模型通过评估窗口（帧数/时间/mAP 差值）后自动提升（Promote）
  - 若新模型性能不达标则自动回滚（Rollback）到旧模型
  - 提供 on_decision 回调供 GUI 实时接收升降决策

设计说明：
  - A/B 模型各维护独立的 DriftSentinel 实例，对比基线置信度
  - canary_traffic_pct（默认10%）控制新模型处理的流量比例
  - 评估窗口结束后由 CanaryJudge 做出 PROMOTE / ROLLBACK 决策

严禁引入任何 Qt/GUI 依赖。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Any

logger = logging.getLogger(__name__)


def _config_get(cfg, key: str, default: Any) -> Any:
    try:
        return cfg.get(key, default=default)
    except TypeError:
        try:
            return cfg.get(key, default)
        except Exception:
            return default
    except Exception:
        return default


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, min(maximum, number))


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return max(1, number)


def _bool_value(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
        return default
    if value is None:
        return default
    return bool(value)


def _finite_confidence(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ── 枚举 ─────────────────────────────────────────────────────────────────────

class CanaryDecision(Enum):
    PENDING   = "pending"    # 评估窗口未满，持续观测
    PROMOTE   = "promote"    # 新模型合格，提升为主模型
    ROLLBACK  = "rollback"   # 新模型不合格，回滚旧模型


class CanaryStatus(Enum):
    IDLE      = "idle"       # 未激活
    RUNNING   = "running"    # A/B 对比进行中
    CONCLUDED = "concluded"  # 已决策


# ── 配置 ─────────────────────────────────────────────────────────────────────

@dataclass
class CanaryConfig:
    """灰度发布配置（全部参数从 config.yaml 读取）。"""
    canary_traffic_pct: float = 10.0      # 新模型流量占比（0-100）
    eval_window_frames: int   = 500       # 评估所需最少帧数
    eval_window_sec:    float = 300.0     # 评估最长等待时间（秒）
    min_conf_delta:     float = -2.0      # 允许新模型置信度比旧模型低的最大差值（%）
    auto_promote_on_pass: bool = True     # 通过评估后自动提升
    auto_rollback_on_fail: bool = True    # 未通过后自动回滚

    @classmethod
    def from_config(cls, cfg=None) -> "CanaryConfig":
        """从 ConfigManager 读取，回退到默认值。"""
        if cfg is None:
            return cls()
        defaults = cls()
        return cls(
            canary_traffic_pct=_bounded_float(
                _config_get(cfg, "canary.traffic_pct", defaults.canary_traffic_pct),
                defaults.canary_traffic_pct,
                0.0,
                100.0,
            ),
            eval_window_frames=_positive_int(
                _config_get(cfg, "canary.eval_window_frames", defaults.eval_window_frames),
                defaults.eval_window_frames,
            ),
            eval_window_sec=_bounded_float(
                _config_get(cfg, "canary.eval_window_sec", defaults.eval_window_sec),
                defaults.eval_window_sec,
                0.0,
                float("inf"),
            ),
            min_conf_delta=_bounded_float(
                _config_get(cfg, "canary.min_conf_delta", defaults.min_conf_delta),
                defaults.min_conf_delta,
                -100.0,
                100.0,
            ),
            auto_promote_on_pass=_bool_value(
                _config_get(cfg, "canary.auto_promote", defaults.auto_promote_on_pass),
                defaults.auto_promote_on_pass,
            ),
            auto_rollback_on_fail=_bool_value(
                _config_get(cfg, "canary.auto_rollback", defaults.auto_rollback_on_fail),
                defaults.auto_rollback_on_fail,
            ),
        )


# ── 置信度统计器（替代 DriftSentinel 以独立使用）────────────────────────────

class _ConfTracker:
    """轻量滑动窗口置信度均值跟踪器。"""
    def __init__(self, window: int = 200):
        self._q: Deque[float] = deque(maxlen=window)
        self._total = 0

    def record(self, conf: float) -> None:
        conf_value = _finite_confidence(conf)
        if conf_value is None:
            return
        self._q.append(conf_value)
        self._total += 1

    @property
    def mean(self) -> Optional[float]:
        return sum(self._q) / len(self._q) if self._q else None

    @property
    def sample_count(self) -> int:
        return self._total


# ── 决策记录 ─────────────────────────────────────────────────────────────────

@dataclass
class CanaryReport:
    """单次灰度发布的完整评估报告。"""
    session_id: str
    stable_model: str
    canary_model: str
    started_at: float
    concluded_at: float
    decision: CanaryDecision
    stable_mean_conf: Optional[float]
    canary_mean_conf: Optional[float]
    stable_frames: int
    canary_frames: int
    reason: str


# ── 主调度器 ─────────────────────────────────────────────────────────────────

class CanaryDeployer:
    """
    灰度发布调度器（线程安全，单例友好）。

    典型使用流程::

        deployer = CanaryDeployer.instance()
        deployer.on_decision(lambda report: print(report.decision))

        # 新模型训练完成后触发灰度发布
        deployer.start_canary(
            stable_model="runs/stable/best.pt",
            canary_model="runs/latest/best.pt",
        )

        # 每帧推理后喂入两个模型的置信度
        deployer.record_frame(stable_conf=0.83, canary_conf=0.81)

        # 评估结束，获取建议（也可开启自动决策）
        report = deployer.get_latest_report()
    """

    _instance: Optional["CanaryDeployer"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "CanaryDeployer":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(self, cfg=None) -> None:
        self._cfg = cfg
        self._config = CanaryConfig.from_config(cfg)
        self._lock = threading.Lock()

        self._status = CanaryStatus.IDLE
        self._session_id: Optional[str] = None
        self._stable_model: str = ""
        self._canary_model: str = ""
        self._started_at: float = 0.0

        self._stable_tracker = _ConfTracker()
        self._canary_tracker  = _ConfTracker()
        self._frame_counter   = 0   # 全局帧计数（决定流量分配）

        self._latest_report: Optional[CanaryReport] = None
        self._decision_cbs: List[Callable[[CanaryReport], None]] = []
        self._watcher_thread: Optional[threading.Thread] = None
        self._running = False

        logger.info("[CanaryDeployer] 灰度发布模块初始化完成")

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def on_decision(self, cb: Callable[[CanaryReport], None]) -> None:
        """注册决策回调（PROMOTE / ROLLBACK 时触发）。"""
        if not callable(cb):
            raise ValueError("decision callback must be callable")
        self._decision_cbs.append(cb)

    def start_canary(
        self,
        stable_model: str,
        canary_model: str,
        session_id: Optional[str] = None,
    ) -> bool:
        """
        启动一次灰度发布会话。

        Args:
            stable_model: 当前线上稳定模型路径
            canary_model: 待评估新模型路径
            session_id:   会话标识（留空则自动生成）

        Returns:
            True = 成功启动，False = 路径验证失败
        """
        if not Path(canary_model).exists():
            logger.error(f"[CanaryDeployer] 新模型不存在: {canary_model}")
            return False

        with self._lock:
            if self._status == CanaryStatus.RUNNING:
                logger.warning("[CanaryDeployer] 已有进行中的灰度会话，请先结束")
                return False

            self._stable_model  = stable_model
            self._canary_model  = canary_model
            self._session_id    = session_id or f"canary_{int(time.time())}"
            self._started_at    = time.time()
            self._stable_tracker = _ConfTracker()
            self._canary_tracker  = _ConfTracker()
            self._frame_counter   = 0
            self._status          = CanaryStatus.RUNNING

        self._running = True
        self._watcher_thread = threading.Thread(
            target=self._watcher_loop,
            name="CanaryWatcher",
            daemon=True,
        )
        self._watcher_thread.start()

        logger.info(
            f"[CanaryDeployer] 灰度会话 [{self._session_id}] 已启动\n"
            f"  稳定模型: {stable_model}\n"
            f"  灰度模型: {canary_model}\n"
            f"  流量比例: {self._config.canary_traffic_pct}%  "
            f"  评估窗口: {self._config.eval_window_frames} 帧 / "
            f"{self._config.eval_window_sec}s"
        )
        return True

    def record_frame(self, stable_conf: float, canary_conf: Optional[float] = None) -> None:
        """
        喂入本帧两个模型的置信度（由推理层调用）。

        Args:
            stable_conf: 稳定模型本帧平均置信度
            canary_conf: 灰度模型本帧平均置信度（若本帧未路由到灰度则传 None）
        """
        with self._lock:
            if self._status != CanaryStatus.RUNNING:
                return
            self._frame_counter += 1
            self._stable_tracker.record(stable_conf)
            # 按流量百分比决定本帧是否纳入灰度统计
            if canary_conf is not None:
                self._canary_tracker.record(canary_conf)

    def should_use_canary(self) -> bool:
        """
        调用方可据此决定本帧是否使用灰度模型推理。
        基于简单的 hash 取模实现确定性无状态流量分割。
        """
        with self._lock:
            if self._status != CanaryStatus.RUNNING:
                return False
            pct = self._config.canary_traffic_pct
            return (self._frame_counter % 100) < pct

    def force_conclude(self, decision: CanaryDecision, reason: str = "手动决策") -> Optional[CanaryReport]:
        """强制结束当前灰度会话并生成报告。"""
        return self._conclude(decision, reason)

    def get_latest_report(self) -> Optional[CanaryReport]:
        return self._latest_report

    def get_status(self) -> dict:
        with self._lock:
            return {
                "status":         self._status.value,
                "session_id":     self._session_id,
                "stable_model":   self._stable_model,
                "canary_model":   self._canary_model,
                "stable_frames":  self._stable_tracker.sample_count,
                "canary_frames":  self._canary_tracker.sample_count,
                "stable_conf":    self._stable_tracker.mean,
                "canary_conf":    self._canary_tracker.mean,
                "elapsed_sec":    round(time.time() - self._started_at, 1)
                                  if self._started_at else 0,
            }

    # ------------------------------------------------------------------
    # 内部：监视循环
    # ------------------------------------------------------------------

    def _watcher_loop(self) -> None:
        """后台定时检查评估窗口是否已满，自动做出决策。"""
        logger.info("[CanaryDeployer] 监视线程已启动")
        while self._running:
            time.sleep(15)
            try:
                with self._lock:
                    if self._status != CanaryStatus.RUNNING:
                        break
                    frames_ok = self._canary_tracker.sample_count >= self._config.eval_window_frames
                    time_ok   = (time.time() - self._started_at) >= self._config.eval_window_sec
                if frames_ok or time_ok:
                    decision, reason = self._judge()
                    self._conclude(decision, reason)
                    break
            except Exception as exc:
                logger.error(f"[CanaryDeployer] 监视循环异常: {exc}")
        logger.info("[CanaryDeployer] 监视线程已退出")

    def _judge(self) -> tuple[CanaryDecision, str]:
        """根据置信度差值做出 PROMOTE / ROLLBACK 判决。"""
        stable_mean = self._stable_tracker.mean
        canary_mean = self._canary_tracker.mean

        if canary_mean is None or stable_mean is None:
            return CanaryDecision.ROLLBACK, "样本不足，无法评估"

        delta_pct = (canary_mean - stable_mean) / max(stable_mean, 1e-6) * 100

        logger.info(
            f"[CanaryDeployer] 评估结果: "
            f"稳定={stable_mean:.4f} | 灰度={canary_mean:.4f} | "
            f"Δ={delta_pct:+.2f}%  (门槛: {self._config.min_conf_delta:+.1f}%)"
        )

        if delta_pct >= self._config.min_conf_delta:
            return CanaryDecision.PROMOTE, f"置信度差值 {delta_pct:+.2f}% ≥ 门槛 {self._config.min_conf_delta:+.1f}%，合格"
        else:
            return CanaryDecision.ROLLBACK, f"置信度差值 {delta_pct:+.2f}% < 门槛 {self._config.min_conf_delta:+.1f}%，不合格"

    def _conclude(self, decision: CanaryDecision, reason: str) -> Optional[CanaryReport]:
        with self._lock:
            if self._status != CanaryStatus.RUNNING:
                return None

            report = CanaryReport(
                session_id       = self._session_id or "",
                stable_model     = self._stable_model,
                canary_model     = self._canary_model,
                started_at       = self._started_at,
                concluded_at     = time.time(),
                decision         = decision,
                stable_mean_conf = self._stable_tracker.mean,
                canary_mean_conf = self._canary_tracker.mean,
                stable_frames    = self._stable_tracker.sample_count,
                canary_frames    = self._canary_tracker.sample_count,
                reason           = reason,
            )
            self._latest_report = report
            self._status = CanaryStatus.CONCLUDED
            self._running = False

        icon = "✅" if decision == CanaryDecision.PROMOTE else "🔄"
        logger.info(
            f"[CanaryDeployer] {icon} 会话 [{report.session_id}] 已决策: "
            f"{decision.value.upper()} — {reason}"
        )

        # 执行自动动作
        if decision == CanaryDecision.PROMOTE and self._config.auto_promote_on_pass:
            self._do_promote(report)
        elif decision == CanaryDecision.ROLLBACK and self._config.auto_rollback_on_fail:
            self._do_rollback(report)

        for cb in self._decision_cbs:
            try:
                cb(report)
            except Exception as exc:
                logger.debug(f"[CanaryDeployer] 决策回调异常: {exc}")

        return report

    def _do_promote(self, report: CanaryReport) -> None:
        """将灰度模型提升为稳定模型（复制文件）。"""
        try:
            import shutil
            src = Path(report.canary_model)
            dst = Path(report.stable_model)
            if src.exists():
                shutil.copy2(src, dst)
                logger.info(f"[CanaryDeployer] ✅ 提升完成: {src} → {dst}")
        except Exception as exc:
            logger.error(f"[CanaryDeployer] 提升失败: {exc}")

    def _do_rollback(self, report: CanaryReport) -> None:
        """回滚：记录回滚日志（稳定模型文件本身不变，灰度模型废弃）。"""
        logger.warning(
            f"[CanaryDeployer] 🔄 已回滚: 灰度模型 {report.canary_model} "
            f"被废弃，继续使用 {report.stable_model}"
        )


__all__ = ["CanaryDeployer", "CanaryConfig", "CanaryReport", "CanaryDecision", "CanaryStatus"]
