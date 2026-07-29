#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AutoMLPage 的辅助线程与文案常量。"""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

_STRATEGIES = [
    ("网格搜索", "grid"),
    ("随机搜索", "random"),
    ("贝叶斯优化", "bayesian"),
    ("TinyNAS", "tinynas"),
    ("量子 HPO", "quantum"),
]
_STRATEGY_HINTS = {
    "grid": "网格搜索会穷举较小的预定义搜索空间，适合规则且范围明确的场景。",
    "random": "随机搜索会快速采样候选组合，适合先做粗粒度探索。",
    "bayesian": "贝叶斯优化会复用历史结果，更高效地选择下一组候选参数。",
    "tinynas": "TinyNAS 会执行面向硬件约束的结构搜索，适合轻量部署目标。",
    "quantum": "量子 HPO 提供实验性的量子启发式超参数搜索能力。",
}


class _AutoMLThread(QThread):
    """AutoML 搜索后台线程。"""

    trial_done = Signal(int, float, dict)
    search_done = Signal(dict)
    log_line = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        data_config: str,
        strategy: str,
        max_trials: int,
        epochs_per_trial: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.data_config = data_config
        self.strategy = strategy
        self.max_trials = max_trials
        self.epochs_per_trial = epochs_per_trial

    def run(self) -> None:
        try:
            if self.strategy == "tinynas":
                from yolov8.optimization.tinynas_engine import TinyNASEngine

                self.log_line.emit("[TinyNAS] 正在启动硬件感知搜索...")
                engine = TinyNASEngine(base_model=self.model_path)
                constraint = {"target_fps": 30, "max_params": 10.0}
                for index in range(self.max_trials):
                    engine.execute_nas_step(constraint)
                    metrics = engine.get_evolution_metrics()
                    params = metrics.get("best_arch") or {}
                    self.trial_done.emit(index + 1, 0.0, params)
                    self.log_line.emit(
                        f"[TinyNAS] 第 {index + 1}/{self.max_trials} 次试验: "
                        f"hw={metrics['hw']} arch={params}"
                    )
                self.search_done.emit(
                    engine.get_evolution_metrics().get("best_arch") or {}
                )
                return

            if self.strategy == "quantum":
                from yolov8.optimization.quantum_hpo_engine import QuantumHPOEngine

                self.log_line.emit("[Quantum HPO] 正在启动量子启发式搜索...")
                engine = QuantumHPOEngine(
                    model_path=self.model_path,
                    data_config=self.data_config,
                )
                result = engine.optimize(n_iterations=self.max_trials)
                best = result.get("best_params") or {}
                self.log_line.emit(f"[Quantum HPO] 搜索完成 | best={best}")
                self.search_done.emit(best)
                return

            from yolov8.optimization.automl import AutoMLTuner

            class _GuiHandler(logging.Handler):
                def __init__(self, signal: Signal) -> None:
                    super().__init__()
                    self._signal = signal

                def emit(self, record: logging.LogRecord) -> None:
                    try:
                        self._signal.emit(self.format(record))
                    except Exception:
                        self.handleError(record)

            handler = _GuiHandler(self.log_line)
            handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))

            tuner_logger = logging.getLogger("yolov8.optimization.automl")
            tuner_logger.addHandler(handler)
            tuner_logger.setLevel(logging.DEBUG)

            tuner = AutoMLTuner(
                cfg=None,
                model_path=self.model_path,
                data_config=self.data_config,
                search_strategy=self.strategy,
                logger=tuner_logger,
            )
            result = tuner.search(
                max_trials=self.max_trials,
                epochs_per_trial=self.epochs_per_trial,
            )
            tuner_logger.removeHandler(handler)

            for item in result.get("results", []):
                self.trial_done.emit(
                    item.get("trial", 0),
                    float(item.get("score", 0.0)),
                    item.get("params", {}),
                )

            self.search_done.emit(result.get("best_params") or {})

        except Exception as exc:
            logger.error("AutoML 线程执行失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


__all__ = ["_AutoMLThread", "_STRATEGIES", "_STRATEGY_HINTS"]
