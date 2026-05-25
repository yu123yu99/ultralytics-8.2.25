#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility wrapper for quantum-inspired hyperparameter optimization."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from yolov8.optimization.quantum_hpo_engine import QuantumHPOEngine

__all__ = ["QuantumOptimizer"]

Objective = Callable[[Dict[str, Any]], float]


class QuantumOptimizer:
    """Backwards-compatible optimizer facade backed by ``QuantumHPOEngine``."""

    def __init__(
        self,
        cfg=None,
        model_path: Optional[str] = None,
        data_config: Optional[str] = None,
        param_space: Optional[Mapping[str, Any]] = None,
        evaluator: Optional[Objective] = None,
        random_state: Optional[int] = None,
        integer_params: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.engine = QuantumHPOEngine(
            param_space=param_space,
            model_path=model_path,
            data_config=data_config,
            evaluator=evaluator,
            cfg=cfg,
            random_state=random_state,
            integer_params=integer_params,
            logger_=logger,
        )
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = 0.0
        self.search_results = []

    def optimize(
        self,
        max_trials: Optional[int] = None,
        epochs_per_trial: Optional[int] = None,
        n_iterations: Optional[int] = None,
        objective: Optional[Objective] = None,
    ) -> Dict[str, Any]:
        iterations = n_iterations if n_iterations is not None else max_trials
        result = self.engine.optimize(
            n_iterations=iterations,
            epochs_per_trial=epochs_per_trial,
            objective=objective,
        )
        self.best_params = result.get("best_params") or {}
        self.best_score = float(result.get("best_score", 0.0))
        self.search_results = result.get("results", [])
        return result

    def search(
        self,
        max_trials: Optional[int] = None,
        epochs_per_trial: Optional[int] = None,
        objective: Optional[Objective] = None,
    ) -> Dict[str, Any]:
        return self.optimize(
            max_trials=max_trials,
            epochs_per_trial=epochs_per_trial,
            objective=objective,
        )

    def propose_next_params(self) -> Dict[str, Any]:
        return self.engine.propose_next_params()

    def update_state(self, params: Dict[str, Any], reward: float) -> None:
        self.engine.update_state(params, reward)

    def get_optimization_report(self) -> Dict[str, Any]:
        return self.engine.get_optimization_report()
