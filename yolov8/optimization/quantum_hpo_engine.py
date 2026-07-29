#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantum-inspired hyperparameter search engine.

The implementation uses simulated annealing, so it works without quantum
hardware while preserving the experimental HPO entrypoint exposed by the GUI.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from yolov8.utils.common.event_bus import event_bus

logger = logging.getLogger(__name__)

Bounds = Tuple[float, float]
Objective = Callable[[Dict[str, Any]], float]


def _load_config():
    try:
        from yolov8.utils.common.env_config import get_config_manager

        return get_config_manager()
    except Exception as exc:
        logger.debug("[QuantumHPO] unified config unavailable: %s", exc, exc_info=True)
        return None


def _cfg_get(cfg, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except TypeError:
        try:
            return cfg.get(key, default)
        except Exception as exc:
            logger.debug("[QuantumHPO] failed reading %s: %s", key, exc, exc_info=True)
            return default
    except Exception as exc:
        logger.debug("[QuantumHPO] failed reading %s: %s", key, exc, exc_info=True)
        return default


def _normalize_param_space(param_space: Mapping[str, Any]) -> Dict[str, Bounds]:
    normalized: Dict[str, Bounds] = {}
    for name, raw_bounds in param_space.items():
        if isinstance(raw_bounds, Mapping):
            values = (raw_bounds.get("min"), raw_bounds.get("max"))
        elif isinstance(raw_bounds, Sequence) and not isinstance(raw_bounds, (str, bytes)):
            values = tuple(raw_bounds)
        else:
            raise ValueError(f"Invalid bounds for {name!r}: {raw_bounds!r}")

        if len(values) < 2:
            raise ValueError(f"Bounds for {name!r} must contain min and max values")

        low = float(values[0])
        high = float(values[1])
        if high < low:
            raise ValueError(f"Bounds for {name!r} have max lower than min: {raw_bounds!r}")
        normalized[str(name)] = (low, high)
    return normalized


def _coerce_param_types(params: Dict[str, float], integer_params: set[str]) -> Dict[str, Any]:
    coerced: Dict[str, Any] = {}
    for name, value in params.items():
        if name in integer_params:
            coerced[name] = int(round(float(value)))
        else:
            coerced[name] = float(value)
    return coerced


class QuantumHPOEngine:
    """Simulated-annealing HPO engine used by the quantum HPO strategy."""

    def __init__(
        self,
        param_space: Optional[Mapping[str, Any]] = None,
        *,
        model_path: Optional[str] = None,
        data_config: Optional[str] = None,
        evaluator: Optional[Objective] = None,
        cfg=None,
        random_state: Optional[int] = None,
        initial_temperature: Optional[float] = None,
        cooling_rate: Optional[float] = None,
        integer_params: Optional[Sequence[str]] = None,
        logger_: Optional[logging.Logger] = None,
    ):
        self.logger = logger_ or logger
        self.cfg = cfg if cfg is not None else _load_config()
        self.model_path = model_path
        self.data_config = data_config
        self.evaluator = evaluator

        raw_space = param_space or _cfg_get(self.cfg, "automl_agent.hyperparameter_space", None)
        if not raw_space:
            raise ValueError("Quantum HPO requires automl_agent.hyperparameter_space in config or param_space.")
        self.param_space = _normalize_param_space(raw_space)

        configured_integer_params = _cfg_get(self.cfg, "automl_agent.integer_params", [])
        self.integer_params = set(str(item) for item in (integer_params or configured_integer_params or []))

        seed = random_state if random_state is not None else _cfg_get(self.cfg, "automl.quantum.random_seed", None)
        self._rng = random.Random(seed)  # noqa: S311 - reproducible HPO exploration

        temp = initial_temperature
        if temp is None:
            temp = _cfg_get(self.cfg, "automl.quantum.initial_temperature", None)
        cool = cooling_rate
        if cool is None:
            cool = _cfg_get(self.cfg, "automl.quantum.cooling_rate", None)

        if temp is None or cool is None:
            raise ValueError("Quantum HPO requires automl.quantum.initial_temperature and cooling_rate in config.")
        self.temperature = float(temp)
        self.cooling_rate = float(cool)
        if self.temperature <= 0.0:
            raise ValueError("automl.quantum.initial_temperature must be greater than 0")
        if not 0.0 < self.cooling_rate <= 1.0:
            raise ValueError("automl.quantum.cooling_rate must be in (0, 1]")

        self.current_params = self._sample_uniform()
        self.best_params = self.current_params.copy()
        self.best_reward = -float("inf")
        self.current_reward = -float("inf")
        self.iteration = 0
        self.search_results = []

    def _sample_uniform(self) -> Dict[str, Any]:
        values = {
            name: self._rng.uniform(bounds[0], bounds[1])
            for name, bounds in self.param_space.items()
        }
        return _coerce_param_types(values, self.integer_params)

    def propose_next_params(self) -> Dict[str, Any]:
        """Suggest the next candidate parameter set."""
        next_params: Dict[str, float] = {}
        for name, (low, high) in self.param_space.items():
            span = high - low
            current = float(self.current_params[name])
            delta = self._rng.uniform(-1.0, 1.0) * span * self.temperature
            value = current + delta

            tunnel_probability = 0.05 * self.temperature
            if self._rng.random() < tunnel_probability:
                value = self._rng.uniform(low, high)

            next_params[name] = float(np.clip(value, low, high))
        return _coerce_param_types(next_params, self.integer_params)

    def update_state(self, params: Dict[str, Any], reward: float) -> None:
        """Update the annealing state after evaluating a candidate."""
        reward = float(reward)
        self.iteration += 1

        if reward > self.best_reward:
            self.best_reward = reward
            self.best_params = params.copy()

        if reward >= self.current_reward:
            accept = True
        else:
            probability = math.exp((reward - self.current_reward) / (self.temperature + 1e-12))
            accept = self._rng.random() < probability

        if accept:
            self.current_params = params.copy()
            self.current_reward = reward

        self.temperature *= self.cooling_rate
        self._publish_progress()

    def _publish_progress(self) -> None:
        try:
            event_bus.publish(
                "HPO_STATS_UPDATE",
                {
                    "iteration": self.iteration,
                    "best_reward": float(self.best_reward),
                    "current_temp": float(self.temperature),
                    "best_params": self.best_params,
                },
                sender="QuantumHPOEngine",
            )
        except Exception as exc:
            self.logger.debug("[QuantumHPO] progress event skipped: %s", exc, exc_info=True)

    def _evaluate_params(self, params: Dict[str, Any], objective: Optional[Objective] = None) -> float:
        evaluator = objective or self.evaluator
        if evaluator is not None:
            return float(evaluator(params))

        if not self.model_path or not self.data_config:
            raise ValueError("Quantum HPO requires an evaluator or both model_path and data_config.")

        from yolov8.optimization.automl import AutoMLTuner

        tuner = AutoMLTuner(
            cfg=self.cfg,
            model_path=self.model_path,
            data_config=self.data_config,
            search_strategy="quantum",
            logger=self.logger,
        )
        return float(tuner._evaluate_params(params))

    def optimize(
        self,
        n_iterations: Optional[int] = None,
        epochs_per_trial: Optional[int] = None,
        objective: Optional[Objective] = None,
    ) -> Dict[str, Any]:
        """Run quantum-inspired HPO and return an AutoML-compatible result."""
        configured_iterations = _cfg_get(
            self.cfg,
            "automl.quantum.max_iterations",
            _cfg_get(self.cfg, "automl.n_trials", None),
        )
        total_iterations = int(n_iterations if n_iterations is not None else configured_iterations)
        if total_iterations <= 0:
            raise ValueError("Quantum HPO iterations must be greater than 0")

        self.search_results = []
        for trial_index in range(total_iterations):
            params = self.propose_next_params()
            eval_params = params.copy()
            if epochs_per_trial is not None:
                eval_params["epochs"] = int(epochs_per_trial)

            try:
                score = self._evaluate_params(eval_params, objective=objective)
            except Exception as exc:
                self.logger.error("[QuantumHPO] trial %s failed: %s", trial_index + 1, exc, exc_info=True)
                score = 0.0

            self.search_results.append(
                {
                    "trial": trial_index + 1,
                    "params": eval_params,
                    "score": float(score),
                }
            )
            self.update_state(eval_params, score)

        best_score = 0.0 if self.best_reward == -float("inf") else float(self.best_reward)
        return {
            "best_params": self.best_params,
            "best_score": best_score,
            "total_trials": total_iterations,
            "results": self.search_results,
            "report": self.get_optimization_report(),
        }

    def get_optimization_report(self) -> Dict[str, Any]:
        """Return an audit-friendly search report."""
        best_score = 0.0 if self.best_reward == -float("inf") else float(self.best_reward)
        return {
            "winner": self.best_params,
            "peak_reward": best_score,
            "convergence_status": "LOCKED" if self.temperature < 0.01 else "SEARCHING",
            "iterations": self.iteration,
            "temperature": float(self.temperature),
        }
