#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest
from pathlib import Path
from yolov8.optimization.automl import AutoMLTuner

class _MockConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)

def test_automl_tuner_initialization_with_cfg():
    cfg = _MockConfig({
        "automl.early_stopping_patience": 3,
        "automl.early_stopping_min_delta": 0.005,
        "automl.grid_search_space": {
            "lr0": [0.01, 0.02],
            "batch": [16, 32]
        },
        "automl.grid_search_params": ["lr0", "batch"],
        "automl.grid_search_limits": {"lr0": 2, "batch": 2}
    })
    
    tuner = AutoMLTuner(
        cfg=cfg,
        model_path="dummy.pt",
        data_config="dummy.yaml",
        search_strategy="grid"
    )
    
    assert tuner.early_stopping_patience == 3
    assert tuner.early_stopping_min_delta == 0.005
    assert tuner.define_search_space() == {"lr0": [0.01, 0.02], "batch": [16, 32]}

def test_automl_tuner_fallback_to_default_config():
    # 当 cfg 为 None 时，验证是否能够从默认配置文件中读取值，绝不崩溃且不返回空
    tuner = AutoMLTuner(
        cfg=None,
        model_path="dummy.pt",
        data_config="dummy.yaml",
        search_strategy="grid"
    )
    
    space = tuner.define_search_space()
    assert isinstance(space, dict)
    assert "lr0" in space
    assert "batch" in space
    assert tuner.early_stopping_patience > 0

def test_automl_tuner_grid_search_runs(monkeypatch):
    cfg = _MockConfig({
        "automl.early_stopping_patience": 5,
        "automl.early_stopping_min_delta": 0.001,
        "automl.grid_search_space": {
            "lr0": [0.001, 0.005, 0.01],
            "batch": [8, 16],
            "momentum": [0.9]
        },
        "automl.grid_search_params": ["lr0", "batch", "momentum"],
        "automl.grid_search_limits": {"lr0": 2, "batch": 2, "momentum": 1}
    })
    
    tuner = AutoMLTuner(
        cfg=cfg,
        model_path="dummy.pt",
        data_config="dummy.yaml",
        search_strategy="grid"
    )
    
    # Mock evaluate_params 避免调用真正训练
    monkeypatch.setattr(tuner, "_evaluate_params", lambda params: params["lr0"] * 10.0)
    
    result = tuner.search(max_trials=10, epochs_per_trial=1)
    
    # 2 * 2 * 1 = 4 种组合
    assert result["total_trials"] == 4
    assert len(result["results"]) == 4
    assert result["best_params"]["lr0"] == 0.005
    assert tuner.get_statistics()["successful_trials"] == 4

def test_automl_tuner_bayesian_search_runs(monkeypatch):
    cfg = _MockConfig({
        "automl_agent.integer_params": ["batch"],
        "automl_agent.hyperparameter_space": {
            "lr0": [0.001, 0.01],
            "batch": [8, 32]
        }
    })
    
    tuner = AutoMLTuner(
        cfg=cfg,
        model_path="dummy.pt",
        data_config="dummy.yaml",
        search_strategy="bayesian"
    )
    
    # Mock evaluate_params
    monkeypatch.setattr(tuner, "_evaluate_params", lambda params: 0.5)
    
    result = tuner.search(max_trials=2, epochs_per_trial=1)
    assert result["total_trials"] > 0
    assert len(result["results"]) > 0
