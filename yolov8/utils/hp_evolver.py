#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超参数演化器 (Hyperparameter Evolver)
利用遗传算法自动寻找最优模型超参数。
"""

import numpy as np
import yaml
from pathlib import Path
import random
import os
import time
from contextlib import contextmanager

@contextmanager
def file_transaction_lock(lock_file: str, timeout: int = 10):
    """简单的基于文件系统的事务锁"""
    lock_path = lock_file + ".lock"
    start_time = time.time()
    while True:
        try:
            # os.O_EXCL 保证原子性创建
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.close(fd)
            break
        except FileExistsError as exc:
            if time.time() - start_time > timeout:
                raise TimeoutError(f"无法获取配置事务锁: {lock_path}") from exc
            time.sleep(0.1)
    try:
        yield
    finally:
        try:
            os.remove(lock_path)
        except OSError:
            pass

class HPEvolver:
    """遗传算法演化核心"""

    def __init__(self, base_cfg_path: str):
        self.base_cfg_path = Path(base_cfg_path)
        with open(self.base_cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        # 严格遵守“禁止硬编码”军规，全量从全局配置读取
        automl_cfg = self.cfg.get("automl_agent", {})
        hp_space = automl_cfg.get("hyperparameter_space", {})
        default_prob = automl_cfg.get("mutation_prob", 0.01)

        self.meta = {}
        for key, limits in hp_space.items():
            if isinstance(limits, list) and len(limits) >= 2:
                vmin, vmax = limits[0], limits[1]
                prob = limits[2] if len(limits) > 2 else default_prob
                self.meta[key] = (vmin, vmax, prob)
                
        if not self.meta:
            print("AutoML: 警告 - 配置文件中未检测到合法的 hyperparameter_space，这会导致无法变异。")

        self.best_score_history = []
        self._halt_patience = automl_cfg.get("patience", 5)
        self._min_improvement = automl_cfg.get("diminishing_returns_tolerance", 0.001)

    def mutate(self, parent_cfg: dict, parent_weight: float = 0.8) -> dict:
        """对父辈参数进行变异产生后代"""
        child_cfg = parent_cfg.copy()

        for key, (vmin, vmax, prob) in self.meta.items():
            if random.random() < prob:  # noqa: S311 - hyperparameter mutation
                mutation = np.random.normal(1.0, 0.1)
                new_val = child_cfg.get(key, (vmin + vmax) / 2) * mutation
                child_cfg[key] = float(np.clip(new_val, vmin, vmax))

        return child_cfg

    def evolve_generation(self, winners: list, pop_size: int = 10) -> list:
        """根据胜者组生成下一代种群"""
        if not winners:
            return []
            
        # winners 格式为 [(cfg, score), ...]
        sorted_winners = sorted(winners, key=lambda x: x[1], reverse=True)
        best_score = sorted_winners[0][1]
        
        # 记录历史最优并检查收益递减限制 (Diminishing Returns Halt)
        if self.best_score_history:
            top_historical = max(self.best_score_history)
            if best_score - top_historical < self._min_improvement:
                self.best_score_history.append(best_score)
                # 检查是否连续 patience 次无提升
                if len(self.best_score_history) >= self._halt_patience:
                    recent = self.best_score_history[-self._halt_patience:]
                    if max(recent) - min(recent) < self._min_improvement:
                        print(f"Diminishing Returns Halt: 连续 {self._halt_patience} 轮提升低于 {self._min_improvement}")
                        return []  # 触发熔断
            else:
                self.best_score_history.append(best_score)
        else:
            self.best_score_history.append(best_score)

        new_generation = []
        elite = sorted_winners[0][0]
        new_generation.append(elite)

        while len(new_generation) < pop_size:
            parent = random.choice(winners)[0]  # noqa: S311 - population selection
            new_generation.append(self.mutate(parent))

        return new_generation

    def save_evolved_cfg(self, cfg: dict, save_path: str, improvement: float = 0.0):
        """保存演化后的配置文件，包含事务锁与注释"""
        with file_transaction_lock(save_path):
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(f"# AutoML Optimized: mAP improved +{improvement*100:.2f}%\n")
                yaml.dump(cfg, f, sort_keys=False)
        print(f"[HPEvolver] Configuration saved to: {save_path} with Transaction Lock")

def example_evolution_loop():
    evolver = HPEvolver("yolov8/config/default.yaml")
    current_winners = [(evolver.cfg, 0.85), (evolver.mutate(evolver.cfg), 0.86)]
    next_gen = evolver.evolve_generation(current_winners)
    return next_gen
