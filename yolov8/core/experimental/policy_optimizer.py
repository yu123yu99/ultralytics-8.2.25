#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略优化引擎 (Policy Optimizer)
基于强化学习 Reward 反馈的在线策略进化核心。
"""

import numpy as np
import time
from typing import Dict, List, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class PolicyOptimizer:
    """强化学习策略优化引擎 (PPO/DQN 简化适配)"""
    
    def __init__(self):
        self.reward_history: List[float] = []
        self.current_policy_weights: Dict[str, float] = {
            "fps_priority": 0.5,
            "accuracy_priority": 0.5,
            "power_save_priority": 0.0
        }

    def calculate_reward(self, metrics: Dict[str, Any]) -> float:
        """核心：计算当前状态的奖励收益 (Reward Function)"""
        # R = w1*mAP + w2*FPS - w3*Wattage
        mAP = metrics.get("map50", 0.0)
        fps = metrics.get("fps", 30.0) / 60.0 # 归一化
        watt = metrics.get("watt", 15.0) / 50.0 # 归一化
        
        reward = (self.current_policy_weights["accuracy_priority"] * mAP + 
                  self.current_policy_weights["fps_priority"] * fps - 
                  self.current_policy_weights["power_save_priority"] * watt)
        
        self.reward_history.append(reward)
        return reward

    def evolve_policy(self):
        """在线策略梯度更新逻辑支架"""
        # 模拟策略迭代：根据奖励趋势微调权重平衡点
        if len(self.reward_history) > 100:
            avg_recent = np.mean(self.reward_history[-10:])
            avg_prev = np.mean(self.reward_history[-20:-10])
            
            if avg_recent < avg_prev:
                # 收益下降，尝试震荡搜索
                self.current_policy_weights["power_save_priority"] += 0.01
                
        # 同步策略状态至 UI
        event_bus.publish("POLICY_EVOLVE_SYNC", {
            "weights": self.current_policy_weights,
            "reward_trend": self.reward_history[-50:] if self.reward_history else []
        }, sender="PolicyOptimizer")

# 全局单例
policy_optimizer = PolicyOptimizer()
