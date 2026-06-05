#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手势与语音联动意图路由器测试用例
"""
import time
import pytest
from yolov8.plugins.gesture_command_router import GestureCommandRouter, CommandExecRecord

class DummyConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)

def test_router_executes_actions_and_calls_callbacks():
    # 构造测试配置，冷却时间设为 1.0 秒
    config = DummyConfig({
        "gesture_command_router.enabled": True,
        "gesture_command_router.cooldown_sec": 1.0,
    })
    
    # 实例化路由器
    router = GestureCommandRouter(cfg=config)
    
    # 配置映射表
    test_map = {
        "custom_ok": [
            {"type": "tts", "text": "自定义OK指令已执行"},
        ],
        "custom_stop": [
            {"type": "tts", "text": "自定义停止指令已执行"},
        ]
    }
    router.set_command_map(test_map)
    
    records = []
    def on_exec(rec: CommandExecRecord):
        records.append(rec)
        
    router.on_command_executed(on_exec)
    
    # 派发指令
    router.dispatch("custom_ok", source="gesture")
    
    # 等待异步线程执行完成
    time.sleep(0.5)
    
    assert len(records) == 1
    rec = records[0]
    assert rec.intent == "custom_ok"
    assert rec.source == "gesture"
    assert rec.success is True
    assert "tts" in rec.actions_done

def test_router_cooldown_rules():
    # 构造测试配置，冷却时间设为 1.0 秒
    config = DummyConfig({
        "gesture_command_router.enabled": True,
        "gesture_command_router.cooldown_sec": 1.0,
    })
    
    router = GestureCommandRouter(cfg=config)
    router.set_command_map({
        "fast_click": [
            {"type": "tts", "text": "快速点击"},
        ]
    })
    
    records = []
    router.on_command_executed(lambda rec: records.append(rec))
    
    # 第一次派发
    router.dispatch("fast_click", source="gesture")
    # 紧接着第二次派发（由于冷却机制，应该被过滤忽略）
    router.dispatch("fast_click", source="gesture")
    
    time.sleep(0.5)
    
    # 应该仅有一个执行记录
    assert len(records) == 1
    
    # 等待冷却时间过去
    time.sleep(1.0)
    
    # 再次派发
    router.dispatch("fast_click", source="gesture")
    time.sleep(0.5)
    
    # 两个执行记录
    assert len(records) == 2
