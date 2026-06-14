# -*- coding: utf-8 -*-
import pytest
from unittest.mock import MagicMock, patch
from yolov8.apps.vlm_rule_engine import VLMRule, VLMRuleEngine
from yolov8.vlm.prompt_templates import VLMPromptTemplateManager

class MockConfig:
    def __init__(self, data):
        self.data = data
    def get(self, key, default=None):
        keys = key.split('.')
        val = self.data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val


def test_prompt_template_manager_render():
    # 1. 默认模板渲染验证
    manager = VLMPromptTemplateManager.instance()
    
    # 验证内置模板存在
    safety_gear_tpl = manager.get_template("safety_gear")
    assert safety_gear_tpl is not None
    assert "安全帽" in safety_gear_tpl
    
    # 验证模板通过 'template:' 前缀正确渲染
    rendered = manager.render("template:safety_gear")
    assert rendered == safety_gear_tpl
    
    # 验证找不到模板时回退
    assert manager.render("template:non_existent_template") == "template:non_existent_template"
    
    # 验证普通 prompt 原样返回
    assert manager.render("这是一个普通提示词") == "这是一个普通提示词"


def test_prompt_template_manager_custom_config():
    # 验证能通过配置重写模板
    cfg_data = {
        "vlm": {
            "prompt_templates": {
                "custom_test": "这是一个自定义模板，变量为：{target}"
            }
        }
    }
    cfg = MockConfig(cfg_data)
    
    # 初始化一个独立的管理器（不破坏全局单例）
    manager = VLMPromptTemplateManager(cfg)
    assert manager.get_template("custom_test") == "这是一个自定义模板，变量为：{target}"
    
    # 渲染带参数的模板
    rendered = manager.render("template:custom_test", target="起重机")
    assert rendered == "这是一个自定义模板，变量为：起重机"


def test_vlm_rule_serialization():
    rule_dict = {
        "rule_id": "test_r_001",
        "name": "测试规则",
        "enabled": True,
        "base_class": "person",
        "base_min_conf": 0.5,
        "vlm_prompt": "template:safety_gear",
        "prompt_kwargs": {"user": "admin"},
        "expected_keyword": "是",
        "industrial_actions": [{"type": "tts", "text": "警告"}],
        "cooldown_sec": 15.0
    }
    
    rule = VLMRule.from_dict(rule_dict)
    assert rule.rule_id == "test_r_001"
    assert rule.prompt_kwargs == {"user": "admin"}
    
    serialized = rule.to_dict()
    assert serialized["prompt_kwargs"] == {"user": "admin"}
    assert serialized["vlm_prompt"] == "template:safety_gear"


def test_vlm_rule_engine_template_integration(tmp_path):
    # 验证模板能够在规则引擎 evaluate 流程中被正确渲染并送入 analyze
    cfg = MockConfig({
        "vlm": {
            "conservative_fallback_on_failure": False,
            "max_pending_tasks": 5
        }
    })
    
    engine = VLMRuleEngine(cfg)
    
    rule = VLMRule(
        rule_id="test_integration_001",
        name="测试集成规则",
        base_class="person",
        base_min_conf=0.4,
        vlm_prompt="template:safety_gear",
        prompt_kwargs={},
        expected_keyword="是",
        cooldown_sec=0.1
    )
    
    engine.register_rule(rule)
    
    # 创建真实的临时文件以满足 exists 检查
    dummy_frame = tmp_path / "dummy_frame.jpg"
    dummy_frame.write_text("fake image content", encoding="utf-8")
    
    # Mock VLM 管理器和 analyze 过程
    mock_vlm = MagicMock()
    mock_vlm.analyze.return_value = "是的，发现了违规行为。"
    
    mock_vlm_mgr_cls = MagicMock(return_value=mock_vlm)
    
    # 模拟 YOLO 检测到人
    detections = [{"class_name": "person", "conf": 0.8}]
    
    # 我们用 patch 拦截 VLMManager 实例化和后台线程池异步调用
    with patch("yolov8.vlm.vlm_manager.VLMManager", mock_vlm_mgr_cls), \
         patch("yolov8.apps.vlm_rule_engine.VLMRuleEngine._get_vlm", return_value=mock_vlm):
        
        # 直接调用 _vlm_verify_and_act
        engine._vlm_verify_and_act(rule, str(dummy_frame), cam_id=0, frame_image=None)
        
        # 验证 vlm.analyze 接收到了渲染后的 Chain-of-Thought 提示词
        expected_prompt = VLMPromptTemplateManager.instance().get_template("safety_gear")
        mock_vlm.analyze.assert_called_once_with(str(dummy_frame), expected_prompt)
