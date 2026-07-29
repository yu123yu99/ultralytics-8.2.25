# -*- coding: utf-8 -*-
"""
VLM 提示词模板管理器 (VLMPromptTemplateManager)
职责：
  - 提供一系列专为工业安全和生产场景优化的 VLM 提示词模板
  - 通过 Chain-of-Thought (CoT) 引导大模型输出高度严谨的推理结果，减少幻觉
  - 支持动态参数渲染与运行时全局配置自定义覆盖
"""
from __future__ import annotations
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)

# 默认工业级 CoT 提示词模板
DEFAULT_TEMPLATES = {
    "safety_gear": (
        "你是一个专业的工业安全巡检 AI 助手。请仔细观察这张监控截图，并按照以下逻辑步骤分析：\n"
        "步骤 1. 检查画面中是否有人员或作业人员（包括背景和边缘区域）。\n"
        "步骤 2. 如果存在人员，检查他们是否正确佩戴了安全帽（Helmet），并且是否穿着了鲜艳的安全反光背心/防护服（Reflective Vest）。\n"
        "步骤 3. 如果发现有人存在“未戴安全帽”或“未穿反光背心”的情况，判定为违规；若所有人均佩戴整齐，判定为安全。\n"
        "请结合上面的分析步骤，直接回答：是否存在人员未正确佩戴安全帽或穿着反光背心的情况？回答中必须包含“是”或“否”。"
    ),
    "intrusion": (
        "你是一个专业的安全防范 AI 助手。请仔细观察这张监控截图，并按照以下逻辑步骤分析：\n"
        "步骤 1. 定位画面中指定的危险作业区域、高炉/起重机下方、或者画有黄色/红色警示线的禁区。\n"
        "步骤 2. 检查是否有未授权的人员、车辆或异物越过警示线或在危险区域内停留。\n"
        "步骤 3. 排除画面中正常操作的工作人员（如果区域被临时封锁，所有人员进入均视为入侵）。\n"
        "请结合上面的分析步骤，直接回答：是否存在人员或设备违规越界入侵危险区域的情况？回答中必须包含“是”或“否”。"
    ),
    "defect_detection": (
        "你是一个高精度的工业缺陷检测视觉助手。请分析这件工件图像中的特定 ROI 或工件表面：\n"
        "步骤 1. 观察工件的几何形状和表面，寻找明显的划痕（Scratch）、裂纹（Crack）、油污/污渍（Stain）、变形、凹坑或缺少零件。\n"
        "步骤 2. 排除由于正常光照、高光反射或金属反光造成的视觉差，专注于真实的物理表面破损。\n"
        "步骤 3. 如果确认存在可见 of 物理缺陷或组装质量问题，判定为不合格。\n"
        "请结合分析，直接回答：该工件是否存在表面缺陷或质量异常？回答中必须包含“是”或“否”。"
    ),
    "fire_smoke": (
        "你是一个厂区火灾应急监控 AI 助手。请仔细观察画面并执行以下分析：\n"
        "步骤 1. 扫描画面中的所有区域，寻找橙色/红色的开放性火焰、火花飞溅，或炉温异常溢出处的反光。\n"
        "步骤 2. 扫描是否有非受控的滚滚浓烟（白色、灰色或黑色烟气柱），区分正常的工业排气或蒸汽。\n"
        "步骤 3. 如果画面中确实存在火灾迹象或异常烟雾漂移，判定为警报。\n"
        "请结合上面的步骤，直接回答：是否存在明火、火灾隐患或异常浓烟？回答中必须包含“是”或“否”。"
    ),
    "blockage": (
        "你是一个传送带物料流动分析助手。请分析当前物流输送线的画面：\n"
        "步骤 1. 观察传送带上的物料（如煤炭、矿石、包装箱）是否堆积过高、流向偏离或完全静止卡死。\n"
        "步骤 2. 检查下料口、溜槽处是否有大量物料溢出或散落到皮带外侧。\n"
        "步骤 3. 如果判定物料流动受阻且产生了堆塞、卡死或溢出，触发堵塞报警。\n"
        "请结合分析步骤，直接回答：当前传送带或物料溜槽是否存在堵塞或严重溢料的异常情况？回答中必须包含“是”或“否”。"
    )
}


class VLMPromptTemplateManager:
    """VLM 提示词模板管理器"""
    
    _instance: Optional[VLMPromptTemplateManager] = None
    
    @classmethod
    def instance(cls, cfg: Any = None) -> VLMPromptTemplateManager:
        if cls._instance is None:
            cls._instance = cls(cfg)
        return cls._instance

    def __init__(self, cfg: Any = None) -> None:
        self._templates = DEFAULT_TEMPLATES.copy()
        self.load_config(cfg)

    def load_config(self, cfg: Any) -> None:
        """从全局配置中加载并覆盖内置模板"""
        if cfg is None:
            try:
                from yolov8.utils.config import get_config
                cfg = get_config()
            except Exception as exc:
                logger.debug("Unable to load global VLM prompt configuration: %s", exc)

        if cfg is not None:
            try:
                # 支持从 vlm.prompt_templates 路径配置
                custom_templates = cfg.get("vlm.prompt_templates", {})
                if isinstance(custom_templates, dict):
                    for k, v in custom_templates.items():
                        if isinstance(v, str) and v.strip():
                            self._templates[k] = v
                            logger.info(f"[PromptTemplate] 成功载入自定义 VLM 提示词模板: {k}")
            except Exception as e:
                logger.warning(f"[PromptTemplate] 加载自定义模板出错: {e}")

    def get_template(self, name: str) -> Optional[str]:
        """获取指定名称的模板内容"""
        return self._templates.get(name)

    def render(self, template_name_or_prompt: str, **kwargs) -> str:
        """
        根据输入渲染提示词。
        如果输入以 'template:' 开头（例如 'template:safety_gear'），则取出对应模板并渲染；
        否则，作为原始 Prompt 字符串直接返回。
        
        Args:
            template_name_or_prompt: 模板引用字符串或普通 Prompt。
            kwargs: 动态填入模板的参数。
        """
        if template_name_or_prompt.startswith("template:"):
            template_name = template_name_or_prompt[len("template:"):].strip()
            template_content = self.get_template(template_name)
            if template_content:
                try:
                    return template_content.format(**kwargs)
                except Exception as e:
                    logger.warning(f"[PromptTemplate] 渲染模板 {template_name} 发生错误: {e}，将返回原始模板内容")
                    return template_content
            else:
                logger.warning(f"[PromptTemplate] 未找到模板 '{template_name}'，将使用默认 fallback 提示词")
                return template_name_or_prompt
        
        # 普通 Prompt
        try:
            return template_name_or_prompt.format(**kwargs)
        except Exception:
            return template_name_or_prompt
