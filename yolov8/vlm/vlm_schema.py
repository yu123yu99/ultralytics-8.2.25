#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 结构化输出模型定义 (Pydantic Schemas)
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ObjectDiscovery(BaseModel):
    """检测到的单个对象描述"""

    label: str = Field(..., description="对象类别名称")
    action: str = Field(..., description="正在进行的动作或状态")
    location: str = Field(..., description="在画面中的大致位置（如：左上角、背景中）")


class RiskAssessment(BaseModel):
    """风险评估模型"""

    level: Literal["low", "medium", "high", "critical"] = Field(
        ..., description="风险等级"
    )
    reason: str = Field(..., description="评估该风险等级的具体原因")
    threat_type: str = Field(
        ..., description="威胁类型（如：入侵、火灾、设备故障、人员摔倒等）"
    )


class AlertAnalysis(BaseModel):
    """VLM 报警综合分析结果"""

    scene_description: str = Field(..., description="对整个场景的简短文字描述")
    objects: List[ObjectDiscovery] = Field(
        default_factory=list, description="关键对象列表"
    )
    risk: RiskAssessment = Field(..., description="风险评估结果")
    suggestion: str = Field(
        ..., description="建议采纳的操作（如：派人检查、立即疏散、忽略）"
    )


class VLMSchemaManager:
    """VLM Schema 管理器：负责生成 Prompt 增强指令"""

    @staticmethod
    def _has_pydantic_schema_api(model_class: Any) -> bool:
        return (
            hasattr(model_class, "model_json_schema")
            and hasattr(model_class, "model_validate_json")
        ) or (hasattr(model_class, "schema") and hasattr(model_class, "parse_raw"))

    @staticmethod
    def get_json_instruction(model_class: type[BaseModel]) -> str:
        """生成基于 JSON 的 Prompt 指令"""
        if not VLMSchemaManager._has_pydantic_schema_api(model_class):
            raise ValueError("model_class must be a Pydantic BaseModel class")
        if hasattr(model_class, "model_json_schema"):
            schema_json = model_class.model_json_schema()
        else:
            schema_json = model_class.schema()
        return f"""
请严格按照以下 JSON 模式返回结果。不要输出任何解释性文字或 Markdown 标签，只输出纯 JSON 字符串。
JSON Schema:
{schema_json}
"""

    @staticmethod
    def _coerce_response_text(response: Any) -> Optional[str]:
        if response is None:
            return None
        if isinstance(response, bytes):
            return response.decode("utf-8", errors="replace")
        if isinstance(response, (dict, list)):
            import json

            return json.dumps(response, ensure_ascii=False)
        if not isinstance(response, str):
            return str(response)
        return response

    @staticmethod
    def _validate_model_json(model_class: type[BaseModel], payload: str) -> BaseModel:
        if hasattr(model_class, "model_validate_json"):
            return model_class.model_validate_json(payload)
        return model_class.parse_raw(payload)

    @staticmethod
    def _strip_markdown_fence(response_text: str) -> str:
        import re

        fence_match = re.fullmatch(
            r"\s*```(?:json)?\s*(.*?)\s*```\s*",
            response_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fence_match:
            return fence_match.group(1).strip()
        return response_text.strip()

    @staticmethod
    def parse_response(
        model_class: type[BaseModel], response: Any
    ) -> Optional[BaseModel]:
        """解析 VLM 返回的字符串为模型对象"""
        if not VLMSchemaManager._has_pydantic_schema_api(model_class):
            logger.debug("Structured VLM model_class is not a Pydantic schema")
            return None

        response_text = VLMSchemaManager._coerce_response_text(response)
        if response_text is None or not response_text.strip():
            return None

        # 尝试清理文本（处理模型可能带有的 ```json 代码块）
        clean_response = VLMSchemaManager._strip_markdown_fence(response_text)

        try:
            return VLMSchemaManager._validate_model_json(
                model_class,
                clean_response,
            )
        except Exception:
            # 备选方案：尝试从字符串中寻找第一个 { 和 最后一个 }
            try:
                start = clean_response.find("{")
                end = clean_response.rfind("}") + 1
                if start != -1 and end != 0:
                    json_str = clean_response[start:end]
                    return VLMSchemaManager._validate_model_json(
                        model_class,
                        json_str,
                    )
            except Exception as _e:
                logger.debug(
                    "Structured VLM response parse failed: %s", _e, exc_info=True
                )
            return None


# =============================================================================
# 以下由 VLM 智能体追加（2026-02-21）
# VLMRouter 所需的标准请求/响应数据结构 + 后端枚举
# =============================================================================


class VLMBackend(Enum):
    """支持的 VLM 推理后端枚举。

    选择决策:
        - ``GEMINI``   → 云端 API（Google Gemini）
        - ``CLAUDE``   → 云端 API（Anthropic Claude）
        - ``LLAVA``    → 本地/私有化（LLaVA / Ollama）
    """

    GEMINI = "gemini"
    CLAUDE = "claude"
    LLAVA = "llava"
    OPENAI = "openai"
    MOCK = "mock"


@dataclass
class VLMRequest:
    """VLM 标准查询请求体。

    所有后端必须能处理此结构；frame 和 prompt 至少二选一。

    Attributes:
        prompt:   文字提问（必填）。
        frame:    可选的原始帧（numpy BGR 数组）；传递前应经隐私脱敏。
        image_path: 可选的本地图片路径，与 frame 二选一使用。
        backend:  显式指定后端，为 None 时由 VLMRouter 自动选择。
        detections: YOLO 推理结果（List[Dict]），供多模态上下文使用。
        max_tokens: 最大输出 token 数。
    """

    prompt: str
    frame: Optional[object] = None  # np.ndarray, 避免循环 import
    image_path: Optional[str] = None
    backend: Optional[VLMBackend] = None
    detections: List[dict] = field(default_factory=list)  # type: ignore
    max_tokens: int = 1024


@dataclass
class VLMResponse:
    """VLM 标准查询响应体。

    所有后端的返回值必须先转换为此结构，禁止直接透传原始 API 响应。

    Attributes:
        success:       是否成功。
        backend:       实际使用的后端。
        raw_text:      模型返回的原始文字。
        detections:    后端额外识别的对象列表（可为空）。
        latency_ms:    请求耗时（毫秒），由 VLMRouter 填充。
        error_message: 失败时的错误描述。
    """

    success: bool
    backend: VLMBackend
    raw_text: str
    detections: List[dict] = field(default_factory=list)  # type: ignore
    latency_ms: float = 0.0
    error_message: str = ""
    is_mocked: bool = False


try:
    from yolov8.utils.system.config_schema import VLMConfig
except Exception:  # pragma: no cover

    class VLMConfig(BaseModel):
        """Fallback schema used when the canonical config schema is unavailable."""

        backend: str = "gemini"
        max_tokens: int = 1024
        temperature: float = 0.2


__all__ = [
    "ObjectDiscovery",
    "RiskAssessment",
    "AlertAnalysis",
    "VLMSchemaManager",
    "VLMBackend",
    "VLMRequest",
    "VLMResponse",
    "VLMConfig",
]
