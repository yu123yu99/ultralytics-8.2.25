#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 大模型逻辑推理引擎 (VLM Reasoning Engine)
负责对视觉场景进行深度语义解读与风险评估。

支持多种后端:
- 本地模型: MiniCPM-V, LLaVA 等
- API: OpenAI GPT-4V, Google Gemini Vision, Anthropic Claude 3
"""

import torch
import numpy as np
from PIL import Image
import cv2
import time
import logging
from typing import Optional, List
import base64
import io

from yolov8.utils.common.hashing import hash_text

logger = logging.getLogger(__name__)


class VLMReasoner:
    """多模态大模型推理器 - 支持多后端"""

    def __init__(
        self, backend: str = "auto", model_id: Optional[str] = None, api_key: Optional[str] = None, device: str = "auto"
    ):
        """
        初始化 VLM 推理器

        Args:
            backend: 后端类型 ('local', 'api', 'auto', 'mock')
            model_id: 模型 ID 或路径
            api_key: API 密钥(用于 API 后端)
            device: 设备 ('cuda', 'cpu', 'auto')
        """
        self.backend = backend
        self.model_id = model_id or self._get_default_model(backend)
        self.api_key = api_key
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.tokenizer = None
        self.client = None

        # 自动检测后端
        if self.backend == "auto":
            self.backend = self._detect_backend()

        logger.info(f"[VLM] 初始化推理器: backend={self.backend}, model={self.model_id}")

        # 延迟初始化(按需加载)
        self._initialized = False

    def _get_default_model(self, backend: str) -> str:
        """获取默认模型"""
        defaults = {
            "local": "openbmb/MiniCPM-V-2",
            "api": "gpt-4-vision-preview",
            "mock": "mock-vlm",
            "qwen": "Qwen/Qwen-VL-Chat",
            "deepseek": "deepseek-ai/deepseek-vl-7b-chat",
            "yi": "Yi-VL-6B",
        }
        return defaults.get(backend, "mock-vlm")

    def _detect_backend(self) -> str:
        """自动检测可用的后端"""
        # 优先检查 API
        import os

        if os.getenv("OPENAI_API_KEY"):
            logger.info("[VLM] 检测到 OPENAI_API_KEY, 使用 API 后端")
            return "api"
        elif os.getenv("GOOGLE_API_KEY"):
            logger.info("[VLM] 检测到 GOOGLE_API_KEY, 使用 API 后端")
            return "api"
        elif os.getenv("DASHSCOPE_API_KEY"):  # 阿里云 DashScope (Qwen)
            logger.info("[VLM] 检测到 DASHSCOPE_API_KEY, 使用 Qwen 后端")
            return "qwen"

        # 检查本地模型
        if torch.cuda.is_available():
            logger.info("[VLM] 检测到 CUDA, 尝试使用本地模型")
            return "local"

        # 降级到 mock 模式
        logger.warning("[VLM] 未检测到 API 密钥或 CUDA, 使用 mock 模式")
        return "mock"

    def _lazy_init(self):
        """延迟初始化 - 按需加载模型"""
        if self._initialized:
            return

        try:
            if self.backend == "local":
                self._init_local_backend()
            elif self.backend == "api":
                self._init_api_backend()
            elif self.backend == "mock":
                logger.info("[VLM] 使用 mock 模式(演示版本)")

            self._initialized = True
            logger.info(f"[VLM] 后端初始化成功: {self.backend}")

        except Exception as e:
            logger.error(f"[VLM] 后端初始化失败: {e}")
            logger.warning("[VLM] 降级到 mock 模式")
            self.backend = "mock"
            self._initialized = True

    def _init_local_backend(self):
        """初始化本地 VLM 模型"""
        try:
            from transformers import AutoModel, AutoTokenizer

            logger.info(f"[VLM] 加载本地模型: {self.model_id}")

            self.model = AutoModel.from_pretrained(
                self.model_id, trust_remote_code=True, device_map="auto" if self.device == "cuda" else None
            )

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)

            if self.device == "cuda" and hasattr(self.model, "to"):
                self.model = self.model.to(self.device)

            logger.info("[VLM] 本地模型加载成功")

        except ImportError:
            logger.error("[VLM] transformers 未安装, 请运行: pip install transformers")
            raise
        except Exception as e:
            logger.error(f"[VLM] 本地模型加载失败: {e}")
            raise

    def _init_api_backend(self):
        """初始化 API 后端"""
        try:
            # OpenAI API
            if "gpt" in self.model_id.lower():
                try:
                    from openai import OpenAI

                    self.client = OpenAI(api_key=self.api_key)
                    logger.info(f"[VLM] OpenAI API 初始化成功: {self.model_id}")
                except ImportError:
                    logger.error("[VLM] openai 未安装, 请运行: pip install openai")
                    raise

            # Google Gemini API
            elif "gemini" in self.model_id.lower():
                try:
                    import google.generativeai as genai

                    genai.configure(api_key=self.api_key)
                    self.client = genai.GenerativeModel(self.model_id)
                    logger.info(f"[VLM] Gemini API 初始化成功: {self.model_id}")
                except ImportError:
                    logger.error("[VLM] google-generativeai 未安装, 请运行: pip install google-generativeai")
                    raise

            # Anthropic Claude API
            elif "claude" in self.model_id.lower():
                try:
                    from anthropic import Anthropic

                    self.client = Anthropic(api_key=self.api_key)
                    logger.info(f"[VLM] Claude API 初始化成功: {self.model_id}")
                except ImportError:
                    logger.error("[VLM] anthropic 未安装, 请运行: pip install anthropic")
                    raise

            else:
                raise ValueError(f"不支持的 API 模型: {self.model_id}")

        except Exception as e:
            logger.error(f"[VLM] API 初始化失败: {e}")
            raise

    def reason_scene(self, frame: np.ndarray, prompt: str = "请分析当前画面中是否存在异常行为或安全隐患。") -> str:
        """
        对全场景进行逻辑建模与分析

        Args:
            frame: 输入帧 (numpy array, BGR格式)
            prompt: 分析提示词

        Returns:
            分析结果文本
        """
        self._lazy_init()

        if self.backend == "local":
            return self._reason_local(frame, prompt)
        elif self.backend == "api":
            return self._reason_api(frame, prompt)
        else:  # mock
            return self._simulate_vlm_output(prompt)

    def _reason_local(self, frame: np.ndarray, prompt: str) -> str:
        """本地模型推理"""
        try:
            # 转换图像格式
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # 构建输入
            messages = [
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
            ]

            # 推理
            with torch.no_grad():
                response = self.model.chat(image=image, msgs=messages, tokenizer=self.tokenizer)

            return response

        except Exception as e:
            logger.error(f"[VLM] 本地推理失败: {e}")
            return f"推理失败: {str(e)}"

    def _reason_api(self, frame: np.ndarray, prompt: str) -> str:
        """API 推理"""
        try:
            # 转换图像为 base64
            image_base64 = self._frame_to_base64(frame)

            # OpenAI API
            if "gpt" in self.model_id.lower():
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                            ],
                        }
                    ],
                    max_tokens=500,
                )
                return response.choices[0].message.content

            # Google Gemini API
            elif "gemini" in self.model_id.lower():
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                response = self.client.generate_content([prompt, image])
                return response.text

            # Anthropic Claude API
            elif "claude" in self.model_id.lower():
                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=500,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/jpeg", "data": image_base64},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                )
                return response.content[0].text

        except Exception as e:
            logger.error(f"[VLM] API 推理失败: {e}")
            return f"API 推理失败: {str(e)}"

    def _frame_to_base64(self, frame: np.ndarray) -> str:
        """将帧转换为 base64 编码"""
        # 转换为 RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)

        # 编码为 JPEG
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)

        # Base64 编码
        return base64.b64encode(buffer.read()).decode("utf-8")

    def _simulate_vlm_output(self, prompt: str) -> str:
        """演示用的模拟逻辑反馈"""
        responses = [
            "⚠️ 风险识别:检测到一名人员在非工作时段进入受限区域,且并未佩戴安全带,建议立即核查。",
            "✅ 场景描述:当前厂区运行稳定,目标人员正在进行标准化设备维护,未发现违规动作。",
            "🚨 预警提示:画面右侧出现不明烟雾,结合 YOLO 检测到的异常阴影,不排除火灾初期隐患。",
            "ℹ️ 正常状态:当前画面显示正常工作场景,所有人员均佩戴安全装备,无异常行为。",
        ]
        response_index = int(hash_text(prompt)[:8], 16) % len(responses)
        return responses[response_index]

    def generate_incident_report(self, frames: List[np.ndarray]) -> str:
        """
        为黑匣子视频生成事故简报

        Args:
            frames: 视频帧列表

        Returns:
            事故分析报告
        """
        if not frames:
            return "无可分析数据。"

        # 抽取关键帧 (通常是中间帧或检测到异常的第一帧)
        key_frame = frames[len(frames) // 2]

        # 分析关键帧
        analysis = self.reason_scene(key_frame, prompt="请详细分析这个场景中发生了什么,是否存在安全隐患或异常情况。")

        # 生成报告
        report = (
            f"--- 📊 AI 事故分析简报 ---\n"
            f"分析时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"分析帧数: {len(frames)}\n"
            f"关键帧位置: 第 {len(frames) // 2} 帧\n\n"
            f"视觉结论:\n{analysis}\n\n"
            f"行为建议: 建议启动现场核查程序,回溯黑匣子导出视频获取更多细节。\n"
            f"-------------------------"
        )

        return report

    def set_backend(self, backend: str, model_id: Optional[str] = None, api_key: Optional[str] = None):
        """
        动态切换后端

        Args:
            backend: 新后端类型
            model_id: 新模型 ID
            api_key: 新 API 密钥
        """
        self.backend = backend
        if model_id:
            self.model_id = model_id
        if api_key:
            self.api_key = api_key

        # 重置初始化状态
        self._initialized = False
        self.model = None
        self.tokenizer = None
        self.client = None

        logger.info(f"[VLM] 切换后端: {backend}, 模型: {self.model_id}")


# 便捷函数
def create_vlm_reasoner(config: dict = None) -> VLMReasoner:
    """
    根据配置创建 VLM 推理器

    Args:
        config: 配置字典,包含 backend, model_id, api_key 等

    Returns:
        VLMReasoner 实例
    """
    if config is None:
        config = {}

    return VLMReasoner(
        backend=config.get("backend", "auto"),
        model_id=config.get("model_id"),
        api_key=config.get("api_key"),
        device=config.get("device", "auto"),
    )


# 示例用法
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)

    # 示例 1: 使用 mock 模式
    print("=== 示例 1: Mock 模式 ===")
    vlm = VLMReasoner(backend="mock")
    result = vlm.reason_scene(np.zeros((480, 640, 3), dtype=np.uint8), "分析这个场景")
    print(f"结果: {result}\n")

    # 示例 2: 使用 API 模式 (需要 API 密钥)
    print("=== 示例 2: API 模式 ===")
    import os

    if os.getenv("OPENAI_API_KEY"):
        vlm_api = VLMReasoner(backend="api", model_id="gpt-4-vision-preview", api_key=os.getenv("OPENAI_API_KEY"))
        print("API 后端已初始化")
    else:
        print("未设置 OPENAI_API_KEY, 跳过 API 示例")
