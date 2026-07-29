#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM (Vision Language Model) 集成框架
支持多种 VLM 后端
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
from abc import ABC, abstractmethod
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Union

from yolov8.utils.common.hashing import hash_text
from yolov8.utils.shared_buffer import SharedImageBuffer
from yolov8.vlm.vlm_schema import (
    AlertAnalysis,
    VLMSchemaManager,
)
from yolov8.vlm.vlm_router import VLMCloudRouter
from yolov8.vlm.semantic_cache import (
    ISemanticCacheDatabase,
    DefaultSemanticCacheDatabase,
    SemanticCacheManager,
)

logger = logging.getLogger(__name__)
_QUEUE_STOP = object()


class VLMBackend(ABC):
    """VLM 后端抽象基类"""

    def __init__(
        self, model_path: Optional[str] = None, logger: Optional[logging.Logger] = None
    ):
        """
        初始化 VLM 后端

        Args:
            model_path: 模型路径
            logger: 日志记录器
        """
        self.model_path = model_path
        self.logger = logger or logging.getLogger(__name__)
        self.model = None
        self.tokenizer = None
        from yolov8.utils.config import ConfigManager

        self.router = VLMCloudRouter(ConfigManager())
        self._warmup_complete = False

    def _get_adaptive_precision(self) -> str:
        """根据剩余显存自动选择推荐精度"""
        try:
            from yolov8.utils.common.env_config import get_config_manager

            cm = get_config_manager()
            cpu_p = cm.get("vlm.adaptive_precision.cpu_precision", "fp32")
            fallback_p = cm.get("vlm.adaptive_precision.fallback", "fp16")
            t_int4 = float(cm.get("vlm.adaptive_precision.threshold_int4", 6.0))
            t_int8 = float(cm.get("vlm.adaptive_precision.threshold_int8", 12.0))
        except Exception:
            cpu_p = "fp32"
            fallback_p = "fp16"
            t_int4 = 6.0
            t_int8 = 12.0

        try:
            import torch

            if not torch.cuda.is_available():
                return cpu_p

            # 获取剩余显存 (单位: GB)
            free_memory = torch.cuda.mem_get_info()[0] / (1024**3)

            if free_memory < t_int4:
                return "int4"  # 显存极限制：使用 4-bit
            elif free_memory < t_int8:
                return "int8"  # 显存一般：使用 8-bit
            else:
                return fallback_p
        except Exception as e:
            self.logger.warning(f"自适应精度检测失败: {e}, 默认使用 {fallback_p}")
            return fallback_p

    @abstractmethod
    def load_model(self):
        """加载模型"""
        pass

    @abstractmethod
    def analyze_image(self, image_path: str, prompt: str) -> str:
        """
        分析图像

        Args:
            image_path: 图像路径
            prompt: 提示词

        Returns:
            分析结果
        """
        pass

    @abstractmethod
    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        """生成报告"""
        pass

    def analyze_batch(self, images: List[str], prompts: List[str]) -> List[str]:
        """
        批量分析图像的默认实现（如果后端未重写，则退回到串行执行）
        """
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have the same length")
        return [
            self.analyze_image(img, pt)
            for img, pt in zip(images, prompts, strict=True)
        ]


class MiniCPMBackend(VLMBackend):
    """MiniCPM-V 后端"""

    def load_model(self, precision: str = "auto"):
        """加载 MiniCPM-V 模型"""
        if precision == "auto":
            precision = self._get_adaptive_precision()
            self.logger.info(f"VLM: 已自动选择最优推理精度 -> {precision}")

        try:
            from transformers import AutoModel, AutoTokenizer
            import torch

            self.logger.info(
                f"加载 MiniCPM-V 模型: {self.model_path} (精度: {precision})"
            )

            # 配置量化参数
            load_params = {
                "pretrained_model_name_or_path": self.model_path,
                "trust_remote_code": True,
                "device_map": "auto",
            }

            if precision == "int4":
                from transformers import BitsAndBytesConfig

                load_params["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            elif precision == "int8":
                load_params["load_in_8bit"] = True
            elif precision == "fp16":
                load_params["torch_dtype"] = torch.float16

            self.model = AutoModel.from_pretrained(**load_params)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )

            self.model.eval()
            self.logger.info(f"✓ MiniCPM-V 模型加载成功 (Precision: {precision})")

        except Exception as e:
            self.logger.error(f"加载 MiniCPM-V 模型失败: {e}")
            raise

    def analyze_image(self, image_path: str, prompt: str) -> str:
        """使用 MiniCPM-V 分析图像"""
        if self.model is None:
            self.load_model()

        try:
            from PIL import Image

            image = Image.open(image_path).convert("RGB")

            response = self.model.chat(
                image=image,
                msgs=[{"role": "user", "content": prompt}],
                tokenizer=self.tokenizer,
            )

            return response

        except Exception as e:
            self.logger.error(f"MiniCPM 分析图像失败: {e}")
            return f"Error: {e}"

    def analyze_batch(self, images: List[str], prompts: List[str]) -> List[str]:
        """批量分析接口"""
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have the same length")
        return self._inference_batch(images, prompts)

    def _inference_batch(self, images: List[str], prompts: List[str]) -> List[str]:
        """[高性能推理] 真正的 Tensor-Level 批处理实现"""
        if self.model is None:
            self.load_model()

        try:
            from PIL import Image
            import torch

            pil_images = [Image.open(img).convert("RGB") for img in images]

            if hasattr(self.model, "chat"):
                with torch.inference_mode():
                    responses = self.model.chat(
                        image=pil_images,
                        msgs=[[{"role": "user", "content": pt}] for pt in prompts],
                        tokenizer=self.tokenizer,
                        batch_size=len(images),
                    )
                return responses if isinstance(responses, list) else [responses]

            return [
                self.analyze_image(img, pt)
                for img, pt in zip(images, prompts, strict=True)
            ]

        except Exception as e:
            self.logger.error(f"MiniCPM 批处理推理失败: {e}")
            return [f"Error: {e}"] * len(images)

    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        """生成分析报告"""
        report_parts = []

        for idx, image_path in enumerate(images):
            prompt = f"""请分析这张图像中的目标检测结果。
            
上下文信息:
- 检测到的对象: {context.get("detected_objects", [])}
- 置信度: {context.get("confidence", [])}
- 时间: {context.get("timestamp", "N/A")}

请提供:
1. 场景描述
2. 主要对象分析
3. 潜在问题或异常
4. 建议措施
"""

            analysis = self.analyze_image(image_path, prompt)
            report_parts.append(f"## 图像 {idx + 1} 分析\n\n{analysis}\n")

        full_report = "\n".join(report_parts)
        return full_report


class APIBackend(VLMBackend):
    """API 后端（OpenAI GPT-4V, Google Gemini 等）— 保留供单元测试向下兼容"""

    def __init__(
        self, api_type: str = "openai", api_key: Optional[str] = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.api_type = api_type
        self.api_key = api_key or self._get_api_key()

    def _get_api_key(self) -> Optional[str]:
        if self.api_type == "openai":
            return os.getenv("OPENAI_API_KEY")
        elif self.api_type == "gemini":
            return os.getenv("GOOGLE_API_KEY")
        elif self.api_type == "claude":
            return os.getenv("ANTHROPIC_API_KEY")
        return None

    def load_model(self):
        self.logger.info(f"使用 {self.api_type} API 后端")

    def _validate_api_request(self, image_path: str, prompt: str) -> Optional[str]:
        if isinstance(image_path, os.PathLike):
            image_path = os.fspath(image_path)
        if not isinstance(image_path, str) or not image_path.strip():
            return "image_path must be a non-empty path string"
        if not isinstance(prompt, str) or not prompt.strip():
            return "prompt must be a non-empty string"
        if self.api_type in {"openai", "gemini", "claude"} and not self.api_key:
            return f"{self.api_type} API key is not configured"
        if self.api_type in {"openai", "gemini"} and not Path(image_path).is_file():
            return f"image file not found: {image_path}"
        return None

    def analyze_image(self, image_path: str, prompt: str) -> str:
        validation_error = self._validate_api_request(image_path, prompt)
        if validation_error:
            self.logger.warning("API request rejected: %s", validation_error)
            return f"API 调用失败: {validation_error}"

        try:
            if self.api_type == "openai":
                from .openai_backend import OpenAIBackend

                backend = OpenAIBackend(api_key=self.api_key, logger=self.logger)
                res = backend.analyze_image(image_path, prompt)
            elif self.api_type == "gemini":
                from .gemini_backend import GeminiBackend

                backend = GeminiBackend(api_key=self.api_key, logger=self.logger)
                res = backend.analyze_image(image_path, prompt)
            elif self.api_type == "claude":
                from .claude_backend import ClaudeBackend

                backend = ClaudeBackend(api_key=self.api_key, logger=self.logger)
                res = backend.analyze_image(image_path, prompt)
            else:
                return f"不支持的 API 类型: {self.api_type}"

            # 如果底层独立后端返回 Error，则包装成 API 调用失败，并输出对应云端的 Error 日志
            if res.startswith("Error:"):
                err_msg = res[6:].strip()
                if self.api_type == "gemini":
                    self.logger.error(f"Gemini API 调用失败: {err_msg}")
                elif self.api_type == "claude":
                    self.logger.error(f"Claude API 调用失败: {err_msg}")
                elif self.api_type == "openai":
                    self.logger.error(f"OpenAI API 调用失败: {err_msg}")
                return f"API 调用失败: {err_msg}"
            return res
        except Exception as e:
            if self.api_type == "gemini":
                self.logger.error(f"Gemini API 调用失败: {e}")
            elif self.api_type == "claude":
                self.logger.error(f"Claude API 调用失败: {e}")
            elif self.api_type == "openai":
                self.logger.error(f"OpenAI API 调用失败: {e}")
            return f"API 调用失败: {str(e)}"

    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        report_parts = []
        for idx, image_path in enumerate(images):
            prompt = f"请分析这张目标检测结果图像。\n\n上下文: {context}\n\n请提供详细分析报告。"
            analysis = self.analyze_image(image_path, prompt)
            report_parts.append(f"## 图像 {idx + 1}\n\n{analysis}\n")
        return "\n".join(report_parts)


class VLMManager:
    """VLM 管理器"""

    @property
    def cache_manager(self) -> SemanticCacheManager:
        """惰性初始化缓存管理器，并随时在测试用例篡改 semantic_cache/logger 后进行双向对齐"""
        if getattr(self, "_cache_manager", None) is None:
            db_h = getattr(self, "_db_handler", None)
            limit = self._get_semantic_cache_limit()
            logger = getattr(self, "logger", None)
            self._cache_manager = SemanticCacheManager(
                db_handler=db_h, max_entries=limit, logger=logger
            )
            # 关联现有字典（如果存在）
            if hasattr(self, "semantic_cache") and isinstance(
                self.semantic_cache, dict
            ):
                self._cache_manager.memory_cache = self.semantic_cache
            else:
                self.semantic_cache = self._cache_manager.memory_cache
        else:
            # 强同步机制，应对测试用例中途重新给 semantic_cache/logger 赋值的边界情况
            if hasattr(self, "semantic_cache"):
                self._cache_manager.memory_cache = self.semantic_cache
            if hasattr(self, "logger"):
                self._cache_manager.logger = self.logger
        return self._cache_manager

    @cache_manager.setter
    def cache_manager(self, value: SemanticCacheManager) -> None:
        self._cache_manager = value
        if value is not None:
            self.semantic_cache = value.memory_cache

    @property
    def db_handler(self) -> ISemanticCacheDatabase:
        if getattr(self, "_db_handler", None) is None:
            return self.cache_manager.db_handler
        return self._db_handler

    @db_handler.setter
    def db_handler(self, value: Optional[ISemanticCacheDatabase]) -> None:
        self._db_handler = value or DefaultSemanticCacheDatabase()
        if getattr(self, "_cache_manager", None) is not None:
            self.cache_manager.db_handler = self._db_handler

    def __init__(
        self,
        backend: str = "auto",
        model_path: Optional[str] = None,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        db_handler: Optional[ISemanticCacheDatabase] = None,
    ):
        """
        初始化 VLM 管理器

        Args:
            backend: 后端类型 (auto, minicpm, llava, openai, gemini, claude, mock)
            model_path: 模型路径（本地模型）
            api_key: API 密钥（API 后端）
            logger: 日志记录器
            db_handler: 语义缓存数据库处理器 (抽象接口)
        """
        self.logger = logger or logging.getLogger(__name__)
        self.config = self._load_vlm_config()
        self._vlm_closed = False

        # 显式保存传入的 db_handler
        self._db_handler = db_handler or DefaultSemanticCacheDatabase()

        # 显式触发并绑定 cache_manager 和 semantic_cache
        _ = self.cache_manager

        self.backend = self._create_backend(backend, model_path, api_key)

        # ✅ 新增：零拷贝共享缓冲区
        self.shm_buffer = SharedImageBuffer("vlm_shared_frame", (640, 640, 3))
        self.shm_buffer.attach()

        # ✅ 新增：异步预热 (Warmup)
        self._warmup_thread = None
        self.start_warmup()

    def _load_vlm_config(self) -> Dict[str, Any]:
        """加载 VLM 特定配置"""
        try:
            from yolov8.utils.config import ConfigManager

            return ConfigManager().get("vlm", default={})
        except Exception:
            return {}

    def start_warmup(self):
        """后台预热后端模型"""
        self._warmup_thread = threading.Thread(target=self._warmup_worker, daemon=True)
        self._warmup_thread.start()

    def _shutdown_timeout(self, timeout_sec: Optional[float]) -> float:
        configured = (
            self.config.get("shutdown_timeout_sec")
            if timeout_sec is None
            else timeout_sec
        )
        try:
            timeout = float(configured)
        except (TypeError, ValueError) as exc:
            raise ValueError("vlm.shutdown_timeout_sec must be a positive number") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("vlm.shutdown_timeout_sec must be a positive number")
        return timeout

    def close(self, timeout_sec: Optional[float] = None) -> bool:
        """Release the warmup thread, backend and shared-memory handle."""
        if self._vlm_closed:
            return True
        timeout = self._shutdown_timeout(timeout_sec)
        warmup_thread = getattr(self, "_warmup_thread", None)
        if (
            warmup_thread is not None
            and warmup_thread.is_alive()
            and warmup_thread is not threading.current_thread()
        ):
            warmup_thread.join(timeout=timeout)
        if warmup_thread is not None and warmup_thread.is_alive():
            self.logger.warning(
                "VLM warmup thread did not stop within %.2f seconds",
                timeout,
            )
            return False

        success = True
        backend_close = getattr(getattr(self, "backend", None), "close", None)
        if callable(backend_close):
            try:
                backend_close()
            except Exception:
                self.logger.warning("VLM backend cleanup failed", exc_info=True)
                success = False
        shared_buffer = getattr(self, "shm_buffer", None)
        if shared_buffer is not None:
            try:
                shared_buffer.close()
            except Exception:
                self.logger.warning("VLM shared-memory cleanup failed", exc_info=True)
                success = False
        self._vlm_closed = success
        return success

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _warmup_worker(self):
        """预热作业"""
        try:
            from yolov8.utils.resource_context import MemoryOrchestrator

            self.logger.info("[VLMManager] Starting asynchronous warmup...")

            required_gb = float(self.config.get("heavy_model_gb", 6.0))
            MemoryOrchestrator().prepare_for_heavy_model(required_gb=required_gb)

            precision = self.config.get("precision", "fp16")
            self.backend.load_model(precision=precision)
            self.logger.info("[VLMManager] Warmup completed successfully.")
        except Exception as e:
            self.logger.warning(f"[VLMManager] Warmup failed: {e}")

    def _create_backend(
        self, backend: str, model_path: Optional[str], api_key: Optional[str]
    ) -> VLMBackend:
        """创建后端实例"""
        backend = backend.lower()

        # 本地模型后端
        if backend == "minicpm":
            return MiniCPMBackend(model_path=model_path, logger=self.logger)
        elif backend == "llava":
            from .llava_backend import LLaVABackend as LLaVABackendImpl

            return LLaVABackendImpl(model_path=model_path, logger=self.logger)

        # API 后端（统一使用并实例化 APIBackend 以保持测试断言一致）
        elif backend == "openai":
            cls = globals().get("APIBackend", APIBackend)
            return cls(api_type="openai", api_key=api_key, logger=self.logger)
        elif backend == "claude":
            from .claude_backend import ClaudeBackend

            return ClaudeBackend(api_key=api_key, logger=self.logger)
        elif backend == "gemini":
            from .gemini_backend import GeminiBackend

            return GeminiBackend(api_key=api_key, logger=self.logger)
        elif backend == "mock":
            return MockBackend(logger=self.logger)

        # 自动选择
        elif backend == "auto":
            import os

            # 优先级 1: 本地模型
            if model_path and Path(model_path).exists():
                if "llava" in model_path.lower():
                    self.logger.info("自动选择: LLaVA 本地模型")
                    from .llava_backend import LLaVABackend as LLaVABackendImpl

                    return LLaVABackendImpl(model_path=model_path, logger=self.logger)
                else:
                    self.logger.info("自动选择: MiniCPM 本地模型")
                    return MiniCPMBackend(model_path=model_path, logger=self.logger)

            # 优先级 2: API 后端
            if os.getenv("ANTHROPIC_API_KEY"):
                self.logger.info("自动选择: Claude API")
                from .claude_backend import ClaudeBackend

                return ClaudeBackend(logger=self.logger)
            elif os.getenv("GOOGLE_API_KEY"):
                self.logger.info("自动选择: Gemini API")
                from .gemini_backend import GeminiBackend

                return GeminiBackend(logger=self.logger)
            elif os.getenv("OPENAI_API_KEY"):
                self.logger.info("自动选择: OpenAI API")
                cls = globals().get("APIBackend", APIBackend)
                return cls(api_type="openai", logger=self.logger)

            # 默认: Mock 模式
            self.logger.warning("未找到可用的 VLM 后端，使用 Mock 模式")
            return MockBackend(logger=self.logger)

        else:
            raise ValueError(f"不支持的后端类型: {backend}")

    @staticmethod
    def _normalize_image_path_input(
        image_path: Union[str, os.PathLike], field_name: str = "image_path"
    ) -> str:
        if isinstance(image_path, os.PathLike):
            image_path = os.fspath(image_path)
        if not isinstance(image_path, str) or not image_path.strip():
            raise ValueError(f"{field_name} must be a non-empty path string")
        return image_path

    @staticmethod
    def _validate_prompt_input(prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        return prompt

    @staticmethod
    def _coerce_backend_text(value: Any, field_name: str = "result") -> str:
        if value is None:
            raise RuntimeError(f"{field_name} returned an empty result")
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        elif isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        elif not isinstance(value, str):
            value = str(value)

        if not value.strip():
            raise RuntimeError(f"{field_name} returned an empty result")
        return value

    def _normalize_batch_inputs(
        self,
        images: List[str],
        prompts: List[str],
    ) -> tuple[List[str], List[str]]:
        if not isinstance(images, (list, tuple)):
            raise ValueError("images must be a list")
        if not isinstance(prompts, (list, tuple)):
            raise ValueError("prompts must be a list")
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have the same length")

        normalized_images = [
            self._normalize_image_path_input(image, field_name=f"images[{idx}]")
            for idx, image in enumerate(images)
        ]
        normalized_prompts = [self._validate_prompt_input(prompt) for prompt in prompts]
        return normalized_images, normalized_prompts

    def _coerce_batch_results(
        self,
        responses: Any,
        expected_count: int,
    ) -> List[str]:
        if not isinstance(responses, (list, tuple)):
            raise RuntimeError("VLM batch returned a non-list result")
        if len(responses) != expected_count:
            raise RuntimeError(
                "VLM batch returned "
                f"{len(responses)} responses for {expected_count} requests"
            )
        return [
            self._coerce_backend_text(
                response,
                field_name=f"VLM batch result[{idx}]",
            )
            for idx, response in enumerate(responses)
        ]

    @staticmethod
    def _is_error_response(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        text = str(value).strip().lower()
        if not text:
            return True
        return (
            text.startswith("error")
            or text.startswith("failed")
            or "unavailable" in text
            or "调用失败" in text
            or "未安装" in text
        )

    def _get_semantic_cache_limit(self) -> int:
        try:
            config = getattr(self, "config", {})
            limit_value = float(config.get("semantic_cache_max_entries"))
            if not math.isfinite(limit_value):
                raise ValueError("semantic cache limit must be finite")
            limit = int(limit_value)
        except (OverflowError, TypeError, ValueError):
            from yolov8.utils.common.env_config import get_config_manager

            try:
                limit = int(
                    get_config_manager().get("vlm.semantic_cache_max_entries", 200)
                )
            except Exception:
                limit = 200
        return max(1, limit)

    def _trim_semantic_cache(self) -> None:
        """向后兼容原有单元测试对缓存修剪方法的调用"""
        return self.cache_manager.trim()

    def _discard_semantic_cache_key(self, cache_key: str) -> None:
        """向后兼容原有单元测试对放弃缓存方法的调用"""
        return self.cache_manager.discard(cache_key)

    @staticmethod
    def _semantic_cache_keys(image_hash: str, prompt: str) -> tuple[str, str]:
        current_key = f"{image_hash}_{hash_text(prompt)}"
        legacy_key = (
            f"{image_hash}_"
            f"{hash_text(prompt, algorithm='md5', used_for_security=False)}"
        )
        return current_key, legacy_key

    def analyze(self, image_path: str, prompt: str, use_shm: bool = False) -> str:
        """分析图像 (支持语义缓存与零拷贝读取)"""
        image_path = self._normalize_image_path_input(image_path)
        prompt = self._validate_prompt_input(prompt)

        # 1. 缓存查询
        img_hash = self._get_image_hash(image_path if not use_shm else "shm_buffer")
        cache_key, legacy_cache_key = self._semantic_cache_keys(img_hash, prompt)

        # L1: 内存命中
        for candidate_key in (cache_key, legacy_cache_key):
            if candidate_key not in self.semantic_cache:
                continue
            cached = self.cache_manager._coerce_cached_result(
                self.semantic_cache[candidate_key]
            )
            if cached is not None:
                if candidate_key != cache_key:
                    self.cache_manager.upsert(cache_key, cached)
                    self.cache_manager.discard(candidate_key)
                return f"[L1-Memory-Cached] {cached}"
            self.cache_manager.discard(candidate_key)

        # L2: 数据库持久化命中
        try:
            for candidate_key in (cache_key, legacy_cache_key):
                db_res = self.cache_manager.db_handler.query_semantic_cache(
                    candidate_key
                )
                cached = self.cache_manager._coerce_cached_result(db_res)
                if cached is not None:
                    if candidate_key == cache_key:
                        self.semantic_cache[cache_key] = cached
                    else:
                        self.cache_manager.upsert(cache_key, cached)
                    return f"[L2-DB-Cached] {cached}"
        except Exception as exc:
            self.logger.debug(
                "VLM semantic cache lookup skipped: %s", exc, exc_info=True
            )

        try:
            if use_shm and self.shm_buffer.buffer is not None:
                # 在锁内部执行内存拷贝
                with self.shm_buffer.lock:
                    buf = self.shm_buffer.buffer
                    frame_copy = buf.copy() if hasattr(buf, "copy") else buf

                if hasattr(frame_copy, "shape") and hasattr(frame_copy, "dtype"):
                    import cv2

                    os.makedirs(
                        os.path.dirname(os.path.abspath(image_path)), exist_ok=True
                    )
                    if not cv2.imwrite(image_path, frame_copy):
                        raise RuntimeError(
                            f"failed to write shared-memory frame to {image_path}"
                        )
                else:
                    self.logger.debug(
                        "VLM shared-memory buffer is not an image array; falling back to image path"
                    )

                result = self._coerce_backend_text(
                    self.backend.analyze_image(image_path, prompt),
                    "VLM analysis",
                )
            else:
                result = self._coerce_backend_text(
                    self.backend.analyze_image(image_path, prompt),
                    "VLM analysis",
                )
        except Exception as e:
            self.logger.error(f"VLM 推理执行时发生严重崩溃: {str(e)}", exc_info=True)
            raise RuntimeError(f"VLM 端点 analysis 中断: {str(e)}") from e

        # 3. 写入缓存并持久化
        self.cache_manager.upsert(cache_key, result)

        return result

    def analyze_structured(
        self, image_path: str, prompt: str, model_class: Any = AlertAnalysis
    ) -> Any:
        """结构化分析接口，支持主备故障转移。"""
        image_path = self._normalize_image_path_input(image_path)
        prompt = self._validate_prompt_input(prompt)
        if model_class is None:
            raise ValueError("model_class must not be None")

        instruction = VLMSchemaManager.get_json_instruction(model_class)
        full_prompt = f"{prompt}\n\n{instruction}"

        backends_to_try = [
            ("Main", lambda: self.backend),
            ("Gemini", lambda: self._get_backend_instance("gemini")),
            ("OpenAI", lambda: self._get_backend_instance("openai")),
            ("Mock", lambda: self._get_backend_instance("mock")),
        ]

        for name, provider in backends_to_try:
            try:
                backend_obj = provider()
                if backend_obj is None:
                    continue

                if hasattr(backend_obj, "analyze_image_robust"):
                    raw_response = backend_obj.analyze_image_robust(
                        image_path, full_prompt
                    )
                else:
                    raw_response = backend_obj.analyze_image(image_path, full_prompt)

                if self._is_error_response(raw_response):
                    self.logger.warning(f"VLM [{name}] 返回错误结果，尝试下一级")
                    continue

                raw_text = self._coerce_backend_text(
                    raw_response,
                    f"VLM [{name}] response",
                )
                structured_obj = VLMSchemaManager.parse_response(
                    model_class,
                    raw_text,
                )
                if structured_obj is not None:
                    self.logger.info(f"VLM [{name}] 推理成功")
                    return structured_obj

                self.logger.warning(
                    f"VLM [{name}] 返回成功但无法解析为 Schema，尝试下一级"
                )
            except Exception as e:
                self.logger.warning(f"VLM [{name}] 失败，尝试下一级: {e}")
                continue
        self.logger.error("所有 VLM 后端（包括 Mock）均无法提供服务")
        return None

    def _get_backend_instance(self, backend_type: str) -> Optional[VLMBackend]:
        """按需获取后端实例"""
        try:
            return self._create_backend(backend_type, None, None)
        except Exception:
            return None

    def analyze_batch(self, images: List[str], prompts: List[str]) -> List[str]:
        """批量分析接口"""
        normalized_images, normalized_prompts = self._normalize_batch_inputs(
            images,
            prompts,
        )
        responses = self.backend.analyze_batch(
            normalized_images,
            normalized_prompts,
        )
        return self._coerce_batch_results(responses, len(normalized_images))

    def _get_image_hash(self, path: str) -> str:
        """获取图像语义签名"""
        path_obj = Path(path)
        if path != "shm_buffer" and path_obj.is_file():
            try:
                hasher = hashlib.sha256()
                hasher.update(str(path_obj.resolve()).encode("utf-8", errors="ignore"))
                with path_obj.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        hasher.update(chunk)
                return hasher.hexdigest()
            except Exception as exc:
                self.logger.debug(
                    "VLM image content hashing failed: %s", exc, exc_info=True
                )
        return hash_text(path)

    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        """生成报告"""
        if not isinstance(images, (list, tuple)) or not images:
            raise ValueError("images must be a non-empty list")
        normalized_images = [
            self._normalize_image_path_input(image, field_name=f"images[{idx}]")
            for idx, image in enumerate(images)
        ]
        if not isinstance(context, dict):
            raise ValueError("context must be a dictionary")
        return self._coerce_backend_text(
            self.backend.generate_report(normalized_images, context),
            "VLM report",
        )


class OptimizedVLMManager(VLMManager):
    """高性能队列驱动 VLM 管理器"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._request_queue = queue.Queue()
        self._batch_timeout = float(self.config.get("batch_timeout", 0.1))
        self._max_batch_size = int(self.config.get("max_batch_size", 4))
        if not math.isfinite(self._batch_timeout) or self._batch_timeout <= 0:
            raise ValueError("vlm.batch_timeout must be a positive number")
        if self._max_batch_size <= 0:
            raise ValueError("vlm.max_batch_size must be a positive integer")
        self._stop_event = threading.Event()
        self._queue_state_lock = threading.Lock()
        self._queue_closing = False
        self._queue_closed = False
        self._worker_thread = threading.Thread(
            target=self._inference_worker, daemon=True
        )
        self._worker_thread.start()
        self.logger.info("[OptimizedVLMManager] Concurrent inference engine started.")

    def _inference_worker(self):
        """核心推理工作流：聚合 -> 推理 -> 分发"""
        import time

        while not self._stop_event.is_set():
            first_request = self._request_queue.get()
            if first_request is _QUEUE_STOP:
                self._stop_event.set()
                break

            batch_reqs = [first_request]
            deadline = time.monotonic() + self._batch_timeout

            while len(batch_reqs) < self._max_batch_size:
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    req = self._request_queue.get(timeout=remaining)
                    if req is _QUEUE_STOP:
                        self._stop_event.set()
                        break
                    batch_reqs.append(req)
                except queue.Empty:
                    break

            # 执行批量推理
            try:
                images = [r["image"] for r in batch_reqs]
                prompts = [r["prompt"] for r in batch_reqs]

                self.logger.info(
                    f"[VLM Batch] Processing {len(batch_reqs)} requests..."
                )
                responses = self._coerce_batch_results(
                    self.backend.analyze_batch(images, prompts),
                    len(batch_reqs),
                )

                for req, resp in zip(batch_reqs, responses, strict=True):
                    future = req["future"]
                    if not future.done():
                        future.set_result(resp)
            except Exception as e:
                for req in batch_reqs:
                    future = req["future"]
                    if not future.done():
                        future.set_exception(e)

    def analyze_async(self, image: str, prompt: str):
        """异步接口"""
        import concurrent.futures

        future = concurrent.futures.Future()
        with self._queue_state_lock:
            if self._queue_closing or self._stop_event.is_set():
                raise RuntimeError("OptimizedVLMManager is closed")
            self._request_queue.put(
                {"image": image, "prompt": prompt, "future": future}
            )
        return future

    def close(self, timeout_sec: Optional[float] = None) -> bool:
        timeout = self._shutdown_timeout(timeout_sec)
        if not self._queue_closed:
            with self._queue_state_lock:
                if not self._queue_closing:
                    self._queue_closing = True
                    self._request_queue.put(_QUEUE_STOP)
            if self._worker_thread is not threading.current_thread():
                self._worker_thread.join(timeout=timeout)
            if self._worker_thread.is_alive():
                self.logger.warning(
                    "VLM inference worker did not stop within %.2f seconds",
                    timeout,
                )
                return False
            self._queue_closed = True
        return super().close(timeout_sec=timeout)


class MockBackend(VLMBackend):
    """Mock 后端（用于测试）"""

    def load_model(self, *args, **kwargs):
        self.model = "mock"
        self.tokenizer = None
        self._warmup_complete = True
        return self.model

    def analyze_image(self, image_path: str, prompt: str) -> str:
        return f"[Mock] 图像分析结果 (提示: {prompt[:50]}...)"

    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        return f"[Mock] 分析报告 ({len(images)} 张图像)"
