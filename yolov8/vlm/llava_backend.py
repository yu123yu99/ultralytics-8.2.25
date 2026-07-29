# -*- coding: utf-8 -*-
"""
yolov8/vlm/llava_backend.py — 由VLM智能体维护
本地 LLaVA 模型执行后端，支持 4-bit/8-bit 自适应量化与异步预加载
"""
import os
import logging
import time
from typing import List, Dict, Any, Optional

from yolov8.vlm.vlm_schema import VLMRequest, VLMResponse, VLMBackend as VLMBackendEnum
from yolov8.vlm.vlm_manager import VLMBackend

logger = logging.getLogger(__name__)

class LLaVABackend(VLMBackend):
    """本地 LLaVA 模型执行后端（常作为故障转移备份）。"""

    def __init__(self, model_path: Optional[str] = None, logger: Optional[logging.Logger] = None, **kwargs):
        """
        初始化 LLaVA 后端
        """
        super().__init__(model_path=model_path, logger=logger)
        from yolov8.utils.config import ConfigManager
        self.cfg = ConfigManager()
        self.model_path = model_path or self.cfg.get("vlm.llava.model_path", "models/llava-v1.6")
        self.device = self.cfg.get("vlm.llava.device", "cuda")
        self.model = None
        self.processor = None
        self.is_mocked = False

    def _init_model(self, *args, **kwargs):
        """兼容原有测试套件"""
        return self.load_model(*args, **kwargs)

    def load_model(self, precision: str = "auto"):
        """加载 LLaVA 模型并进行显存防爆和 4-bit/8-bit 自适应量化"""
        if self.model is not None:
            return

        if precision == "auto":
            precision = self._get_adaptive_precision()
            logger.info(f"LLaVA: 自动选择自适应精度 -> {precision}")

        logger.info(f"正在加载本地 LLaVA 模型: {self.model_path} on {self.device} (精度: {precision})")

        try:
            import torch
            # 显存安全防御检查，防止 OOM 崩溃
            if torch.cuda.is_available() and self.device == "cuda":
                try:
                    free_mem, total_mem = torch.cuda.mem_get_info()
                except Exception as e:
                    logger.warning(f"无法读取 CUDA 显存信息: {e}")
                else:
                    free_gb = free_mem / (1024 ** 3)
                    min_free_vram = self.cfg.get("vlm.llava.min_free_vram_gb", 2.0)
                    if free_gb < min_free_vram:
                        raise RuntimeError(
                            f"GPU剩余显存({free_gb:.2f} GB)低于安全水位({min_free_vram:.2f} GB)，拒绝加载本地权重以防 OOM！"
                        )
                    logger.info(f"显存安全校验通过，剩余: {free_gb:.2f} GB, 要求: {min_free_vram:.2f} GB")

            from transformers import AutoProcessor, LlavaForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(self.model_path)

            # 配置量化参数
            load_params = {
                "pretrained_model_name_or_path": self.model_path,
                "low_cpu_mem_usage": True
            }

            if precision == "int4" or self.cfg.get("vlm.llava.load_in_4bit", False):
                from transformers import BitsAndBytesConfig
                load_params["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            elif precision == "int8":
                load_params["load_in_8bit"] = True
            elif precision == "fp16":
                load_params["torch_dtype"] = torch.float16

            # 如果未配置量化，显式移动到对应 device
            if "quantization_config" not in load_params and not load_params.get("load_in_8bit", False):
                self.model = LlavaForConditionalGeneration.from_pretrained(**load_params).to(self.device)
            else:
                load_params["device_map"] = "auto"
                self.model = LlavaForConditionalGeneration.from_pretrained(**load_params)

            logger.info("✓ 本地 LLaVA 模型硬件加载成功。")
        except Exception as e:
            logger.warning(f"加载 LLaVA 硬件权重失败: {e}，降级为 Mock 模式")
            self.model = "MockLocalLLaVAInstance"
            self.is_mocked = True
            try:
                from yolov8.utils.system.system_health import health_svc
                if health_svc:
                    health_svc.register_warning("LLaVA本地权重加载失败，已降级为 Mock 模式")
            except Exception as health_exc:
                logger.warning("Failed to register LLaVA fallback health warning: %s", health_exc)

    def analyze_image(self, image_path: str, prompt: str) -> str:
        """实现 VLMBackend 定义的抽象图像分析接口"""
        import cv2
        frame = None
        if os.path.exists(image_path):
            frame = cv2.imread(image_path)
        request = VLMRequest(prompt=prompt, frame=frame)
        response = self.query(request)
        if response.success:
            return response.raw_text
        return f"Error: {response.error_message}"

    def generate_report(self, images: List[str], context: Dict[str, Any]) -> str:
        """实现 VLMBackend 定义的抽象报告生成接口"""
        report_parts = []
        for idx, image_path in enumerate(images):
            prompt = f"分析此图像，上下文信息: {context}"
            analysis = self.analyze_image(image_path, prompt)
            report_parts.append(f"## LLaVA 图像 {idx + 1} 分析\n\n{analysis}\n")
        return "\n".join(report_parts)

    def query(self, request: VLMRequest) -> VLMResponse:
        t0 = time.perf_counter()
        try:
            self.load_model()

            if self.model == "MockLocalLLaVAInstance":
                result_text = f"[LLaVA 本地响应] Mock fallback active. Prompt: {request.prompt[:10]}..."
                return VLMResponse(
                    success=False,
                    backend=VLMBackendEnum.LLAVA,
                    raw_text="",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    error_message=result_text,
                    is_mocked=True,
                )
            else:
                from PIL import Image
                import torch

                image = None
                if request.image_path and os.path.exists(request.image_path):
                    image = Image.open(request.image_path)
                elif getattr(request, "frame", None) is not None:
                    image = Image.fromarray(request.frame[..., ::-1])

                prompt_text = f"USER: <image>\n{request.prompt}\nASSISTANT:"
                inputs = self.processor(text=prompt_text, images=image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.inference_mode():
                    output_ids = self.model.generate(**inputs, max_new_tokens=request.max_tokens)

                result_text = self.processor.decode(output_ids[0], skip_special_tokens=True)

            return VLMResponse(
                success=True,
                backend=VLMBackendEnum.LLAVA,
                raw_text=result_text,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                is_mocked=self.is_mocked
            )
        except Exception as e:
            logger.error(f"LLaVA 本地执行失败: {e}", exc_info=True)
            return VLMResponse(
                success=False,
                backend=VLMBackendEnum.LLAVA,
                raw_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                error_message=str(e),
                is_mocked=self.is_mocked
            )
