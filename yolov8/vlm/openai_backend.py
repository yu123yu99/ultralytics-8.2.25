"""yolov8/vlm/openai_backend.py — 由VLM智能体维护"""
import os
import logging
import time
import base64
import httpx

from yolov8.vlm.vlm_schema import VLMRequest, VLMResponse, VLMBackend

logger = logging.getLogger(__name__)

class OpenAIBackend:
    """OpenAI GPT 后端实现。"""
    
    def __init__(self, cfg=None, api_key=None, logger=None, **kwargs):
        from yolov8.utils.config import ConfigManager
        self.logger = logger or logging.getLogger(__name__)
        if cfg is not None and hasattr(cfg, 'get'):
            self.cfg = cfg
        else:
            self.cfg = ConfigManager()
        self.api_key = api_key or self.cfg.get("vlm.openai.api_key") or os.getenv("OPENAI_API_KEY")
        self.model_name = self.cfg.get("vlm.openai.model") or self.cfg.get("openai", {}).get("model") or "gpt-4o"
        self.client = None
        
        if self.api_key and self.api_key.startswith("${") and self.api_key.endswith("}"):
            self.api_key = os.getenv(self.api_key[2:-1], "")
            
        if not self.api_key:
            self.logger.warning("未配置 OPENAI_API_KEY。")

    def load_model(self, *args, **kwargs):
        self._init_client()
        return True

    def _init_client(self):
        try:
            from openai import OpenAI
            if not self.client:
                if not self.api_key:
                    raise ValueError("未配置 OpenAI API Key。")
                vlm_cfg = self.cfg.get("vlm", {})
                api_timeout = float(vlm_cfg.get("api_timeout", 30.0))
                api_timeout_ratio = float(vlm_cfg.get("api_timeout_ratio", 0.8))
                api_connect_timeout = float(vlm_cfg.get("api_connect_timeout", 5.0))
                max_retries = int(vlm_cfg.get("max_retries", 2))

                # 配置自定义 httpx 客户端注入超时熔断
                http_client = httpx.Client(
                    timeout=httpx.Timeout(
                        api_timeout * api_timeout_ratio,
                        connect=api_connect_timeout
                    )
                )
                self.client = OpenAI(
                    api_key=self.api_key,
                    max_retries=max_retries,
                    http_client=http_client
                )
        except Exception as e:
            raise RuntimeError(f"OpenAI SDK 初始化失败: {e}") from e

    def analyze_image(self, image_path: str, prompt: str) -> str:
        request = VLMRequest(prompt=prompt)
        request.image_path = image_path
        response = self.query(request)
        if response.success:
            return response.raw_text
        return f"Error: {response.error_message}"

    def generate_report(self, images, context) -> str:
        prompt = str(context.get("prompt") or context.get("summary_prompt") or "请分析这些图像并生成报告。")
        parts = [self.analyze_image(image_path, prompt) for image_path in images]
        return "\n\n".join(parts)

    def analyze_batch(self, images: list[str], prompts: list[str]) -> list[str]:
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have the same length")
        return [
            self.analyze_image(img, pt)
            for img, pt in zip(images, prompts, strict=True)
        ]

    def query(self, request: VLMRequest) -> VLMResponse:
        t0 = time.perf_counter()
        try:
            self._init_client()
            
            img_data = None
            if request.image_path and os.path.exists(request.image_path):
                with open(request.image_path, "rb") as f:
                    img_data = base64.b64encode(f.read()).decode('utf-8')
            
            if not img_data:
                raise ValueError("图像文件不存在或无法读取。")

            vlm_cfg = self.cfg.get("vlm", {})
            api_timeout = float(vlm_cfg.get("api_timeout", 30.0))
            max_tokens = int(vlm_cfg.get("max_tokens", 1024))

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": request.prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_data}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=max_tokens,
                timeout=api_timeout
            )
            
            return VLMResponse(
                success=True,
                backend=VLMBackend.OPENAI,
                raw_text=response.choices[0].message.content,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2)
            )
        except Exception as e:
            logger.error(f"OpenAI 请求失败: {e}", exc_info=True)
            return VLMResponse(
                success=False,
                backend=VLMBackend.OPENAI,
                raw_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                error_message=str(e)
            )
