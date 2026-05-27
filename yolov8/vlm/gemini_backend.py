"""yolov8/vlm/gemini_backend.py — 由VLM智能体维护"""
import os
import logging
import time
import cv2

from yolov8.vlm.vlm_schema import VLMRequest, VLMResponse, VLMBackend

logger = logging.getLogger(__name__)

class GeminiBackend:
    """Google Gemini 后端实现。"""
    
    def __init__(self, cfg=None, api_key=None, logger=None, **kwargs):
        from yolov8.utils.config import ConfigManager
        self.logger = logger or logging.getLogger(__name__)
        if cfg is not None and hasattr(cfg, 'get'):
            self.cfg = cfg
        else:
            self.cfg = ConfigManager()
        self.api_key = api_key or self.cfg.get("vlm.gemini.api_key") or os.getenv("GEMINI_API_KEY")
        self.model_name = self.cfg.get("vlm.gemini.model", "gemini-1.5-pro-vision")
        self.model = None
        
        # 处理可能的占位符
        if self.api_key and self.api_key.startswith("${") and self.api_key.endswith("}"):
            self.api_key = os.getenv(self.api_key[2:-1], "")
            
        if not self.api_key:
            self.logger.warning("未配置 GEMINI_API_KEY，Gemini 后端可能无法使用。")

    def load_model(self, *args, **kwargs):
        self._init_client()
        return True

    def analyze_image(self, image_path: str, prompt: str) -> str:
        request = VLMRequest(prompt=prompt)
        setattr(request, "image_path", image_path)
        response = self.query(request)
        if response.success:
            return response.raw_text
        return f"Error: {response.error_message}"

    def generate_report(self, images, context) -> str:
        prompt = str(context.get("prompt") or context.get("summary_prompt") or "请分析这些图像并生成报告。")
        parts = [self.analyze_image(image_path, prompt) for image_path in images]
        return "\n\n".join(parts)

    def _init_client(self):
        import google.generativeai as genai
        if not self.model:
            if not self.api_key:
                raise ValueError("未配置 Google API Key。")
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)

    def query(self, request: VLMRequest) -> VLMResponse:
        import PIL.Image
        t0 = time.perf_counter()
        try:
            self._init_client()
            contents = [request.prompt]
            
            if request.frame is not None:
                # 转换 OpenCV BGR 数组为 PIL RGB 图片
                frame_rgb = cv2.cvtColor(request.frame, cv2.COLOR_BGR2RGB)
                pil_img = PIL.Image.fromarray(frame_rgb)
                contents.append(pil_img)
            elif hasattr(request, "image_path") and getattr(request, "image_path", None):
                # 兼容 image_path
                pil_img = PIL.Image.open(request.image_path)
                contents.append(pil_img)
                
            response = self.model.generate_content(
                contents,
                generation_config={"max_output_tokens": request.max_tokens}
            )
            
            return VLMResponse(
                success=True,
                backend=VLMBackend.GEMINI,
                raw_text=response.text,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2)
            )
        except Exception as e:
            logger.error(f"Gemini 请求失败: {e}", exc_info=True)
            return VLMResponse(
                success=False,
                backend=VLMBackend.GEMINI,
                raw_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                error_message=str(e)
            )
