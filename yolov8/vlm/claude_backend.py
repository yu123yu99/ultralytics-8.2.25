"""yolov8/vlm/claude_backend.py — 由VLM智能体维护"""
import os
import logging
import time
import cv2
import base64

from yolov8.vlm.vlm_schema import VLMRequest, VLMResponse, VLMBackend

logger = logging.getLogger(__name__)

class ClaudeBackend:
    """Anthropic Claude 后端实现骨架。"""
    
    def __init__(self, cfg=None, api_key=None, logger=None, **kwargs):
        from yolov8.utils.config import ConfigManager
        if cfg is not None and hasattr(cfg, 'get'):
            self.cfg = cfg
        else:
            self.cfg = ConfigManager()
        self.api_key = api_key or self.cfg.get("vlm.claude.api_key") or os.getenv("CLAUDE_API_KEY")
        self.model_name = self.cfg.get("vlm.claude.model", "claude-3-opus-20240229")
        self.client = None
        
        if self.api_key and self.api_key.startswith("${") and self.api_key.endswith("}"):
            self.api_key = os.getenv(self.api_key[2:-1], "")
            
        if not self.api_key:
            logging.getLogger(__name__).warning("未配置 CLAUDE_API_KEY。")

    def _init_client(self):
        try:
            import anthropic
            if not self.client:
                if not self.api_key:
                    raise ValueError("未配置 Claude API Key。")
                self.client = anthropic.Anthropic(api_key=self.api_key)
        except BaseException as e:
            raise RuntimeError(f"Claude SDK 初始化失败: {e}")

    def query(self, request: VLMRequest) -> VLMResponse:
        t0 = time.perf_counter()
        try:
            self._init_client()
            
            content = []
            img_data = None
            if getattr(request, "image_path", None) and os.path.exists(request.image_path):
                with open(request.image_path, "rb") as f:
                    img_data = base64.b64encode(f.read()).decode('utf-8')
            elif getattr(request, "frame", None) is not None:
                _, buffer = cv2.imencode('.jpg', request.frame)
                img_data = base64.b64encode(buffer).decode('utf-8')

            if img_data:
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_data
                    }
                })

            content.append({"type": "text", "text": request.prompt})
            
            message = self.client.messages.create(
                model=self.model_name,
                max_tokens=request.max_tokens,
                temperature=0.1,
                messages=[{"role": "user", "content": content}]
            )
            
            return VLMResponse(
                success=True,
                backend=VLMBackend.CLAUDE,
                raw_text=message.content[0].text,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2)
            )
        except Exception as e:
            logger.error(f"Claude 请求失败: {e}", exc_info=True)
            return VLMResponse(
                success=False,
                backend=VLMBackend.CLAUDE,
                raw_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                error_message=str(e)
            )
