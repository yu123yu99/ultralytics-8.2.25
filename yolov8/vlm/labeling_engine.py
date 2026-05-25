"""yolov8/vlm/labeling_engine.py — 由VLM智能体维护"""
from pathlib import Path
from yolov8.vlm.vlm_router import VLMRouter
from yolov8.vlm.vlm_schema import VLMRequest, VLMBackend
import logging

logger = logging.getLogger(__name__)


class LabelingEngine:
    """利用 VLM 能力为无标注图片自动生成 YOLO 格式标签（辅助标注，需人工复核）"""

    AUTO_LABEL_PROMPT = (
        "请识别图中所有目标，对每个目标用以下格式回答："
        "目标名称|置信度(0-1)|x1|y1|x2|y2（像素坐标）。"
        "每个目标占一行，坐标必须归一化到[0,1]范围。"
    )

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.router = VLMRouter(cfg)

    def label_image(self, image_path: str) -> list:
        """
        对单张图片执行自动标注。
        返回 YOLO 格式标注列表：[{"class_name": str, "bbox_norm": [cx,cy,w,h]}]
        """
        # 显式使用 set attribute，绕过 dataclass 的校验问题
        request = VLMRequest(prompt=self.AUTO_LABEL_PROMPT)
        setattr(request, "image_path", image_path)
        request.backend = VLMBackend(self.cfg.get("vlm.default_backend", "gemini"))

        response = self.router.query(request)
        if not response.success:
            logger.warning(f"自动标注失败：{response.error_message}")
            return []

        return self._parse_vlm_response(response.raw_text)

    def _parse_vlm_response(self, raw_text: str) -> list:
        """解析 VLM 返回的文本为 YOLO 标注格式（仅辅助，结果需人工复核）"""
        annotations = []
        for line in raw_text.strip().split("\n"):
            parts = line.split("|")
            if len(parts) >= 6:
                try:
                    annotations.append({
                        "class_name": parts[0].strip(),
                        "confidence": float(parts[1]),
                        "bbox_norm": [float(p) for p in parts[2:6]],
                    })
                except (ValueError, IndexError):
                    continue
        return annotations
