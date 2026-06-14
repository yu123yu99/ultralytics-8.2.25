#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR 识别插件 (OCREngine)
基于 PaddleOCR，支持无依赖条件下的 VLM/Mock 降级，严格遵循 SOLID 设计原则。
"""

import os
import cv2
import tempfile
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from yolov8.plugins import BasePlugin
from yolov8.utils.common.env_config import ConfigManager

logger = logging.getLogger(__name__)

try:
    from paddleocr import PaddleOCR
    PADDLE_OCR_AVAILABLE = True
except ImportError:
    PADDLE_OCR_AVAILABLE = False


class OCRPlugin(BasePlugin):
    """
    基于 PaddleOCR 的工业级字符识别插件。
    支持在没有安装 paddleocr 依赖时，自动根据配置文件降级至 VLM 或 Mock 推理。
    """

    def __init__(self, cfg: Optional[ConfigManager] = None) -> None:
        if cfg is None:
            cfg = ConfigManager()
        super().__init__(cfg)
        self.ocr_model = None
        self.vlm_manager = None
        self._load_config()

    def _load_config(self) -> None:
        """从全局配置文件加载所有插件参数"""
        self.enabled = self.cfg.get("plugins.ocr.enabled", False)
        self.lang = self.cfg.get("plugins.ocr.lang", "ch")
        self.use_angle_cls = self.cfg.get("plugins.ocr.use_angle_cls", True)
        self.use_gpu = self.cfg.get("plugins.ocr.use_gpu", True)
        self.fallback_mode = self.cfg.get("plugins.ocr.fallback_mode", "vlm")
        self.roi_classes = self.cfg.get("plugins.ocr.roi_classes", [])
        self.conf_threshold = self.cfg.get("plugins.ocr.conf_threshold", 0.5)

    def start(self) -> None:
        """启动插件并加载相应依赖"""
        self._load_config()
        if not self.enabled:
            logger.info("OCR 插件未启用。")
            return

        if PADDLE_OCR_AVAILABLE:
            # 兼容性多重初始化尝试 (以适配不同版本的 paddleocr)
            for params in [
                {"use_angle_cls": self.use_angle_cls, "lang": self.lang, "use_gpu": self.use_gpu, "show_log": False},
                {"use_angle_cls": self.use_angle_cls, "lang": self.lang, "use_gpu": self.use_gpu},
                {"use_angle_cls": self.use_angle_cls, "lang": self.lang}
            ]:
                try:
                    self.ocr_model = PaddleOCR(**params)
                    self._enabled = True
                    logger.info("PaddleOCR 引擎加载成功 (已自动匹配兼容参数)。")
                    break
                except Exception as e:
                    logger.debug(f"PaddleOCR 使用参数 {params} 实例化尝试未通过: {e}")
            
            if self.ocr_model is None:
                logger.error("PaddleOCR 所有兼容参数实例化均失败，尝试启动自愈/降级加载...")
                self._setup_fallback()
        else:
            logger.warning("当前环境未检测到 paddleocr 依赖。正在启动降级加载...")
            self._setup_fallback()

    def _setup_fallback(self) -> None:
        """根据配置的 fallback_mode 设置降级引擎"""
        if self.fallback_mode == "vlm":
            try:
                from yolov8.vlm.vlm_manager import VLMManager
                self.vlm_manager = VLMManager()
                self._enabled = True
                logger.info("VLM 降级后端初始化成功。")
            except Exception as e:
                logger.error(f"VLM 降级后端初始化失败: {e}。自动切换至 Mock 降级模式。")
                self.fallback_mode = "mock"
                self._enabled = True
        else:
            self._enabled = True
            logger.info("Mock 降级后端准备就绪。")

    def stop(self) -> None:
        """停止插件并清理资源"""
        self.ocr_model = None
        self.vlm_manager = None
        self._enabled = False
        logger.info("OCR 插件已停止。")

    def recognize(self, image: np.ndarray, bboxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        核心字符识别处理接口。
        
        Args:
            image: 输入的原始图像 (numpy ndarray 格式)。
            bboxes: 输入的目标检测框列表。
                   每个元素应当包含: 'box' (格式 [x1, y1, x2, y2]), 'class_name' 等。

        Returns:
            更新后的检测框列表（在字典中注入 'ocr_text' 与 'ocr_confidence'）。
        """
        if not self._enabled:
            return bboxes

        results = []
        for box_info in bboxes:
            box_info_copy = dict(box_info)
            class_name = box_info_copy.get("class_name", "")
            
            # 如果配置了 roi_classes，并且当前类别不在列表中，则跳过 OCR 识别
            if self.roi_classes and class_name not in self.roi_classes:
                results.append(box_info_copy)
                continue

            box = box_info_copy.get("box")
            if not box or len(box) < 4:
                results.append(box_info_copy)
                continue

            # 裁剪 ROI 图像
            try:
                x1, y1, x2, y2 = map(int, box)
                # 越界保护
                h, w = image.shape[:2]
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                
                if (x2 - x1) <= 0 or (y2 - y1) <= 0:
                    results.append(box_info_copy)
                    continue

                roi = image[y1:y2, x1:x2]
                text, conf = self._ocr_infer(roi)
                
                if text and conf >= self.conf_threshold:
                    box_info_copy["ocr_text"] = text
                    box_info_copy["ocr_confidence"] = conf
            except Exception as e:
                logger.error(f"处理框 {box} 的 OCR 识别时出错: {e}")
            
            results.append(box_info_copy)

        return results

    def _ocr_infer(self, roi: np.ndarray) -> Tuple[Optional[str], float]:
        """执行实际的 OCR 推理（含降级分支）"""
        # 1. 正常运行 PaddleOCR 推理
        if self.ocr_model is not None:
            try:
                result = self.ocr_model.ocr(roi, cls=self.use_angle_cls)
                if not result or not result[0]:
                    return None, 0.0
                
                texts = []
                confidences = []
                for line in result[0]:
                    texts.append(line[1][0])
                    confidences.append(line[1][1])
                
                if texts:
                    avg_conf = sum(confidences) / len(confidences)
                    return " ".join(texts), avg_conf
            except Exception as e:
                logger.error(f"PaddleOCR 推理失败: {e}。尝试使用降级模式。")

        # 2. 降级模式：大模型 VLM
        if self.fallback_mode == "vlm" and self.vlm_manager is not None:
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp_name = tmp.name
                
                try:
                    cv2.imwrite(tmp_name, roi)
                    prompt = "Extract and output any characters, codes, numbers or text visible in this image region directly, without adding any conversational filler."
                    text = self.vlm_manager.analyze(tmp_name, prompt=prompt)
                    text = text.strip()
                    if text:
                        return text, 0.90
                finally:
                    if os.path.exists(tmp_name):
                        os.remove(tmp_name)
            except Exception as e:
                logger.error(f"VLM 降级推理异常: {e}")

        # 3. 降级模式：Mock 仅表示安全无结果，避免向下游注入高置信假文本。
        return None, 0.0
