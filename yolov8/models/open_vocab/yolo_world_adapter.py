#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO-World 开放词汇检测适配层 (yolo_world_adapter.py)
由算法与模型专家智能体维护 — 严禁修改 YOLO 推理核心

职责：
  - 封装 YOLO-World（ultralytics YOLOWorld）模型，提供文字 Prompt 驱动的零样本检测
  - 输出格式与标准 YOLOv8 检测结果字典完全兼容，可直接接入追踪/绘图模块
  - 降级策略：若 YOLO-World 权重不存在 →
      降级模式 A：尝试用标准 YOLOv8 + 类名过滤
      降级模式 B：用 VLM（Gemini/Claude）做语义判断（最后的兜底）
  - 所有模型路径均从 config.yaml 读取

典型场景：
  detector = OpenVocabDetector(cfg=config_manager)
  results = detector.detect(image, texts=["戴安全帽的工人", "摩托车"])
  # → 返回标准检测字典列表：[{"class_name": "摩托车", "bbox_xyxy": [...], "conf": 0.87}, ...]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from yolov8.utils.inference_config import build_inference_params, get_inference_model_path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 统一结果数据结构
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """
    开放词汇检测结果，与标准 YOLOv8 结构对齐。

    bbox_xyxy: [x1, y1, x2, y2]（绝对像素坐标）
    bbox_norm: [cx, cy, w, h]（归一化 YOLO 格式，0~1）
    """
    class_name: str
    conf: float
    bbox_xyxy: List[float] = field(default_factory=list)
    bbox_norm: Optional[List[float]] = None
    prompt_matched: str = ""        # 触发这个检测的原始文字提示

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_name": self.class_name,
            "conf": round(self.conf, 4),
            "bbox_xyxy": [round(v, 2) for v in self.bbox_xyxy],
            "bbox_norm": [round(v, 6) for v in (self.bbox_norm or [])],
            "prompt_matched": self.prompt_matched,
        }


# ---------------------------------------------------------------------------
# 开放词汇检测器
# ---------------------------------------------------------------------------

class OpenVocabDetector:
    """
    开放词汇（零样本）检测统一入口。

    运行模式（自动降级）：
      - mode="yolo_world"：基于 YOLO-World 模型，真正意义的文字 Prompt 驱动检测
      - mode="filter"：标准 YOLOv8 推理 + 按类名字符串匹配过滤（速度快，词汇受限）
      - mode="vlm"：将图片 + Prompt 送给 VLM（Gemini/Claude）做语义解析（最灵活，最慢）

    使用示例::

        from yolov8.models.open_vocab import OpenVocabDetector

        detector = OpenVocabDetector()

        # 零样本检测：不需要训练，直接描述目标
        results = detector.detect(
            image="frame.jpg",                              # 文件路径或 BGR numpy
            texts=["戴安全帽的工人", "不戴安全帽的人", "叉车"],
        )
        for r in results:
            print(r.class_name, r.conf, r.bbox_xyxy)
    """

    # YOLO-World 默认权重（可在 config.yaml 中覆盖）
    _DEFAULT_WORLD_WEIGHTS = "yolov8/weights/yolov8s-world.pt"

    def __init__(self, cfg: Optional[Any] = None) -> None:
        self._cfg = cfg
        self._model: Optional[Any] = None  # YOLO-World 模型实例
        self._fallback_model: Optional[Any] = None  # 标准 YOLOv8 降级模型
        self._mode: str = "uninitialized"
        inference_params = build_inference_params(self._cfg or {})
        self._imgsz: int = int(inference_params["imgsz"])
        self._conf: float = float(inference_params["conf"])
        self._world_weights: str = self._cfg_get(
            "model.open_vocab_weights", self._DEFAULT_WORLD_WEIGHTS
        )
        self._base_weights: str = get_inference_model_path(
            self._cfg or {}, "yolov8/weights/yolov8n.pt"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def detect(
        self,
        image: Union[str, np.ndarray],
        texts: List[str],
        conf: Optional[float] = None,
    ) -> List[DetectionResult]:
        """
        基于自然语言文字 Prompt 对图像执行开放词汇检测。

        Args:
            image:  图片文件路径（str）或 BGR numpy 数组
            texts:  目标类别描述列表，如 ["摩托车", "戴红色头盔的骑手"]
            conf:   置信度阈值（None 则使用 config 默认值）

        Returns:
            List[DetectionResult]，每个元素对应一个检测框
        """
        if not texts:
            return []

        effective_conf = conf if conf is not None else self._conf

        # 惰性初始化，首次调用时决定运行模式
        if self._mode == "uninitialized":
            self._initialize()

        if self._mode == "yolo_world":
            return self._detect_yolo_world(image, texts, effective_conf)
        elif self._mode == "filter":
            return self._detect_filter(image, texts, effective_conf)
        else:  # vlm
            return self._detect_vlm(image, texts)

    def get_mode(self) -> str:
        """返回当前运行模式。"""
        if self._mode == "uninitialized":
            self._initialize()
        return self._mode

    # ------------------------------------------------------------------
    # 初始化与模式选择
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        """按优先级尝试初始化，确定最优运行模式。"""
        # 尝试模式 1：YOLO-World
        if self._try_init_yolo_world():
            self._mode = "yolo_world"
            logger.info("[OpenVocabDetector] ✅ 运行模式: YOLO-World (零样本)")
            return

        # 尝试模式 2：标准 YOLOv8 + 类名过滤
        if self._try_init_fallback_yolo():
            self._mode = "filter"
            logger.warning(
                "[OpenVocabDetector] ⚠️ YOLO-World 不可用，降级为: YOLOv8 + 类名过滤\n"
                f"提示: 下载权重文件 '{self._world_weights}' 以启用零样本检测"
            )
            return

        # 最终降级：VLM 模式
        self._mode = "vlm"
        logger.warning(
            "[OpenVocabDetector] ⚠️ 双重降级至 VLM 模式（最慢但最灵活）\n"
            "建议安装 ultralytics 并下载 yolov8s-world.pt 以获得最佳性能"
        )

    def _try_init_yolo_world(self) -> bool:
        """尝试加载 YOLO-World 模型，成功返回 True。"""
        # 优先使用 PathHelper 解析路径（如果 cfg 可用）
        weights_path = Path(self._world_weights)
        if not weights_path.exists():
            # 尝试在 yolov8/weights/ 下查找
            try:
                from yolov8.utils.common.env_config import ConfigManager
                from yolov8.utils.common.path import PathHelper
                ph = PathHelper(ConfigManager())
                resolved = ph.get_model_dir() / weights_path.name
                if resolved.exists():
                    weights_path = resolved
            except Exception:
                pass

        if not weights_path.exists():
            logger.debug(f"[OpenVocabDetector] YOLO-World 权重不存在: {weights_path}")
            return False
            
        try:
            from ultralytics import YOLOWorld
            self._model = YOLOWorld(str(weights_path))
            logger.debug(f"[OpenVocabDetector] YOLO-World 权重加载成功: {weights_path}")
            return True
        except (ImportError, AttributeError):
            logger.debug("[OpenVocabDetector] 当前 ultralytics 版本不支持 YOLOWorld")
            return False
        except Exception as exc:
            logger.debug(f"[OpenVocabDetector] YOLO-World 加载失败: {exc}")
            return False

    def _try_init_fallback_yolo(self) -> bool:
        """尝试加载标准 YOLOv8 作为降级模型，成功返回 True。"""
        try:
            from ultralytics import YOLO
            weights = self._base_weights
            if not Path(weights).exists():
                weights = "yolov8/weights/yolov8n.pt"  # 使用统一模型目录中的最小模型
            self._fallback_model = YOLO(weights)
            return True
        except Exception as exc:
            logger.debug(f"[OpenVocabDetector] 标准 YOLOv8 也加载失败: {exc}")
            return False

    # ------------------------------------------------------------------
    # 三种检测实现
    # ------------------------------------------------------------------

    def _detect_yolo_world(
        self,
        image: Union[str, np.ndarray],
        texts: List[str],
        conf: float,
    ) -> List[DetectionResult]:
        """使用 YOLO-World 进行真正的开放词汇检测。"""
        try:
            # 动态设置检测类别文本
            self._model.set_classes(texts)
            raw = self._model.predict(
                image,
                conf=conf,
                imgsz=self._imgsz,
                verbose=False,
            )
            return self._parse_yolo_results(raw, texts)
        except Exception as exc:
            logger.error(f"[OpenVocabDetector] YOLO-World 推理失败: {exc}")
            return []

    def _detect_filter(
        self,
        image: Union[str, np.ndarray],
        texts: List[str],
        conf: float,
    ) -> List[DetectionResult]:
        """标准 YOLOv8 推理 + 关键词过滤（对预定义类名有效）。"""
        try:
            raw = self._fallback_model.predict(
                image,
                conf=conf,
                imgsz=self._imgsz,
                verbose=False,
            )
            all_results = self._parse_yolo_results(raw, None)
            # 按用户指定文本做模糊过滤
            texts_lower = [t.lower() for t in texts]
            filtered = [
                r for r in all_results
                if any(
                    t in r.class_name.lower() or r.class_name.lower() in t
                    for t in texts_lower
                )
            ]
            return filtered
        except Exception as exc:
            logger.error(f"[OpenVocabDetector] YOLOv8 降级推理失败: {exc}")
            return []

    def _detect_vlm(
        self,
        image: Union[str, np.ndarray],
        texts: List[str],
    ) -> List[DetectionResult]:
        """
        用 VLM（Gemini/Claude/LLaVA）做语义检测（最终兜底）。
        VLM 不能返回精确 BBox，此模式返回类别结论而非精确坐标。
        """
        try:
            from yolov8.vlm.vlm_router import VLMRouter
            from yolov8.vlm.vlm_schema import VLMRequest

            targets = "、".join(texts)
            prompt = (
                f"请判断图中是否出现以下目标：{targets}。\n"
                "对于每个出现的目标，请按格式回复：目标名称|置信度(0.0-1.0)\n"
                "每行一个，没有出现的目标不要列出。"
            )
            request = VLMRequest(prompt=prompt)
            if isinstance(image, str):
                setattr(request, "image_path", image)

            router = VLMRouter(self._cfg)
            response = router.query(request)

            if not response.success:
                return []

            results = []
            for line in (response.raw_text or "").strip().split("\n"):
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    try:
                        name = parts[0].strip()
                        conf = float(parts[1].strip())
                        results.append(DetectionResult(
                            class_name=name,
                            conf=conf,
                            bbox_xyxy=[],   # VLM 模式无精确坐标
                            prompt_matched=name,
                        ))
                    except ValueError:
                        continue
            return results
        except Exception as exc:
            logger.error(f"[OpenVocabDetector] VLM 检测失败: {exc}")
            return []

    # ------------------------------------------------------------------
    # 解析 YOLO 原始结果为标准字典
    # ------------------------------------------------------------------

    def _parse_yolo_results(
        self,
        raw_results: Any,
        texts: Optional[List[str]],
    ) -> List[DetectionResult]:
        """将 ultralytics 原始 Results 对象解析为标准 DetectionResult 列表。"""
        detections: List[DetectionResult] = []
        if not raw_results:
            return detections

        for result in raw_results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            h, w = result.orig_shape
            for box in result.boxes:
                try:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]

                    class_name = (
                        result.names.get(cls_id, str(cls_id))
                        if hasattr(result, "names") and result.names
                        else str(cls_id)
                    )

                    # 归一化 YOLO 格式
                    cx = (x1 + x2) / 2.0 / w
                    cy = (y1 + y2) / 2.0 / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    bbox_norm = [cx, cy, bw, bh]

                    prompt_matched = texts[cls_id] if texts and cls_id < len(texts) else class_name

                    detections.append(DetectionResult(
                        class_name=class_name,
                        conf=conf,
                        bbox_xyxy=[x1, y1, x2, y2],
                        bbox_norm=bbox_norm,
                        prompt_matched=prompt_matched,
                    ))
                except Exception as exc:
                    logger.debug(f"[OpenVocabDetector] 解析单个检测框失败: {exc}")

        return detections

    # ------------------------------------------------------------------
    # 配置辅助
    # ------------------------------------------------------------------

    def _cfg_get(self, key: str, default: Any) -> Any:
        if self._cfg is None:
            return default
        try:
            return self._cfg.get(key, default=default)
        except Exception:
            return default


__all__ = [
    "OpenVocabDetector",
    "DetectionResult",
]
