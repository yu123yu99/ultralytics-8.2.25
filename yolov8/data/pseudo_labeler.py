#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【半监督伪标签打标与提纯引擎 - Backend】
利用强能力大模型（教师）对大规模无标签资产进行自动推理，并带有置信度截断/剔除边缘及超小物体策略，
最终以标准 YOLO '.txt' 格式落地，完成低成本数据翻倍。
"""

import cv2
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.data.image_extensions import iter_image_files

logger = logging.getLogger(__name__)


class PseudoLabeler:

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "auto",
        *,
        cfg: Any = None,
        model: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ):
        """
        :param model_path: 显式教师模型路径；None 时使用生产后端策略
        """
        self.cfg = cfg
        self.model_path = (
            str(model_path).strip() if model_path is not None else None
        )
        self._requested_model_path = model_path
        self.device = "" if device == "auto" else str(device)
        self._runtime: RawInferenceRuntime | None = None
        self.model = model

        if self.model is None:
            try:
                runtime = load_raw_inference_runtime(
                    model_path,
                    cfg,
                    device=self.device or None,
                    runtime_factory=runtime_factory,
                )
            except FileNotFoundError as exc:
                missing_path = getattr(exc, "filename", None) or self.model_path
                raise FileNotFoundError(
                    f"模型文件不存在: {missing_path}"
                ) from exc
            self._runtime = runtime
            self.model = runtime
            self.model_path = runtime.active_model_path
        logger.info(
            "[PseudoLabeler] 伪标签教师模型已就绪: %s",
            self.model_path or "<injected>",
        )

    def _predict(self, image: Any, **kwargs: Any) -> Any:
        predict = getattr(self.model, "predict", None)
        if callable(predict):
            return predict(image, **kwargs)
        if callable(self.model):
            return self.model(image, **kwargs)
        raise RuntimeError("伪标签模型不支持 predict 调用")

    def close(self) -> None:
        """Release an internally owned inference runtime."""

        runtime = getattr(self, "_runtime", None)
        if runtime is not None:
            runtime.release()
            self._runtime = None
            self.model = None

    release = close

    def __enter__(self) -> "PseudoLabeler":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def generate_yolo_labels(self, 
                             unlabeled_dir: str, 
                             output_labels_dir: Optional[str] = None,
                             conf_thres: Optional[float] = None,
                             min_box_area: Optional[int] = None,
                             ignore_edge_margin: Optional[int] = None,
                             imgsz: Optional[int] = None,
                             should_cancel: Callable[[], bool] | None = None):
        """
        对指定目录图像进行大批量打标。
        
        :param unlabeled_dir: 未打标数据的文件夹
        :param output_labels_dir: 如果为空，则在原图同名的 labels 目录下生成
        :param conf_thres: 高置信度绝对防线，低于直接抛弃
        :param min_box_area: 像素级最小面积过滤，太小的可能是噪点
        :param ignore_edge_margin: 忽略靠近图像边缘 X 像素的截断物体（工业伪标大忌：标错截断图）
        :return: 成功标注的文件数量
        """
        input_path = Path(unlabeled_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"目录不存在: {input_path}")

        settings = ActiveLearningSettings.from_config(getattr(self, "cfg", None))
        conf_thres = (
            settings.pseudo_conf_threshold
            if conf_thres is None
            else float(conf_thres)
        )
        min_box_area = (
            settings.min_box_area
            if min_box_area is None
            else int(min_box_area)
        )
        ignore_edge_margin = (
            settings.pseudo_label_ignore_edge_margin
            if ignore_edge_margin is None
            else int(ignore_edge_margin)
        )
        imgsz = (
            settings.pseudo_label_image_size
            if imgsz is None
            else int(imgsz)
        )
        if not 0.0 <= conf_thres <= 1.0:
            raise ValueError("conf_thres 必须位于 [0, 1]")
        if min_box_area < 0:
            raise ValueError("min_box_area 不能为负数")
        if ignore_edge_margin < 0:
            raise ValueError("ignore_edge_margin 不能为负数")
        if imgsz <= 0:
            raise ValueError("imgsz 必须是正整数")
            
        if output_labels_dir:
            out_path = Path(output_labels_dir)
        else:
            # 默认同级目录下的 `pseudo_labels`
            out_path = input_path.parent / (input_path.name + "_pseudo_labels")
            
        out_path.mkdir(parents=True, exist_ok=True)
        
        image_files = iter_image_files(input_path, recursive=True)
        
        logger.info(f"[PseudoLabeler] 开始执行，共发现未标注素材: {len(image_files)} 张图，准备强力洗刷...")
        
        success_count = 0
        deleted_or_empty_count = 0
        cancelled = False
        
        for img_file in image_files:
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            # 读取图片获取真实分辨率用于边缘防线检查
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            h_img, w_img, _ = img.shape
            
            # 使用模型进行严格推理
            prediction_kwargs = {
                "stream": False,
                "verbose": False,
                "imgsz": imgsz,
                "conf": conf_thres,
            }
            if getattr(self, "device", ""):
                prediction_kwargs["device"] = self.device
            results = self._predict(img, **prediction_kwargs)
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            
            if not results or len(results[0].boxes) == 0:
                deleted_or_empty_count += 1
                continue
                
            res = results[0]
            boxes = res.boxes
            
            final_lines = []
            
            for i in range(len(boxes)):
                box = boxes[i]
                conf = box.conf.item()
                if conf < conf_thres:
                    continue
                    
                cls_id = int(box.cls.item())
                
                # 获取 xyxy 绝对坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 过滤1: 太小的噪点型盒子
                area = (x2 - x1) * (y2 - y1)
                if area < min_box_area:
                    continue
                    
                # 过滤2: 边缘截断风险（对于遮挡或截断的物体，伪标签往往不准）
                if (x1 <= ignore_edge_margin or y1 <= ignore_edge_margin or 
                    x2 >= (w_img - ignore_edge_margin) or y2 >= (h_img - ignore_edge_margin)):
                    continue
                    
                # 转换回 YOLO 相对格式中心坐标
                bw_n = (x2 - x1) / w_img
                bh_n = (y2 - y1) / h_img
                cx_n = (x1 + x2) / 2.0 / w_img
                cy_n = (y1 + y2) / 2.0 / h_img
                
                # 安全截断确保不越界
                cx_n = max(0.00001, min(0.99999, cx_n))
                cy_n = max(0.00001, min(0.99999, cy_n))
                bw_n = max(0.00001, min(1.0, bw_n))
                bh_n = max(0.00001, min(1.0, bh_n))
                
                final_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
                
            if final_lines:
                # 只有确认保留下了强标签，才写入磁盘
                relative_label = img_file.relative_to(input_path).with_suffix(".txt")
                label_filepath = out_path / relative_label
                label_filepath.parent.mkdir(parents=True, exist_ok=True)
                
                with open(label_filepath, 'w', encoding='utf-8') as lf:
                    lf.write("\n".join(final_lines))
                success_count += 1
            else:
                deleted_or_empty_count += 1
                
        if cancelled:
            logger.info("[PseudoLabeler] 伪标注任务已取消。")
        else:
            logger.info("[PseudoLabeler] 伪标注任务达成。")
        logger.info(f"生成包含置信物体的标签数: {success_count} 个文件 -> 路径: {out_path}")
        logger.info(f"被风控策略抛弃的无目标或只剩脏图: {deleted_or_empty_count} 个")
        
        return {
            "success": success_count,
            "empty_or_filtered": deleted_or_empty_count,
            "output_dir": str(out_path),
            "cancelled": cancelled,
        }
