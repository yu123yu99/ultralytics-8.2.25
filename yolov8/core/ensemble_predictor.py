#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【多路模型混合推理引擎 - Backend】
支持同步装载 N 个 YOLO 模型，将同一张图片喂给不同的模型网络结构（例如分别给精度版的 yolov8l.pt 和泛化版的 yolov8s.onnx），
并在最终合并输出时使用自定义框合并逻辑 (NMS / Weighted Box Fusion) 拉满极限召回率。
"""

import numpy as np
import logging

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

def simple_box_fusion(boxes1, boxes2, iou_threshold=0.5):
    """
    轻量级的预测框级融合策略 (Custom NMS Merge)。
    boxes_x 结构: list of [x1, y1, x2, y2, conf, cls]
    如果发现高度重叠，则将高置信度为主或执行坐标平滑。若没有强依赖库(如 ensemble_boxes)，这里手工实现。
    """
    if not boxes1 and not boxes2:
        return []
    if not boxes1: return boxes2
    if not boxes2: return boxes1

    all_boxes = boxes1 + boxes2
    # 按置信度排序
    all_boxes = sorted(all_boxes, key=lambda x: x[4], reverse=True)
    
    kept_boxes = []
    
    def calculate_iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    for current in all_boxes:
        should_keep = True
        for kept in kept_boxes:
            # 只有同类别我们才相互压制或融合
            if current[5] == kept[5]:
                iou = calculate_iou(current, kept)
                if iou > iou_threshold:
                    # 对于重叠极高（同一个物品），置信度低的被压制舍弃
                    should_keep = False
                    
                    # 进阶特性 (WBF/Soft)：稍微通过权重拉扯一下被保留框的坐标，使得它变得稍微平滑
                    # 这里为了工业级的高稳定度，我们选择保留最高得分框的原始坐标，防范被抖动影响
                    break
        if should_keep:
            kept_boxes.append(current)

    return kept_boxes

class EnsembleHybridPredictor:
    def __init__(self, model_paths: list, device: str = "auto"):
        """
        一次性构建多模型组合引擎。
        :param model_paths: 要混合的多个模型文件绝对路径的列表
        """
        if YOLO is None:
            raise ImportError("Ultralytics package is required.")
            
        self.models = []
        logger.info(f"[Ensemble] 正在组装装甲级混合预测阵列: 共接收 {len(model_paths)} 个模型兵器。")
        device_arg = "" if device == "auto" else device
        for mp in model_paths:
             try:
                 m = YOLO(mp)
                 if device_arg: m.to(device_arg)
                 self.models.append(m)
             except Exception as exc:
                 logger.error(f"[Ensemble] 模型 {mp} 搭载失败，已被剔除: {exc}")
                 
        if not self.models:
             raise ValueError("所有混合模型均加载失败，混合阵列初始化溃散。")
             
    def predict_hybrid(self, frame_bgr: "np.ndarray", conf: float = 0.25, iou_threshold: float = 0.5):
        """
        单帧画面的多模型并发推理及后处理融合。
        生产环境中如果有多个 GPU，应该使用 `ThreadPoolExecutor` 并行发放。因受限于演示架构，当前采用串行搜集。
        """
        
        all_detections_format = []
        
        # 1. 发射预测子弹
        for idx, model in enumerate(self.models):
             results = model(frame_bgr, stream=False, verbose=False, conf=conf)
             if not results:
                 continue
                 
             # 提取所有预测框标准结构: x1, y1, x2, y2, conf, cls
             for box in results[0].boxes:
                  bx = box.xyxy[0].cpu().numpy().tolist()
                  c = float(box.conf.item())
                  target_cls = int(box.cls.item())
                  all_detections_format.append([bx[0], bx[1], bx[2], bx[3], c, target_cls, idx]) # 最后带上模型出处
                  
        # 2. 调用 WBF / NMS 轻量级融合逻辑
        # 因为我们的 simple_box_fusion 会干掉包含模型出处索引的东西，我们在里面不做复杂修改
        fused_boxes = simple_box_fusion(all_detections_format, [], iou_threshold=iou_threshold)
        
        # 将其重新包装成一个兼容的结果字典
        final_results = []
        for fb in fused_boxes:
             final_results.append({
                 "bbox": [fb[0], fb[1], fb[2], fb[3]],
                 "conf": fb[4],
                 "cls": fb[5],
                 "model_origin": fb[6] # 哪个武器打中的
             })
             
        # 返回总和
        return final_results
