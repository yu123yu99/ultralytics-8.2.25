#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
并行推理工具模块
用于加速大批量图像的预测处理
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Any, Optional, Dict
from pathlib import Path

class ParallelInference:
    """并行推理管理器，支持多线程处理图像批量任务"""
    
    def __init__(self, model_path: str, num_workers: int = 4, use_multiprocessing: bool = False, logger=None):
        """
        Args:
            model_path: 模型权重路径
            num_workers: 并行线程/进程数
            use_multiprocessing: 是否使用多进程 (在 GPU 推理中通常建议 False，除非有多张显卡)
            logger: 日志记录器
        """
        self.model_path = model_path
        self.num_workers = num_workers
        self.logger = logger
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        self._model = None
        
    def _get_model(self):
        """线程局部模型加载 (如果需要) 或 共享模型引用"""
        if self._model is None:
            from yolov8.utils.model_loader import load_yolo_module_with_retry
            _, YOLO = load_yolo_module_with_retry(logger=self.logger)
            self._model = YOLO(self.model_path)
        return self._model

    def predict_single(self, image_path: str, **predict_kwargs) -> Any:
        """预测单张图片（内部工作函数）"""
        try:
            model = self._get_model()
            results = model.predict(image_path, **predict_kwargs)
            return results[0] if isinstance(results, list) and len(results) > 0 else results
        except Exception as e:
            if self.logger:
                self.logger.error(f"线程预测图像失败 {image_path}: {e}")
            return None

    def predict_batch(self, image_paths: List[str], **predict_kwargs) -> List[Any]:
        """执行批量并行预测"""
        if not image_paths:
            return []
            
        if self.logger:
            self.logger.info(f"正在启动并行推理任务: {len(image_paths)} 张图像, 线程数: {self.num_workers}")
            
        results = [None] * len(image_paths)
        future_to_index = {
            self.executor.submit(self.predict_single, path, **predict_kwargs): i 
            for i, path in enumerate(image_paths)
        }
        
        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                if self.logger:
                    self.logger.error(f"批量任务索引 {idx} 执行异常: {e}")
                    
        return results

    def cleanup(self):
        """关闭线程池"""
        self.executor.shutdown(wait=True)
        self._model = None
