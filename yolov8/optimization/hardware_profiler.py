#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【硬件极限压测与剖析器 - Backend】
用于极限测算目标显卡（CUDA）支持的最大并发 Batch Size，
并生成包含前处理、网络推理、后处理的全链路精确耗时分解剖析图，防止生产部署时 OOM。
"""

import time
import torch
import logging
import numpy as np
from contextlib import contextmanager

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

class HardwareProfiler:
    def __init__(self, model_path: str, device: str = "0"):
        """
        初始化硬件剖析器。默认必须走 CUDA 才测得出极限性能，CPU 压测意义不大。
        """
        if YOLO is None:
            raise ImportError("Ultralytics package is required.")
        
        self.device = device
        self.model_path = model_path
        logger.info(f"[Profiler] 挂载压测模型: {model_path} @ cuda:{device}")
        
    def profile_max_batch_size(self, imgsz: int = 640, start_batch: int = 1, max_limit: int = 256):
        """
        二分法/指数步进法测出最大 Batch Size 限界，直到发生 CUDA Out Of Memory.
        本方法具有破坏性，执行后会清理显存。
        """
        
        # 为了捕获精准显存异常，仅利用纯 Torch 张量进行压测
        from yolov8.utils.model_manager import model_manager
        # 为了捕获精准显存异常，从管理器获取模型
        model = model_manager.get_model(self.model_path)
        # ultralytics model.model 才是底层的 nn.Module
        raw_model = model.model
        if self.device != "cpu":
            raw_model.to(torch.device(f"cuda:{self.device}"))
            
        raw_model.eval()
        
        current_batch = start_batch
        max_success = 0
        
        logger.info(f"[Profiler] 开始极限并发压测 (分辨率: {imgsz}x{imgsz})")
        
        # 预热一下
        try:
            dummy_input = torch.zeros((1, 3, imgsz, imgsz), device=f"cuda:{self.device}", dtype=torch.float16 if next(raw_model.parameters()).dtype == torch.float16 else torch.float32)
            _ = raw_model(dummy_input)
            torch.cuda.synchronize()
        except Exception as e:
            return {"error": f"预热启动失败, 模型可能无法适配该模式: {e}"}

        while current_batch <= max_limit:
            logger.info(f"   => 尝试压测并发 Batch Size = {current_batch}")
            try:
                # 构造对应显存申请
                dummy_input = torch.zeros((current_batch, 3, imgsz, imgsz), device=f"cuda:{self.device}")
                if next(raw_model.parameters()).dtype == torch.float16:
                    dummy_input = dummy_input.half()
                    
                _ = raw_model(dummy_input)
                torch.cuda.synchronize()
                
                # 如果没有抛出异常，记录为安全边界
                max_success = current_batch
                current_batch = int(current_batch * 1.5) # x1.5 倍数爬升
                
                # 清除显式显存防止累积干扰
                del dummy_input
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.warning(f" [!] 在 Batch={current_batch} 时触发 CUDA 显存溢出 (OOM) 保护拦截。")
                    torch.cuda.empty_cache()
                    break
                else:
                    return {"error": f"发生硬件或底层未知错误: {e}"}
        
        result = {
            "max_safe_batch_size": max_success,
            "max_tried_batch_size": current_batch if current_batch <= max_limit else "LIMIT_REACHED",
            "imgsz": imgsz
        }
        
        logger.info(f"[Profiler] 测试结束。当前硬件安全并发阈值推断为: {max_success} batch。")
        del raw_model
        del model
        torch.cuda.empty_cache()
        return result

    def profile_latency_breakdown(self, imgsz: int = 640, num_iters: int = 100):
        from yolov8.utils.model_manager import model_manager
        model = model_manager.get_model(self.model_path)
        
        # 产生一张假图模拟 OpenCV 采集结果
        dummy_img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        
        # 预热 10 次
        for _ in range(10):
            _ = model(dummy_img, stream=False, verbose=False)
            
        pre_times = []
        inf_times = []
        post_times = []
        
        logger.info(f"[Profiler] 正在采集 {num_iters} 帧连续流水线延迟特征...")
        for i in range(num_iters):
             # Ultralytics 内部返回的对象里存放了它们自己的精确性能计数器。我们可以直接提取。
             res_list = model(dummy_img, stream=False, verbose=False)
             if res_list:
                 res = res_list[0]
                 pre_times.append(res.speed.get("preprocess", 0.0))
                 inf_times.append(res.speed.get("inference", 0.0))
                 post_times.append(res.speed.get("postprocess", 0.0))
                 
        avg_pre = sum(pre_times) / len(pre_times)
        avg_inf = sum(inf_times) / len(inf_times)
        avg_post = sum(post_times) / len(post_times)
        total_fps = 1000.0 / (avg_pre + avg_inf + avg_post + 0.0001)
        
        logger.info(f"[Profiler] 延迟报告 -> 前处理 {avg_pre:.1f}ms | 推理 {avg_inf:.1f}ms | 后处理(NMS等) {avg_post:.1f}ms | 综合流 FPS {total_fps:.1f}")
        
        return {
            "avg_preprocess_ms": avg_pre,
            "avg_inference_ms": avg_inf,
            "avg_postprocess_ms": avg_post,
            "total_ms_per_frame": avg_pre + avg_inf + avg_post,
            "simulated_fps": total_fps
        }
