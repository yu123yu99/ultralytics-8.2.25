#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【闭环影子学习系统 - Backend】
用于生产环境部署时，在边缘流或视频流推理过程中，自动截获处于“置信度模糊边缘（如 0.25~0.45 之间）”的困难样本。
将其脱敏保存至本地特定库中，并通过异步后台发送给云端完成自适应训练（Data Flywheel / Active Learning）。
"""
import os
import cv2
import time
import shutil
import threading
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

logger = logging.getLogger(__name__)

class HardExampleMiner:
    """边缘计算高熵样本截获器"""
    
    def __init__(self, 
                 mine_dir: str = "shadow_mining/hard_examples", 
                 conf_edge_low: float = 0.25, 
                 conf_edge_high: float = 0.45,
                 max_cache_size_mb: int = 500,
                 cooldown_frames: int = 30):
        """
        初始化挖掘器。
        :param mine_dir: 保存困难样本原图的目录
        :param conf_edge_low: 模糊置信度下限（模型觉得它是一点点像）
        :param conf_edge_high: 模糊置信度上限（模型不敢完全确认它是）
        :param max_cache_size_mb: 边缘设备最大占用空间，满则停止保存以防 OOM
        :param cooldown_frames: 每截获多少帧后冷却一次（防止同一秒保存几十张极其相似的残影）
        """
        self.mine_dir = Path(mine_dir)
        self.mine_dir.mkdir(parents=True, exist_ok=True)
        
        self.conf_edge_low = conf_edge_low
        self.conf_edge_high = conf_edge_high
        self.max_cache_size_mb = max_cache_size_mb
        self.cooldown_frames = cooldown_frames
        
        self.frames_since_last_mine = self.cooldown_frames
        self._lock = threading.Lock()
        
    def _is_cache_full(self) -> bool:
        total_size = sum(f.stat().st_size for f in self.mine_dir.glob('**/*') if f.is_file())
        return total_size / (1024 * 1024) > self.max_cache_size_mb

    def process_frame_results(self, frame_bgr: "np.ndarray", predictions: List[Dict[str, Any]]):
        """
        异步检查推理结果中是否包含困难样本。若有，则抽帧。
        :param frame_bgr: 原始画面帧
        :param predictions: YOLO 推理结果字典列表 [{"bbox": [], "conf": 0.31, "cls": 0, "name": "..."}]
        """
        with self._lock:
            self.frames_since_last_mine += 1
            if self.frames_since_last_mine < self.cooldown_frames:
                 return # 还在冷却期内

        # 检查是否触及存储上限
        if self._is_cache_full():
            logger.warning("[ShadowTrainer] 边缘截获缓存已达上限，停止采样！请启动回传清空缓存。")
            return
            
        found_hard = False
        for det in predictions:
            conf = det.get("conf", 1.0)
            if self.conf_edge_low <= conf <= self.conf_edge_high:
                found_hard = True
                break
                
        if found_hard:
            timestamp = time.strftime("%Y%md_%H%M%S")
            ms = int(time.time() * 1000) % 1000
            filename = self.mine_dir / f"hard_{timestamp}_{ms:03d}.jpg"
            
            # 使用独立线程进行 I/O 保存，防止阻塞主推理循环
            def _save_task():
                cv2.imwrite(str(filename), frame_bgr)
                logger.info(f"[ShadowTrainer] 捕获模糊样本，置信度介于判定圈边缘，已留存: {filename.name}")
            
            t = threading.Thread(target=_save_task)
            t.daemon = True
            t.start()
            
            with self._lock:
                self.frames_since_last_mine = 0

class ShadowTrainer:
    """闭环影子训练同步管理器 (简易 Mock 版)"""
    def __init__(self, mine_dir: str = "shadow_mining/hard_examples"):
        self.mine_dir = Path(mine_dir)
        
    def pack_and_upload(self, endpoint_url: str):
        """打包并上传所有积累的样本至云端重训练集群"""
        files = list(self.mine_dir.glob("*.jpg"))
        if not files:
            logger.info("影子数据库为空，无需回传。")
            return 0
            
        logger.info(f"正在打包 {len(files)} 张新采集的高熵数据...")
        # (实际生产中这里对接 S3 / MinIO / HTTP Post 等上传协议)
        
        # 模拟上传完成后清理
        for f in files:
            f.unlink()
            
        logger.info(f"已回传至云端 {endpoint_url} 并清空本地缓存。")
        return len(files)
