#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型预热工具
用于在正式推理前预热模型，获得稳定的性能
"""

import time
import numpy as np
from PIL import Image
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class ModelWarmer:
    """模型预热工具"""
    
    def __init__(self, verbose: bool = True):
        """
        初始化模型预热工具
        
        Args:
            verbose: 是否显示详细信息
        """
        self.verbose = verbose
        self.warmup_stats = {}
    
    def warmup_model(
        self,
        model_callable,
        iterations: int = 3,
        image_size: tuple = (224, 224),
        prompt: str = "warmup"
    ) -> dict:
        """
        预热模型以获得稳定性能
        
        Args:
            model_callable: 可调用的模型函数
            iterations: 预热迭代次数
            image_size: 虚拟图像大小
            prompt: 预热提示词
            
        Returns:
            预热统计信息
        """
        if self.verbose:
            logger.info(f"开始模型预热，迭代次数: {iterations}")
        
        # 创建虚拟图像
        dummy_image = self._create_dummy_image(image_size)
        
        # 预热迭代
        warmup_times = []
        for i in range(iterations):
            start_time = time.time()
            
            try:
                # 执行推理
                _ = model_callable(dummy_image, prompt)
                
                elapsed = time.time() - start_time
                warmup_times.append(elapsed)
                
                if self.verbose:
                    logger.info(f"预热迭代 {i+1}/{iterations}: {elapsed*1000:.2f}ms")
                    
            except Exception as e:
                logger.warning(f"预热迭代 {i+1} 失败: {e}")
        
        # 统计信息
        stats = {
            'iterations': iterations,
            'times': warmup_times,
            'avg_time': np.mean(warmup_times) if warmup_times else 0,
            'min_time': np.min(warmup_times) if warmup_times else 0,
            'max_time': np.max(warmup_times) if warmup_times else 0,
            'std_time': np.std(warmup_times) if warmup_times else 0
        }
        
        self.warmup_stats = stats
        
        if self.verbose:
            logger.info(f"预热完成！平均时间: {stats['avg_time']*1000:.2f}ms")
        
        return stats
    
    def _create_dummy_image(self, size: tuple) -> Image.Image:
        """
        创建虚拟图像
        
        Args:
            size: 图像大小 (width, height)
            
        Returns:
            PIL Image 对象
        """
        # 创建随机图像
        array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        return Image.fromarray(array)
    
    def get_stats(self) -> dict:
        """获取预热统计信息"""
        return self.warmup_stats


class AutoWarmer:
    """自动预热管理器"""
    
    def __init__(self, warmup_on_init: bool = True):
        """
        初始化自动预热管理器
        
        Args:
            warmup_on_init: 是否在初始化时自动预热
        """
        self.warmup_on_init = warmup_on_init
        self.is_warmed_up = False
        self.warmer = ModelWarmer(verbose=False)
    
    def ensure_warmup(self, model_callable, **kwargs):
        """
        确保模型已预热
        
        Args:
            model_callable: 可调用的模型函数
            **kwargs: 传递给 warmup_model 的参数
        """
        if not self.is_warmed_up:
            self.warmer.warmup_model(model_callable, **kwargs)
            self.is_warmed_up = True
    
    def reset(self):
        """重置预热状态"""
        self.is_warmed_up = False


def warmup_decorator(iterations: int = 3):
    """
    预热装饰器
    
    Args:
        iterations: 预热迭代次数
        
    Returns:
        装饰器函数
    """
    def decorator(func):
        warmed_up = {'status': False}
        
        def wrapper(self, *args, **kwargs):
            # 首次调用时预热
            if not warmed_up['status']:
                logger.info("首次调用，执行模型预热...")
                warmer = ModelWarmer(verbose=True)
                
                # 使用实际参数预热
                for _ in range(iterations):
                    try:
                        func(self, *args, **kwargs)
                    except Exception as _e:
                        logger.debug("Model warmup iteration failed: %s", _e, exc_info=True)
                warmed_up['status'] = True
                logger.info("模型预热完成！")
            
            # 正常执行
            return func(self, *args, **kwargs)
        
        return wrapper
    return decorator


if __name__ == '__main__':
    # 测试代码
    def dummy_model(image, prompt):
        """虚拟模型"""
        time.sleep(0.01)  # 模拟推理时间
        return "result"
    
    # 测试预热
    warmer = ModelWarmer(verbose=True)
    stats = warmer.warmup_model(dummy_model, iterations=5)
    
    print("\n预热统计:")
    print(f"平均时间: {stats['avg_time']*1000:.2f}ms")
    print(f"最小时间: {stats['min_time']*1000:.2f}ms")
    print(f"最大时间: {stats['max_time']*1000:.2f}ms")
    print(f"标准差: {stats['std_time']*1000:.2f}ms")
