#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异步 VLM 管理器
支持异步图像分析和批量处理
"""

import asyncio
import logging
import math
from typing import List, Union
from pathlib import Path
from .vlm_manager import VLMManager
from .optimizations import ResultCache

logger = logging.getLogger(__name__)


def _coerce_max_concurrent(value, default: int = 2) -> int:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(1, int(number))


class AsyncVLMManager(VLMManager):
    """异步 VLM 管理器"""

    def __init__(self, *args, **kwargs):
        """
        初始化异步 VLM 管理器
        
        Args:
            *args, **kwargs: 传递给 VLMManager 的参数
        """
        super().__init__(*args, **kwargs)
        self._semaphore = None
        self.cache = ResultCache()
        self._max_concurrent = self._read_max_concurrent()

    def _read_max_concurrent(self) -> int:
        try:
            value = self.config.get("max_concurrent", 2)
        except Exception:
            value = 2
        return _coerce_max_concurrent(value, 2)

    async def analyze_async(
        self,
        image_path: Union[str, Path],
        prompt: str,
        **kwargs
    ) -> str:
        """
        异步图像分析
        
        Args:
            image_path: 图像路径
            prompt: 提示词
            **kwargs: 其他参数
            
        Returns:
            分析结果
        """
        image_path = self._normalize_image_path_input(image_path)
        prompt = self._validate_prompt_input(prompt)

        # 1. 异步检查缓存
        cached_result = self.cache.get(str(image_path), prompt)
        if cached_result:
            return cached_result

        # 2. 使用信号量限制并发
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        
        async with self._semaphore:
            # 在线程池中执行同步分析
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                self.analyze,
                image_path,
                prompt
            )
            result = self._coerce_backend_text(result, "VLM async analysis")
            
            # 3. 异步存入缓存
            if result and "Error" not in result:
                self.cache.set(str(image_path), prompt, result)
            
            return result
    
    async def analyze_batch_async(
        self,
        images: List[Union[str, Path]],
        prompts: Union[str, List[str]],
        **kwargs
    ) -> List[str]:
        """
        异步批量分析
        
        Args:
            images: 图像路径列表
            prompts: 提示词或提示词列表
            **kwargs: 其他参数
            
        Returns:
            分析结果列表
        """
        if not isinstance(images, (list, tuple)):
            raise ValueError("images must be a list")

        # 统一提示词格式
        if isinstance(prompts, str):
            prompts = [prompts] * len(images)
        elif not isinstance(prompts, (list, tuple)):
            raise ValueError("prompts must be a string or list")

        images, prompts = self._normalize_batch_inputs(
            list(images),
            list(prompts),
        )
        
        # 创建异步任务
        tasks = [
            self.analyze_async(img, prompt, **kwargs)
            for img, prompt in zip(images, prompts, strict=True)
        ]
        
        # 并发执行
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # P3: 批处理后强制回收显存
        # 🔴 增强：使用 MemoryOrchestrator 执行更彻底的回收
        try:
            from yolov8.utils.resource_context import MemoryOrchestrator
            MemoryOrchestrator().force_collect()
            logger.info("VLM batch memory cleanup completed")
        except Exception as exc:
            logger.debug("VLM batch memory cleanup skipped: %s", exc, exc_info=True)

        # 处理异常
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"图像 {images[i]} 分析失败: {result}")
                processed_results.append(f"Error: {str(result)}")
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def analyze_directory_async(
        self,
        directory: Union[str, Path],
        prompt: str,
        pattern: str = "*.jpg",
        **kwargs
    ) -> dict:
        """
        异步分析目录中的所有图像
        
        Args:
            directory: 目录路径
            prompt: 提示词
            pattern: 文件匹配模式
            **kwargs: 其他参数
            
        Returns:
            {图像路径: 分析结果} 字典
        """
        try:
            directory = Path(directory)
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid VLM directory input: %s", exc)
            return {}
        if not isinstance(pattern, str) or not pattern.strip():
            pattern = "*.jpg"
        
        # 查找所有匹配的图像
        images = list(directory.glob(pattern))
        
        if not images:
            logger.warning(f"目录 {directory} 中没有找到匹配的图像")
            return {}
        
        logger.info(f"找到 {len(images)} 个图像，开始异步分析...")
        
        # 批量分析
        results = await self.analyze_batch_async(
            images,
            prompt,
            **kwargs
        )
        
        # 构建结果字典
        return {
            str(img): result
            for img, result in zip(images, results, strict=True)
        }
    
    async def generate_report_async(
        self,
        images: List[Union[str, Path]],
        context: dict,
        **kwargs
    ) -> str:
        """
        异步生成报告
        
        Args:
            images: 图像路径列表
            context: 上下文信息
            **kwargs: 其他参数
            
        Returns:
            生成的报告
        """
        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(
            None,
            self.generate_report,
            images,
            context
        )
        return report
    
    def set_max_concurrent(self, max_concurrent: int):
        """
        设置最大并发数
        
        Args:
            max_concurrent: 最大并发数
        """
        try:
            max_concurrent = int(float(max_concurrent))
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("max_concurrent must be numeric") from exc
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be greater than zero")
        self._max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)


class AsyncBatchProcessor:
    """异步批处理器"""
    
    def __init__(
        self,
        vlm_manager: AsyncVLMManager,
        batch_size: int = 10,
        max_concurrent: int = 5
    ):
        """
        初始化异步批处理器
        
        Args:
            vlm_manager: 异步 VLM 管理器
            batch_size: 批大小
            max_concurrent: 最大并发数
        """
        self.vlm = vlm_manager
        self.batch_size = _coerce_max_concurrent(batch_size, 10)
        self.max_concurrent = _coerce_max_concurrent(max_concurrent, 5)
        self.vlm.set_max_concurrent(self.max_concurrent)
    
    async def process_large_batch(
        self,
        images: List[Union[str, Path]],
        prompts: Union[str, List[str]],
        show_progress: bool = True
    ) -> List[str]:
        """
        处理大批量数据
        
        Args:
            images: 图像路径列表
            prompts: 提示词或提示词列表
            show_progress: 是否显示进度
            
        Returns:
            分析结果列表
        """
        total = len(images)
        results = []
        
        # 统一提示词格式
        if isinstance(prompts, str):
            prompts = [prompts] * total
        elif len(prompts) != total:
            raise ValueError("images and prompts must have the same length")
        
        # 分批处理
        for i in range(0, total, self.batch_size):
            batch_images = images[i:i + self.batch_size]
            batch_prompts = prompts[i:i + self.batch_size]
            
            if show_progress:
                logger.info(f"处理批次 {i//self.batch_size + 1}/{(total-1)//self.batch_size + 1}")
            
            # 异步处理当前批次
            batch_results = await self.vlm.analyze_batch_async(
                batch_images,
                batch_prompts
            )
            
            results.extend(batch_results)
        
        return results


# 便捷函数
async def analyze_images_async(
    images: List[Union[str, Path]],
    prompt: str,
    backend: str = 'auto',
    max_concurrent: int = 5,
    **kwargs
) -> List[str]:
    """
    异步分析多个图像的便捷函数
    
    Args:
        images: 图像路径列表
        prompt: 提示词
        backend: VLM 后端
        max_concurrent: 最大并发数
        **kwargs: 其他参数
        
    Returns:
        分析结果列表
    """
    vlm = AsyncVLMManager(backend=backend, **kwargs)
    vlm.set_max_concurrent(max_concurrent)
    
    results = await vlm.analyze_batch_async(images, prompt)
    return results


if __name__ == '__main__':
    # 测试代码
    async def test_async_vlm():
        """测试异步 VLM"""
        # 创建异步管理器
        vlm = AsyncVLMManager(backend='mock')
        vlm.set_max_concurrent(3)
        
        # 测试单个分析
        result = await vlm.analyze_async('test.jpg', '描述图片')
        print(f"单个分析结果: {result}")
        
        # 测试批量分析
        images = [f'img{i}.jpg' for i in range(10)]
        results = await vlm.analyze_batch_async(images, '描述图片')
        print(f"\n批量分析完成，共 {len(results)} 个结果")
        
        # 测试大批量处理
        processor = AsyncBatchProcessor(vlm, batch_size=5, max_concurrent=3)
        large_images = [f'img{i}.jpg' for i in range(50)]
        large_results = await processor.process_large_batch(
            large_images,
            '描述图片',
            show_progress=True
        )
        print(f"\n大批量处理完成，共 {len(large_results)} 个结果")
    
    # 运行测试
    asyncio.run(test_async_vlm())
