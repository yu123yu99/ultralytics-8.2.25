#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能优化使用示例
展示如何使用预热、异步和批处理优化
"""

import asyncio
import time
from pathlib import Path

# 示例 1: 模型预热
def example_warmup():
    """示例：使用模型预热"""
    from yolov8.vlm.vlm_manager import VLMManager
    from yolov8.vlm.warmup import ModelWarmer
    
    print("=" * 60)
    print("示例 1: 模型预热")
    print("=" * 60)
    
    # 创建 VLM 管理器
    vlm = VLMManager(backend='mock')
    
    # 创建预热器
    warmer = ModelWarmer(verbose=True)
    
    # 预热模型
    def warmup_func(image, prompt):
        return vlm.analyze(image, prompt)
    
    stats = warmer.warmup_model(warmup_func, iterations=5)
    
    print(f"\n预热统计:")
    print(f"  平均时间: {stats['avg_time']*1000:.2f}ms")
    print(f"  最小时间: {stats['min_time']*1000:.2f}ms")
    print(f"  最大时间: {stats['max_time']*1000:.2f}ms")
    print(f"  标准差: {stats['std_time']*1000:.2f}ms")


# 示例 2: 异步分析
async def example_async():
    """示例：使用异步分析"""
    from yolov8.vlm.async_manager import AsyncVLMManager
    
    print("\n" + "=" * 60)
    print("示例 2: 异步分析")
    print("=" * 60)
    
    # 创建异步 VLM 管理器
    vlm = AsyncVLMManager(backend='mock')
    vlm.set_max_concurrent(5)
    
    # 单个异步分析
    print("\n单个异步分析:")
    result = await vlm.analyze_async('test.jpg', '描述这张图片')
    print(f"  结果: {result}")
    
    # 批量异步分析
    print("\n批量异步分析:")
    images = [f'image_{i}.jpg' for i in range(10)]
    
    start_time = time.time()
    results = await vlm.analyze_batch_async(images, '描述图片')
    elapsed = time.time() - start_time
    
    print(f"  处理了 {len(results)} 张图片")
    print(f"  总耗时: {elapsed:.2f}s")
    print(f"  平均: {elapsed/len(results)*1000:.2f}ms/图片")


# 示例 3: 批处理优化
def example_batch_optimization():
    """示例：使用批处理优化"""
    from yolov8.vlm.batch_optimizer import DynamicBatchOptimizer
    
    print("\n" + "=" * 60)
    print("示例 3: 批处理优化")
    print("=" * 60)
    
    # 创建动态批处理优化器
    optimizer = DynamicBatchOptimizer(
        min_batch_size=1,
        max_batch_size=32,
        target_memory_mb=500.0
    )
    
    # 估算最优批大小
    batch_size = optimizer.estimate_batch_size(sample_memory_mb=10.0)
    print(f"\n估算的最优批大小: {batch_size}")
    
    # 分割数据
    images = [f'image_{i}.jpg' for i in range(100)]
    batches = optimizer.split_into_batches(images, batch_size=batch_size)
    
    print(f"将 {len(images)} 张图片分成 {len(batches)} 个批次")
    print(f"每批大小: {[len(b) for b in batches[:5]]}... (显示前5个)")


# 示例 4: 性能分析
def example_profiling():
    """示例：使用性能分析"""
    from yolov8.vlm.vlm_manager import VLMManager
    from yolov8.utils.profiler import TimeProfiler, MemoryProfiler
    
    print("\n" + "=" * 60)
    print("示例 4: 性能分析")
    print("=" * 60)
    
    vlm = VLMManager(backend='mock')
    
    # 时间分析
    print("\n时间分析:")
    with TimeProfiler("VLM分析") as timer:
        for i in range(10):
            vlm.analyze(f'image_{i}.jpg', '描述图片')
    
    print(f"  总耗时: {timer.elapsed*1000:.2f}ms")
    
    # 内存分析
    print("\n内存分析:")
    with MemoryProfiler("VLM分析") as mem:
        for i in range(50):
            vlm.analyze(f'image_{i}.jpg', '描述图片')
    
    if mem.available:
        print(f"  内存增长: {mem.memory_increase:.2f}MB")


# 示例 5: 综合优化
async def example_comprehensive():
    """示例：综合使用所有优化"""
    from yolov8.vlm.async_manager import AsyncVLMManager, AsyncBatchProcessor
    from yolov8.vlm.warmup import ModelWarmer
    from yolov8.utils.profiler import ComprehensiveProfiler
    
    print("\n" + "=" * 60)
    print("示例 5: 综合优化")
    print("=" * 60)
    
    # 创建异步 VLM 管理器
    vlm = AsyncVLMManager(backend='mock')
    vlm.set_max_concurrent(5)
    
    # 预热
    print("\n1. 预热模型...")
    warmer = ModelWarmer(verbose=False)
    
    def warmup_func(image, prompt):
        return vlm.analyze(image, prompt)
    
    warmer.warmup_model(warmup_func, iterations=3)
    print("   ✓ 预热完成")
    
    # 创建批处理器
    print("\n2. 创建批处理器...")
    processor = AsyncBatchProcessor(
        vlm_manager=vlm,
        batch_size=10,
        max_concurrent=5
    )
    print("   ✓ 批处理器就绪")
    
    # 处理大批量数据
    print("\n3. 处理大批量数据...")
    images = [f'image_{i}.jpg' for i in range(100)]
    
    with ComprehensiveProfiler("大批量处理") as profiler:
        results = await processor.process_large_batch(
            images,
            '描述图片',
            show_progress=True
        )
    
    print(f"\n   ✓ 处理完成: {len(results)} 张图片")
    
    # 显示性能报告
    profiler.print_report(top_n=5)


# 主函数
def main():
    """运行所有示例"""
    print("\n" + "=" * 60)
    print("性能优化使用示例")
    print("=" * 60)
    
    # 运行同步示例
    example_warmup()
    example_batch_optimization()
    example_profiling()
    
    # 运行异步示例
    print("\n运行异步示例...")
    asyncio.run(example_async())
    asyncio.run(example_comprehensive())
    
    print("\n" + "=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
