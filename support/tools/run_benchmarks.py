#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行性能基准测试并生成报告
"""

import sys
from pathlib import Path
import logging

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.performance_monitor import PerformanceMonitor, BenchmarkRunner
import time

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def benchmark_config_operations():
    """基准测试：配置操作"""
    from yolov8.utils.config_schema import YOLOConfig
    
    monitor = PerformanceMonitor(name="配置操作", logger=logger)
    
    # 测试配置创建
    with monitor.measure("配置创建"):
        for _ in range(100):
            config = YOLOConfig()
    
    # 测试配置读取
    config = YOLOConfig()
    with monitor.measure("配置读取"):
        for _ in range(1000):
            value = config.get('training.epochs')
    
    # 测试配置修改
    with monitor.measure("配置修改"):
        for i in range(100):
            config.set('training.epochs', i)
    
    return monitor


def benchmark_command_operations():
    """基准测试：命令操作"""
    from yolov8.commands.base import BaseCommand
    from unittest.mock import Mock
    
    monitor = PerformanceMonitor(name="命令操作", logger=logger)
    
    mock_config = Mock()
    
    # 测试命令创建
    with monitor.measure("命令创建"):
        for _ in range(100):
            cmd = BaseCommand(config=mock_config)
    
    # 测试命令运行
    class TestCommand(BaseCommand):
        def execute(self, **kwargs):
            return {'success': True}
    
    with monitor.measure("命令运行"):
        for _ in range(50):
            cmd = TestCommand(config=mock_config)
            result = cmd.run()
    
    return monitor


def benchmark_memory_operations():
    """基准测试：内存操作"""
    from yolov8.utils.performance_utils import MemoryManager
    import numpy as np
    
    monitor = PerformanceMonitor(name="内存操作", logger=logger)
    
    memory_manager = MemoryManager(logger=logger)
    
    # 测试内存分配
    with monitor.measure("内存分配"):
        large_arrays = [np.random.randn(1000, 1000) for _ in range(10)]
    
    # 测试内存清理
    with monitor.measure("内存清理"):
        del large_arrays
        memory_manager.optimize_memory()
    
    # 测试内存监控
    with monitor.measure("内存监控"):
        for _ in range(100):
            usage = memory_manager.get_memory_usage()
    
    return monitor


def benchmark_batch_processing():
    """基准测试：批处理"""
    from yolov8.utils.performance_utils import BatchProcessor
    
    monitor = PerformanceMonitor(name="批处理", logger=logger)
    
    def process_item(x):
        return x ** 2
    
    items = list(range(1000))
    batch_processor = BatchProcessor(batch_size=50, logger=logger)
    
    # 测试批处理
    with monitor.measure("批处理-1000项"):
        results = batch_processor.process_in_batches(
            items,
            process_item,
            clear_cache_every=10
        )
    
    return monitor


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始性能基准测试")
    logger.info("=" * 60)
    
    # 创建基准测试运行器
    runner = BenchmarkRunner(output_dir="benchmarks")
    
    # 运行各项基准测试
    benchmarks = [
        ("配置操作", benchmark_config_operations),
        ("命令操作", benchmark_command_operations),
        ("内存操作", benchmark_memory_operations),
        ("批处理", benchmark_batch_processing),
    ]
    
    results = []
    for name, func in benchmarks:
        logger.info(f"\n运行基准测试: {name}")
        logger.info("-" * 60)
        
        monitor = func()
        monitor.print_summary()
        
        # 保存报告
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"benchmarks/{name}_{timestamp}.json"
        monitor.save_report(report_path)
        
        results.append({
            'name': name,
            'summary': monitor.get_summary(),
            'report_path': report_path
        })
    
    # 生成总结报告
    logger.info("\n" + "=" * 60)
    logger.info("基准测试总结")
    logger.info("=" * 60)
    
    for result in results:
        summary = result['summary']
        logger.info(f"\n{result['name']}:")
        logger.info(f"  总操作数: {summary['total_operations']}")
        logger.info(f"  平均耗时: {summary['avg_time_ms']:.2f} ms")
        logger.info(f"  总耗时: {summary['total_time_ms']:.2f} ms")
        logger.info(f"  报告路径: {result['report_path']}")
    
    logger.info("\n" + "=" * 60)
    logger.info("所有基准测试完成！")
    logger.info("=" * 60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
