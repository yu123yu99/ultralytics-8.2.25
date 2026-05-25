#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试工具
用于测试和比较模型性能
"""

import time
import psutil
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging


class PerformanceBenchmark:
    """性能基准测试类"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化基准测试
        
        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.results = []
    
    def benchmark_inference(
        self,
        model_path: str,
        image_size: int = 640,
        num_runs: int = 100,
        warmup_runs: int = 10,
        device: str = 'cpu'
    ) -> Dict[str, Any]:
        """
        推理性能基准测试
        
        Args:
            model_path: 模型路径
            image_size: 图像尺寸
            num_runs: 运行次数
            warmup_runs: 预热次数
            device: 设备类型
            
        Returns:
            性能指标字典
        """
        self.logger.info(f"开始推理基准测试: {model_path}")
        self.logger.info(f"图像尺寸: {image_size}, 运行次数: {num_runs}, 设备: {device}")
        
        try:
            from ultralytics import YOLO
            
            # 加载模型
            model = YOLO(model_path)
            model.to(device)
            
            # 创建随机输入
            dummy_input = torch.randn(1, 3, image_size, image_size).to(device)
            
            # 预热
            self.logger.info(f"预热 {warmup_runs} 次...")
            for _ in range(warmup_runs):
                with torch.no_grad():
                    _ = model.predict(dummy_input, verbose=False)
            
            # 基准测试
            self.logger.info(f"开始基准测试 {num_runs} 次...")
            times = []
            memory_usage = []
            
            for i in range(num_runs):
                # 记录内存使用
                process = psutil.Process()
                mem_before = process.memory_info().rss / 1024 / 1024  # MB
                
                # 推理
                start_time = time.time()
                with torch.no_grad():
                    _ = model.predict(dummy_input, verbose=False)
                end_time = time.time()
                
                # 记录时间
                inference_time = (end_time - start_time) * 1000  # ms
                times.append(inference_time)
                
                # 记录内存
                mem_after = process.memory_info().rss / 1024 / 1024  # MB
                memory_usage.append(mem_after - mem_before)
                
                if (i + 1) % 20 == 0:
                    self.logger.info(f"进度: {i + 1}/{num_runs}")
            
            # 计算统计信息
            results = {
                'model_path': model_path,
                'image_size': image_size,
                'device': device,
                'num_runs': num_runs,
                'avg_time_ms': np.mean(times),
                'std_time_ms': np.std(times),
                'min_time_ms': np.min(times),
                'max_time_ms': np.max(times),
                'median_time_ms': np.median(times),
                'fps': 1000 / np.mean(times),
                'avg_memory_mb': np.mean(memory_usage),
                'max_memory_mb': np.max(memory_usage)
            }
            
            self.results.append(results)
            self._print_results(results)
            
            return results
            
        except Exception as e:
            self.logger.error(f"基准测试失败: {e}", exc_info=True)
            return {}
    
    def compare_models(
        self,
        model_paths: List[str],
        image_size: int = 640,
        num_runs: int = 100,
        device: str = 'cpu'
    ) -> Dict[str, Any]:
        """
        比较多个模型的性能
        
        Args:
            model_paths: 模型路径列表
            image_size: 图像尺寸
            num_runs: 运行次数
            device: 设备类型
            
        Returns:
            比较结果
        """
        self.logger.info(f"开始比较 {len(model_paths)} 个模型")
        
        results = []
        for model_path in model_paths:
            result = self.benchmark_inference(
                model_path=model_path,
                image_size=image_size,
                num_runs=num_runs,
                device=device
            )
            if result:
                results.append(result)
        
        # 生成比较报告
        comparison = self._generate_comparison(results)
        self._print_comparison(comparison)
        
        return comparison
    
    def benchmark_training(
        self,
        data_config: str,
        epochs: int = 10,
        batch_size: int = 16,
        device: str = 'cpu'
    ) -> Dict[str, Any]:
        """
        训练性能基准测试
        
        Args:
            data_config: 数据配置文件
            epochs: 训练轮数
            batch_size: 批次大小
            device: 设备类型
            
        Returns:
            性能指标
        """
        self.logger.info(f"开始训练基准测试")
        self.logger.info(f"数据配置: {data_config}, Epochs: {epochs}, Batch: {batch_size}")
        
        try:
            from ultralytics import YOLO
            
            # 创建模型
            model = YOLO('yolov8n.pt')
            
            # 记录开始时间
            start_time = time.time()
            start_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            # 训练
            results = model.train(
                data=data_config,
                epochs=epochs,
                batch=batch_size,
                device=device,
                verbose=False
            )
            
            # 记录结束时间
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            # 计算指标
            total_time = end_time - start_time
            time_per_epoch = total_time / epochs
            memory_usage = end_memory - start_memory
            
            benchmark_results = {
                'data_config': data_config,
                'epochs': epochs,
                'batch_size': batch_size,
                'device': device,
                'total_time_s': total_time,
                'time_per_epoch_s': time_per_epoch,
                'memory_usage_mb': memory_usage
            }
            
            self._print_training_results(benchmark_results)
            
            return benchmark_results
            
        except Exception as e:
            self.logger.error(f"训练基准测试失败: {e}", exc_info=True)
            return {}
    
    def _print_results(self, results: Dict[str, Any]):
        """打印结果"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("性能基准测试结果")
        self.logger.info("=" * 60)
        self.logger.info(f"模型: {results['model_path']}")
        self.logger.info(f"图像尺寸: {results['image_size']}")
        self.logger.info(f"设备: {results['device']}")
        self.logger.info(f"运行次数: {results['num_runs']}")
        self.logger.info("-" * 60)
        self.logger.info(f"平均推理时间: {results['avg_time_ms']:.2f} ms")
        self.logger.info(f"标准差: {results['std_time_ms']:.2f} ms")
        self.logger.info(f"最小时间: {results['min_time_ms']:.2f} ms")
        self.logger.info(f"最大时间: {results['max_time_ms']:.2f} ms")
        self.logger.info(f"中位数: {results['median_time_ms']:.2f} ms")
        self.logger.info(f"FPS: {results['fps']:.2f}")
        self.logger.info(f"平均内存使用: {results['avg_memory_mb']:.2f} MB")
        self.logger.info(f"最大内存使用: {results['max_memory_mb']:.2f} MB")
        self.logger.info("=" * 60 + "\n")
    
    def _generate_comparison(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成比较结果"""
        if not results:
            return {}
        
        # 找出最快的模型
        fastest = min(results, key=lambda x: x['avg_time_ms'])
        
        # 计算相对性能
        comparison = {
            'models': [],
            'fastest_model': fastest['model_path'],
            'fastest_time_ms': fastest['avg_time_ms']
        }
        
        for result in results:
            speedup = fastest['avg_time_ms'] / result['avg_time_ms']
            comparison['models'].append({
                'model': result['model_path'],
                'avg_time_ms': result['avg_time_ms'],
                'fps': result['fps'],
                'speedup': speedup,
                'relative_speed': f"{speedup:.2f}x"
            })
        
        return comparison
    
    def _print_comparison(self, comparison: Dict[str, Any]):
        """打印比较结果"""
        if not comparison:
            return
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("模型性能比较")
        self.logger.info("=" * 60)
        self.logger.info(f"最快模型: {comparison['fastest_model']}")
        self.logger.info(f"最快时间: {comparison['fastest_time_ms']:.2f} ms")
        self.logger.info("-" * 60)
        
        for model in comparison['models']:
            self.logger.info(f"\n模型: {model['model']}")
            self.logger.info(f"  平均时间: {model['avg_time_ms']:.2f} ms")
            self.logger.info(f"  FPS: {model['fps']:.2f}")
            self.logger.info(f"  相对速度: {model['relative_speed']}")
        
        self.logger.info("=" * 60 + "\n")
    
    def _print_training_results(self, results: Dict[str, Any]):
        """打印训练结果"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("训练性能基准测试结果")
        self.logger.info("=" * 60)
        self.logger.info(f"数据配置: {results['data_config']}")
        self.logger.info(f"Epochs: {results['epochs']}")
        self.logger.info(f"Batch Size: {results['batch_size']}")
        self.logger.info(f"设备: {results['device']}")
        self.logger.info("-" * 60)
        self.logger.info(f"总训练时间: {results['total_time_s']:.2f} s")
        self.logger.info(f"每轮时间: {results['time_per_epoch_s']:.2f} s")
        self.logger.info(f"内存使用: {results['memory_usage_mb']:.2f} MB")
        self.logger.info("=" * 60 + "\n")
    
    def save_results(self, output_path: str):
        """保存结果到文件"""
        import json
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"结果已保存到: {output_path}")


def main():
    """主函数 - 示例用法"""
    import argparse
    
    parser = argparse.ArgumentParser(description='性能基准测试工具')
    parser.add_argument('--model', type=str, required=True, help='模型路径')
    parser.add_argument('--image-size', type=int, default=640, help='图像尺寸')
    parser.add_argument('--num-runs', type=int, default=100, help='运行次数')
    parser.add_argument('--device', type=str, default='cpu', help='设备类型')
    parser.add_argument('--output', type=str, default='benchmark_results.json', help='输出文件')
    
    args = parser.parse_args()
    
    # 创建基准测试
    benchmark = PerformanceBenchmark()
    
    # 运行基准测试
    results = benchmark.benchmark_inference(
        model_path=args.model,
        image_size=args.image_size,
        num_runs=args.num_runs,
        device=args.device
    )
    
    # 保存结果
    benchmark.save_results(args.output)


if __name__ == '__main__':
    main()
