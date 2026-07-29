"""
TensorRT性能调优工具
提供自动调优、性能分析和最佳配置推荐
"""
from collections.abc import Sequence
from typing import Any, Dict, List, Optional
from pathlib import Path
import logging
import json
import time

from yolov8.utils.inference_config import DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)


class TensorRTTuner:
    """
    TensorRT性能调优器
    
    使用方法:
>>> tuner = TensorRTTuner("yolov8/weights/yolov8n.pt")
        >>> best_config = tuner.auto_tune(test_image="test.jpg")
        >>> tuner.save_recommendations("tensorrt_config.json")
    """
    
    def __init__(self, model_path: str):
        """
        初始化调优器
        
        Args:
            model_path: PyTorch模型路径
        """
        self.model_path = Path(model_path)
        self.results: List[Dict[str, Any]] = []
        self.failed_results: List[Dict[str, Any]] = []
        self.best_config: Optional[Dict[str, Any]] = None
    
    def benchmark_config(
        self,
        precision: str,
        workspace_gb: int,
        test_image: str,
        num_runs: int = 100,
        warmup_runs: int = 10,
    ) -> Dict[str, Any]:
        """
        测试特定配置的性能
        
        Args:
            precision: 精度 (fp32, fp16, int8)
            workspace_gb: 工作空间大小
            test_image: 测试图像路径
            num_runs: 运行次数
            warmup_runs: 预热次数
            
        Returns:
            性能测试结果
        """
        logger.info(f"测试配置: precision={precision}, workspace={workspace_gb}GB")
        
        try:
            from yolov8.core.tensorrt_support import TensorRTExporter, TensorRTPredictor
            
            # 导出模型
            engine_path = self.model_path.with_suffix(
                f'.{precision}.ws{workspace_gb}.engine'
            )
            exporter = TensorRTExporter()
            
            export_start = time.perf_counter()
            success = exporter.export(
                model_path=str(self.model_path),
                output_path=str(engine_path),
                precision=precision,
                workspace_gb=workspace_gb
            )
            export_time = time.perf_counter() - export_start
            
            if not success:
                return {
                    'precision': precision,
                    'workspace_gb': workspace_gb,
                    'success': False,
                    'error': 'Export failed'
                }
            
            # 性能测试
            predictor = TensorRTPredictor(str(engine_path))
            
            # 预热
            for _ in range(warmup_runs):
                predictor.predict(test_image)
            
            # 正式测试
            latencies = []
            for _ in range(num_runs):
                start = time.perf_counter()
                predictor.predict(test_image)
                latencies.append(time.perf_counter() - start)
            
            # 统计
            avg_latency = sum(latencies) / len(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)
            fps = 1.0 / avg_latency
            
            result = {
                'precision': precision,
                'workspace_gb': workspace_gb,
                'success': True,
                'export_time': export_time,
                'avg_latency_ms': avg_latency * 1000,
                'min_latency_ms': min_latency * 1000,
                'max_latency_ms': max_latency * 1000,
                'fps': fps,
                'engine_size_mb': engine_path.stat().st_size / 1024 / 1024,
                'engine_path': str(engine_path.resolve()),
            }
            
            logger.info(
                f"结果: {fps:.1f} FPS, "
                f"延迟: {avg_latency*1000:.2f}ms, "
                f"引擎大小: {result['engine_size_mb']:.1f}MB"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"配置测试失败: {e}", exc_info=True)
            return {
                'precision': precision,
                'workspace_gb': workspace_gb,
                'success': False,
                'error': str(e)
            }
    
    def auto_tune(
        self,
        test_image: str,
        precisions: Sequence[str] | None = None,
        workspace_sizes: Sequence[int] | None = None,
        num_runs: int = 100,
        warmup_runs: int = 10,
    ) -> Optional[Dict[str, Any]]:
        """
        自动调优，测试所有配置组合
        
        Args:
            test_image: 测试图像
            precisions: 要测试的精度列表
            workspace_sizes: 要测试的工作空间大小列表
            num_runs: 每个配置的运行次数
            warmup_runs: 每个配置的预热次数
            
        Returns:
            最佳配置
        """
        logger.info("开始自动调优...")
        self.results = []
        self.failed_results = []
        precisions_to_test = ("fp32", "fp16") if precisions is None else tuple(precisions)
        workspaces_to_test = (2, 4, 8) if workspace_sizes is None else tuple(workspace_sizes)
        if not precisions_to_test:
            raise ValueError("precisions must not be empty")
        if not workspaces_to_test:
            raise ValueError("workspace_sizes must not be empty")
        if isinstance(num_runs, bool) or int(num_runs) <= 0:
            raise ValueError("num_runs must be a positive integer")
        if isinstance(warmup_runs, bool) or int(warmup_runs) < 0:
            raise ValueError("warmup_runs must be a non-negative integer")
        normalized_workspaces = []
        for workspace in workspaces_to_test:
            if isinstance(workspace, bool) or int(workspace) <= 0:
                raise ValueError("workspace_sizes must contain positive integers")
            normalized_workspaces.append(int(workspace))
        workspaces_to_test = tuple(normalized_workspaces)
        
        # 测试所有组合
        for precision in precisions_to_test:
            for workspace in workspaces_to_test:
                result = self.benchmark_config(
                    precision=precision,
                    workspace_gb=workspace,
                    test_image=test_image,
                    num_runs=int(num_runs),
                    warmup_runs=int(warmup_runs),
                )
                if result['success']:
                    self.results.append(result)
                else:
                    self.failed_results.append(result)
        
        # 找出最佳配置（基于FPS）
        if self.results:
            self.best_config = max(self.results, key=lambda x: x['fps'])
            logger.info(
                f"最佳配置: {self.best_config['precision']} + "
                f"{self.best_config['workspace_gb']}GB → "
                f"{self.best_config['fps']:.1f} FPS"
            )
        else:
            logger.warning("没有成功的配置")
            self.best_config = None
        
        return self.best_config
    
    def save_recommendations(self, output_path: str):
        """保存调优建议"""
        recommendations = {
            'model': str(self.model_path),
            'best_config': self.best_config,
            'all_results': self.results,
            'failed_results': self.failed_results,
            'summary': self._generate_summary()
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(recommendations, f, indent=2, ensure_ascii=False)
        
        logger.info(f"调优建议已保存到: {output_path}")
    
    def _generate_summary(self) -> Dict[str, Any]:
        """生成调优摘要"""
        if not self.results:
            return {}
        
        # 按精度分组
        by_precision = {}
        for result in self.results:
            prec = result['precision']
            if prec not in by_precision:
                by_precision[prec] = []
            by_precision[prec].append(result)
        
        # 统计
        summary = {
            'total_configs_tested': len(self.results),
            'precisions_tested': list(by_precision.keys()),
            'best_fps': max(r['fps'] for r in self.results),
            'best_latency_ms': min(r['avg_latency_ms'] for r in self.results),
        }
        
        # 各精度最佳
        for prec, results in by_precision.items():
            best = max(results, key=lambda x: x['fps'])
            summary[f'best_{prec}_fps'] = best['fps']
            summary[f'best_{prec}_latency_ms'] = best['avg_latency_ms']
        
        return summary
    
    def print_results(self):
        """打印调优结果"""
        print(f"\n{'='*70}")
        print("TensorRT性能调优结果")
        print(f"{'='*70}\n")
        
        if not self.results:
            print("无测试结果")
            return
        
        # 按FPS排序
        sorted_results = sorted(self.results, key=lambda x: x['fps'], reverse=True)
        
        print(f"{'排名':<6}{'精度':<8}{'工作空间':<12}{'FPS':<12}{'延迟(ms)':<12}{'引擎大小(MB)'}")
        print('-' * 70)
        
        for i, result in enumerate(sorted_results, 1):
            print(
                f"{i:<6}"
                f"{result['precision']:<8}"
                f"{result['workspace_gb']}GB{'':<8}"
                f"{result['fps']:<12.1f}"
                f"{result['avg_latency_ms']:<12.2f}"
                f"{result['engine_size_mb']:<12.1f}"
            )
        
        print(f"\n{'='*70}")
        print(f"推荐配置: {self.best_config['precision']} + {self.best_config['workspace_gb']}GB")
        print(f"预期FPS: {self.best_config['fps']:.1f}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    # 使用示例
    tuner = TensorRTTuner(DEFAULT_MODEL_PATH)
    best = tuner.auto_tune(test_image="test.jpg")
    tuner.print_results()
    tuner.save_recommendations("tensorrt_recommendations.json")
