"""
性能基准测试框架
用于测试和验证各种性能优化的效果
"""
import time
import psutil
import torch
from pathlib import Path
from typing import Dict, Any, List, Callable
import logging
import json
from datetime import datetime
from importlib import import_module

logger = logging.getLogger(__name__)


class PerformanceBenchmark:
    """
    性能基准测试工具
    
    使用方法:
        >>> benchmark = PerformanceBenchmark()
        >>> 
        >>> # 测试GUI启动速度
        >>> @benchmark.measure("GUI启动")
        >>> def test_gui_startup():
        >>>     from yolov8.gui.main_window.window import MainWindow
        >>>     window = MainWindow()
        >>> 
        >>> benchmark.run_all()
        >>> benchmark.print_results()
        >>> benchmark.save_results("benchmark_results.json")
    """
    
    def __init__(self, name: str = "YOLOv8性能基准测试"):
        """初始化基准测试"""
        self.name = name
        self.tests: List[Dict[str, Any]] = []
        self.results: List[Dict[str, Any]] = []
        
    def measure(self, test_name: str):
        """装饰器：测量函数执行时间和资源占用"""
        def decorator(func: Callable):
            def wrapper(*args, **kwargs):
                logger.info(f"开始测试: {test_name}")
                
                # 记录开始状态
                process = psutil.Process()
                start_memory = process.memory_info().rss / 1024 / 1024  # MB
                start_time = time.perf_counter()
                
                # 执行测试
                try:
                    result = func(*args, **kwargs)
                    success = True
                    error_msg = None
                except Exception as e:
                    result = None
                    success = False
                    error_msg = str(e)
                    logger.error(f"测试失败: {test_name}, 错误: {e}")
                
                # 记录结束状态
                end_time = time.perf_counter()
                end_memory = process.memory_info().rss / 1024 / 1024  # MB
                
                # 保存结果
                test_result = {
                    'test_name': test_name,
                    'execution_time': end_time - start_time,
                    'memory_used': end_memory - start_memory,
                    'start_memory': start_memory,
                    'end_memory': end_memory,
                    'success': success,
                    'error': error_msg,
                    'timestamp': datetime.now().isoformat()
                }
                self.results.append(test_result)
                
                logger.info(
                    f"测试完成: {test_name} | "
                    f"耗时: {test_result['execution_time']:.3f}秒 | "
                    f"内存: {test_result['memory_used']:.1f}MB"
                )
                
                return result
            
            # 注册测试
            self.tests.append({
                'name': test_name,
                'function': wrapper
            })
            
            return wrapper
        return decorator
    
    def run_all(self):
        """运行所有注册的测试"""
        logger.info(f"开始运行{len(self.tests)}个基准测试...")
        self.results = []
        
        for test in self.tests:
            test['function']()
        
        logger.info(f"所有测试完成，共{len(self.results)}个结果")
    
    def print_results(self):
        """打印测试结果"""
        print(f"\n{'='*70}")
        print(f"{self.name}")
        print(f"{'='*70}\n")
        
        for i, result in enumerate(self.results, 1):
            status = "✅ 成功" if result['success'] else "❌ 失败"
            print(f"{i}. {result['test_name']} - {status}")
            print(f"   耗时: {result['execution_time']:.3f}秒")
            print(f"   内存: {result['memory_used']:.1f}MB")
            if not result['success']:
                print(f"   错误: {result['error']}")
            print()
    
    def save_results(self, output_path: str):
        """保存测试结果到JSON"""
        output_file = Path(output_path)
        
        report = {
            'benchmark_name': self.name,
            'timestamp': datetime.now().isoformat(),
            'total_tests': len(self.results),
            'successful_tests': sum(1 for r in self.results if r['success']),
            'failed_tests': sum(1 for r in self.results if not r['success']),
            'results': self.results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"基准测试结果已保存到: {output_file}")
    
    def compare_with_baseline(self, baseline_path: str) -> Dict[str, Any]:
        """与基准结果比较"""
        baseline_file = Path(baseline_path)
        
        if not baseline_file.exists():
            logger.warning(f"基准文件不存在: {baseline_path}")
            return {}
        
        with open(baseline_file, 'r', encoding='utf-8') as f:
            baseline = json.load(f)
        
        comparisons = []
        for current in self.results:
            # 查找基准中的对应测试
            baseline_test = next(
                (r for r in baseline['results'] if r['test_name'] == current['test_name']),
                None
            )
            
            if baseline_test:
                time_diff = current['execution_time'] - baseline_test['execution_time']
                time_percent = (time_diff / baseline_test['execution_time']) * 100
                
                memory_diff = current['memory_used'] - baseline_test['memory_used']
                
                comparisons.append({
                    'test_name': current['test_name'],
                    'time_baseline': baseline_test['execution_time'],
                    'time_current': current['execution_time'],
                    'time_diff': time_diff,
                    'time_change_percent': time_percent,
                    'memory_baseline': baseline_test['memory_used'],
                    'memory_current': current['memory_used'],
                    'memory_diff': memory_diff,
                    'improved': time_diff < 0  # 时间减少为改进
                })
        
        return {
            'comparisons': comparisons,
            'baseline_date': baseline['timestamp'],
            'current_date': datetime.now().isoformat()
        }


def create_standard_benchmark() -> PerformanceBenchmark:
    """创建标准性能基准测试"""
    benchmark = PerformanceBenchmark("YOLOv8标准性能测试")
    
    @benchmark.measure("模块导入速度")
    def test_import_speed():
        for module_name in ("yolov8.cli", "yolov8.core.train", "yolov8.core.predict"):
            import_module(module_name)
    
    @benchmark.measure("配置加载速度")
    def test_config_loading():
        from yolov8.utils.common_init import init_common_modules
        config, logger, path_helper = init_common_modules(init_logger=False)
    
    @benchmark.measure("模型加载速度 (小模型)")
    def test_model_loading():
        if torch.cuda.is_available():
            from ultralytics import YOLO
            YOLO('yolov8/weights/yolov8n.pt')
    
    return benchmark


if __name__ == "__main__":
    # 运行标准基准测试
    benchmark = create_standard_benchmark()
    benchmark.run_all()
    benchmark.print_results()
    benchmark.save_results("benchmark_results.json")
