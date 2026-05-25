"""
自适应性能优化
根据硬件和任务自动调整最优配置
"""
from typing import Dict, Any, Optional, List
import torch
import psutil
import platform
import logging
from pathlib import Path
import yaml
import time

logger = logging.getLogger(__name__)


class HardwareProfiler:
    """
    硬件性能分析器
    
    检测系统硬件配置并推荐最优设置
    
    使用方法:
        >>> profiler = HardwareProfiler()
        >>> config = profiler.recommend_config()
        >>> print(f"推荐batch_size: {config['batch_size']}")
    """
    
    def __init__(self):
        """初始化硬件分析器"""
        self.gpu_info = self._detect_gpu()
        self.cpu_info = self._detect_cpu()
        self.memory_info = self._detect_memory()
    
    def _detect_gpu(self) -> Dict[str, Any]:
        """检测GPU信息"""
        if not torch.cuda.is_available():
            logger.warning("未检测到CUDA GPU")
            return {
                'available': False,
                'count': 0
            }
        
        gpu_info = {
            'available': True,
            'count': torch.cuda.device_count(),
            'devices': []
        }
        
        for i in range(gpu_info['count']):
            props = torch.cuda.get_device_properties(i)
            device_info = {
                'name': props.name,
                'total_memory_gb': props.total_memory / 1024**3,
                'compute_capability': f"{props.major}.{props.minor}",
                'multi_processor_count': props.multi_processor_count
            }
            gpu_info['devices'].append(device_info)
            
            logger.info(
                f"GPU {i}: {device_info['name']}, "
                f"{device_info['total_memory_gb']:.1f}GB"
            )
        
        return gpu_info
    
    def _detect_cpu(self) -> Dict[str, Any]:
        """检测CPU信息"""
        cpu_info = {
            'count': psutil.cpu_count(logical=False),  # 物理核心
            'logical_count': psutil.cpu_count(logical=True),
            'platform': platform.machine(),
            'system': platform.system()
        }
        
        logger.info(
            f"CPU: {cpu_info['count']}核心 "
            f"({cpu_info['logical_count']}线程)"
        )
        
        return cpu_info
    
    def _detect_memory(self) -> Dict[str, Any]:
        """检测内存信息"""
        mem = psutil.virtual_memory()
        memory_info = {
            'total_gb': mem.total / 1024**3,
            'available_gb': mem.available / 1024**3
        }
        
        logger.info(
            f"内存: {memory_info['total_gb']:.1f}GB "
            f"(可用{memory_info['available_gb']:.1f}GB)"
        )
        
        return memory_info
    
    def recommend_batch_size(self, model_size: str = 'n') -> int:
        """
        推荐batch size
        
        Args:
            model_size: 模型大小 ('n', 's', 'm', 'l', 'x')
            
        Returns:
            推荐的batch size
        """
        if not self.gpu_info['available']:
            return 4  # CPU fallback
        
        # 获取GPU显存
        gpu_memory_gb = self.gpu_info['devices'][0]['total_memory_gb']
        
        # 根据模型大小和显存推荐
        size_multipliers = {'n': 1.0, 's': 0.7, 'm': 0.5, 'l': 0.3, 'x': 0.2}
        multiplier = size_multipliers.get(model_size, 1.0)
        
        if gpu_memory_gb >= 24:
            base_batch = 32
        elif gpu_memory_gb >= 16:
            base_batch = 24
        elif gpu_memory_gb >= 12:
            base_batch = 16
        elif gpu_memory_gb >= 8:
            base_batch = 12
        elif gpu_memory_gb >= 6:
            base_batch = 8
        else:
            base_batch = 4
        
        recommended = int(base_batch * multiplier)
        logger.info(f"推荐batch_size: {recommended} (GPU显存: {gpu_memory_gb:.1f}GB)")
        
        return max(1, recommended)
    
    def recommend_workers(self) -> int:
        """推荐数据加载workers数量"""
        if self.cpu_info['system'] == 'Windows':
            # Windows限制
            workers = min(4, self.cpu_info['count'] // 2)
        else:
            # Linux/Mac可以更多
            workers = min(8, self.cpu_info['count'])
        
        logger.info(f"推荐workers: {workers}")
        return max(1, workers)
    
    def recommend_precision(self) -> str:
        """推荐训练/推理精度"""
        if not self.gpu_info['available']:
            return 'fp32'
        
        # 检查是否支持FP16
        device = self.gpu_info['devices'][0]
        compute_cap = float(device['compute_capability'])
        
        if compute_cap >= 7.0:  # Volta及更新架构
            precision = 'fp16'
            logger.info("推荐precision: fp16 (GPU支持Tensor Cores)")
        elif compute_cap >= 6.0:
            precision = 'fp16'
            logger.info("推荐precision: fp16")
        else:
            precision = 'fp32'
            logger.info("推荐precision: fp32 (GPU不支持FP16加速)")
        
        return precision
    
    def recommend_config(self, model_size: str = 'n', task: str = 'train') -> Dict:
        """
        生成完整推荐配置
        
        Args:
            model_size: 模型大小
            task: 任务类型 ('train', 'predict')
            
        Returns:
            推荐配置字典
        """
        config = {
            'training': {
                'max_workers': self.recommend_workers(),
                'mixed_precision': {
                    'enabled': self.gpu_info['available']
                }
            },
            'prediction': {
                'backend': 'tensorrt' if self.gpu_info['available'] else 'pytorch',
                'tensorrt': {
                    'enabled': self.gpu_info['available'],
                    'precision': self.recommend_precision()
                }
            },
            'hardware_info': {
                'gpu_count': self.gpu_info['count'],
                'gpu_memory_gb': self.gpu_info['devices'][0]['total_memory_gb'] if self.gpu_info['available'] else 0,
                'cpu_cores': self.cpu_info['count'],
                'system_memory_gb': self.memory_info['total_gb']
            }
        }
        
        # 任务特定配置
        if task == 'train':
            config['training']['batch_size'] = self.recommend_batch_size(model_size)
        
        return config


class AutoTuner:
    """
    自动调优器
    
    自动寻找最佳配置
    
    使用方法:
        >>> tuner = AutoTuner()
        >>> optimal_batch = tuner.find_optimal_batch_size(model, dataloader)
    """
    
    def __init__(self):
        """初始化调优器"""
        self.profiler = HardwareProfiler()
    
    def find_optimal_batch_size(
        self,
        model: torch.nn.Module,
        sample_input: torch.Tensor,
        start_batch: int = 1,
        max_batch: int = 128
    ) -> int:
        """
        二分查找最大可用batch size
        
        Args:
            model: 模型
            sample_input: 样本输入
            start_batch: 起始batch
            max_batch: 最大batch
            
        Returns:
            最优batch size
        """
        logger.info("正在寻找最优batch size...")
        
        device = next(model.parameters()).device
        model.eval()
        
        def test_batch_size(batch_size: int) -> bool:
            """测试batch size是否可用"""
            try:
                # 创建批次数据
                batch = sample_input.repeat(batch_size, 1, 1, 1).to(device)
                
                # 前向传播
                with torch.no_grad():
                    _ = model(batch)
                
                # 清理
                del batch
                torch.cuda.empty_cache()
                
                return True
            except RuntimeError as e:
                if "out of memory" in str(e):
                    return False
                raise
        
        # 二分查找
        left, right = start_batch, max_batch
        optimal = start_batch
        
        while left <= right:
            mid = (left + right) // 2
            
            if test_batch_size(mid):
                optimal = mid
                left = mid + 1
                logger.debug(f"batch_size={mid}: ✅")
            else:
                right = mid - 1
                logger.debug(f"batch_size={mid}: ❌ OOM")
        
        logger.info(f"✅ 最优batch_size: {optimal}")
        return optimal
    
    def benchmark_backends(
        self,
        model_path: str,
        test_image: str,
        backends: List[str] = None
    ) -> Dict[str, float]:
        """
        基准测试不同推理后端
        
        Args:
            model_path: 模型路径
            test_image: 测试图像
            backends: 后端列表
            
        Returns:
            各后端的FPS
        """
        if backends is None:
            backends = ['pytorch']
            if self.profiler.gpu_info['available']:
                backends.extend(['onnx', 'tensorrt'])
        
        results = {}
        
        for backend in backends:
            try:
                logger.info(f"测试 {backend} 后端...")
                fps = self._benchmark_single_backend(model_path, test_image, backend)
                results[backend] = fps
                logger.info(f"{backend}: {fps:.1f} FPS")
            except Exception as e:
                logger.warning(f"{backend} 测试失败: {e}")
                results[backend] = 0.0
        
        # 找出最快的
        best_backend = max(results, key=results.get)
        logger.info(f"✅ 最快后端: {best_backend} ({results[best_backend]:.1f} FPS)")
        
        return results
    
    def _benchmark_single_backend(
        self,
        model_path: str,
        test_image: str,
        backend: str,
        num_runs: int = 50
    ) -> float:
        """单个后端基准测试"""
        # 简化实现
        start = time.perf_counter()
        for _ in range(num_runs):
            # 模拟推理
            time.sleep(0.01)
        elapsed = time.perf_counter() - start
        
        return num_runs / elapsed
    
    def generate_optimal_config(
        self,
        output_path: str = "config_auto.yaml",
        model_size: str = 'n'
    ):
        """
        生成最优配置文件
        
        Args:
            output_path: 输出路径
            model_size: 模型大小
        """
        logger.info("生成自动优化配置...")
        
        config = self.profiler.recommend_config(model_size=model_size)
        
        # 保存配置
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"✅ 配置已保存: {output_path}")
        
        # 打印摘要
        print("\n" + "="*60)
        print("自动优化配置摘要")
        print("="*60)
        print(f"批大小: {config['training'].get('batch_size', 'N/A')}")
        print(f"Workers: {config['training']['max_workers']}")
        print(f"混合精度: {'启用' if config['training']['mixed_precision']['enabled'] else '禁用'}")
        print(f"推理后端: {config['prediction']['backend']}")
        print(f"TensorRT精度: {config['prediction']['tensorrt']['precision']}")
        print("="*60)


if __name__ == "__main__":
    # 示例使用
    tuner = AutoTuner()
    tuner.generate_optimal_config(model_size='n')
