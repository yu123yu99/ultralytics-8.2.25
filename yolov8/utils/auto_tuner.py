"""
自适应性能优化
根据硬件和任务自动调整最优配置
"""

import importlib.util
from pathlib import Path
from typing import Dict, Any, Callable, List
import torch
import psutil
import platform
import logging

from yolov8.utils.auto_tuner_backends import (
    BackendBenchmarkSettings,
    InferenceBackendBenchmark,
    normalize_backends,
)
from yolov8.utils.auto_tuner_runtime import (
    BatchSizeSearcher,
    BatchSizeSearchSettings,
    HardwareRecommendationSettings,
    OptimalConfigSettings,
    write_yaml_atomic,
)
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings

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

    def __init__(
        self,
        *,
        config: Any = None,
        cuda_api: Any = None,
        psutil_api: Any = None,
        platform_api: Any = None,
        module_available: Callable[[str], bool] | None = None,
    ):
        """初始化硬件分析器"""
        self._config = config if config is not None else get_config_manager()
        self.settings = HardwareRecommendationSettings.from_config(self._config)
        self.config_generation_settings = OptimalConfigSettings.from_config(
            self._config
        )
        self._cuda = cuda_api if cuda_api is not None else torch.cuda
        self._psutil = psutil_api if psutil_api is not None else psutil
        self._platform = platform_api if platform_api is not None else platform
        self._module_available = (
            module_available
            if module_available is not None
            else self._default_module_available
        )
        self.gpu_info = self._detect_gpu()
        self.cpu_info = self._detect_cpu()
        self.memory_info = self._detect_memory()

    @staticmethod
    def _default_module_available(module_name: str) -> bool:
        try:
            return importlib.util.find_spec(module_name) is not None
        except (ImportError, AttributeError, ValueError):
            return False

    def _detect_gpu(self) -> Dict[str, Any]:
        """检测GPU信息"""
        if not self._cuda.is_available():
            logger.warning("未检测到CUDA GPU")
            return {"available": False, "count": 0, "devices": []}

        device_count = int(self._cuda.device_count())
        if device_count <= 0:
            logger.warning("CUDA报告可用，但未返回任何GPU设备")
            return {"available": False, "count": 0, "devices": []}
        gpu_info = {
            "available": True,
            "count": device_count,
            "devices": [],
        }

        for i in range(gpu_info["count"]):
            props = self._cuda.get_device_properties(i)
            device_info = {
                "name": props.name,
                "total_memory_gb": props.total_memory / 1024**3,
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": props.multi_processor_count,
            }
            gpu_info["devices"].append(device_info)

            logger.info(
                f"GPU {i}: {device_info['name']}, "
                f"{device_info['total_memory_gb']:.1f}GB"
            )

        return gpu_info

    def _detect_cpu(self) -> Dict[str, Any]:
        """检测CPU信息"""
        logical_count = self._psutil.cpu_count(logical=True)
        physical_count = self._psutil.cpu_count(logical=False)
        logical_count = max(1, int(logical_count or 1))
        physical_count = max(1, int(physical_count or logical_count))
        cpu_info = {
            "count": physical_count,
            "logical_count": logical_count,
            "platform": self._platform.machine(),
            "system": self._platform.system(),
        }

        logger.info(f"CPU: {cpu_info['count']}核心 ({cpu_info['logical_count']}线程)")

        return cpu_info

    def _detect_memory(self) -> Dict[str, Any]:
        """检测内存信息"""
        mem = self._psutil.virtual_memory()
        memory_info = {
            "total_gb": mem.total / 1024**3,
            "available_gb": mem.available / 1024**3,
        }

        logger.info(
            f"内存: {memory_info['total_gb']:.1f}GB "
            f"(可用{memory_info['available_gb']:.1f}GB)"
        )

        return memory_info

    def recommend_batch_size(self, model_size: str | None = None) -> int:
        """
        推荐batch size

        Args:
            model_size: 模型大小 ('n', 's', 'm', 'l', 'x')

        Returns:
            推荐的batch size
        """
        normalized_model_size = self.config_generation_settings.resolve_model_size(
            model_size
        )
        multiplier = self.settings.batch_multiplier(normalized_model_size)
        if not self.gpu_info["available"]:
            return self.settings.cpu_fallback_batch

        gpu_memory_gb = self._primary_gpu()["total_memory_gb"]
        base_batch = self.settings.default_gpu_batch
        for tier in self.settings.gpu_memory_batch_tiers:
            if gpu_memory_gb >= tier.minimum_gb:
                base_batch = tier.batch_size
                break

        recommended = int(base_batch * multiplier)
        logger.info(f"推荐batch_size: {recommended} (GPU显存: {gpu_memory_gb:.1f}GB)")

        return max(1, recommended)

    def recommend_workers(self) -> int:
        """推荐数据加载workers数量"""
        if self.cpu_info["system"] == "Windows":
            workers = min(
                self.settings.windows_max_workers,
                self.cpu_info["count"] // self.settings.windows_core_divisor,
            )
        else:
            workers = min(
                self.settings.other_max_workers,
                self.cpu_info["count"],
            )

        logger.info(f"推荐workers: {workers}")
        return max(1, workers)

    def recommend_precision(self) -> str:
        """推荐训练/推理精度"""
        if not self.gpu_info["available"]:
            return "fp32"

        device = self._primary_gpu()
        compute_cap = float(device["compute_capability"])

        if compute_cap >= self.settings.fp16_min_compute_capability:
            precision = "fp16"
            logger.info("推荐precision: fp16")
        else:
            precision = "fp32"
            logger.info("推荐precision: fp32 (GPU不支持FP16加速)")

        return precision

    def _primary_gpu(self) -> Dict[str, Any]:
        index = self.settings.primary_gpu_index
        devices = self.gpu_info.get("devices", [])
        if index >= len(devices):
            raise ValueError(
                f"primary_gpu_index={index} 超出可用GPU数量 {len(devices)}"
            )
        return devices[index]

    def _recommended_backend(self) -> str:
        candidates = (
            (
                self.settings.gpu_backend,
                self.settings.gpu_fallback_backend,
                self.settings.cpu_backend,
                "pytorch",
            )
            if self.gpu_info["available"]
            else (self.settings.cpu_backend, "pytorch")
        )
        for backend in candidates:
            module_name = self.settings.backend_modules.get(backend)
            if module_name is None or self._module_available(module_name):
                return backend
        return "pytorch"

    def recommend_config(
        self,
        model_size: str | None = None,
        task: str | None = None,
    ) -> Dict:
        """
        生成完整推荐配置

        Args:
            model_size: 模型大小
            task: 任务类型 ('train', 'predict')

        Returns:
            推荐配置字典
        """
        normalized_model_size = self.config_generation_settings.resolve_model_size(
            model_size
        )
        normalized_task = self.config_generation_settings.resolve_task(task)
        precision = self.recommend_precision()
        backend = self._recommended_backend()
        config = {
            "training": {
                "max_workers": self.recommend_workers(),
                "mixed_precision": {
                    "enabled": self.gpu_info["available"] and precision == "fp16"
                },
            },
            "prediction": {
                "backend": backend,
                "tensorrt": {
                    "enabled": backend == "tensorrt",
                    "precision": precision,
                },
            },
            "hardware_info": {
                "gpu_count": self.gpu_info["count"],
                "gpu_memory_gb": self._primary_gpu()["total_memory_gb"]
                if self.gpu_info["available"]
                else 0,
                "primary_gpu_index": self.settings.primary_gpu_index
                if self.gpu_info["available"]
                else None,
                "cpu_cores": self.cpu_info["count"],
                "system_memory_gb": self.memory_info["total_gb"],
            },
        }

        # 任务特定配置
        if normalized_task == "train":
            config["training"]["batch_size"] = self.recommend_batch_size(
                normalized_model_size
            )

        return config


class AutoTuner:
    """
    自动调优器

    自动寻找最佳配置

    使用方法:
        >>> tuner = AutoTuner()
        >>> optimal_batch = tuner.find_optimal_batch_size(model, dataloader)
    """

    def __init__(
        self,
        *,
        config: Any = None,
        profiler: HardwareProfiler | None = None,
        backend_runner: InferenceBackendBenchmark | Any = None,
    ):
        """初始化调优器"""
        self._config = config if config is not None else get_config_manager()
        self.profiler = (
            profiler
            if profiler is not None
            else HardwareProfiler(config=self._config)
        )
        self.backend_settings = BackendBenchmarkSettings.from_config(self._config)
        self._backend_runner = (
            backend_runner
            if backend_runner is not None
            else InferenceBackendBenchmark(self.backend_settings)
        )
        self.batch_search_settings = BatchSizeSearchSettings.from_config(self._config)
        self.config_generation_settings = OptimalConfigSettings.from_config(
            self._config
        )
        self._batch_searcher = BatchSizeSearcher(self.batch_search_settings)
        self.last_benchmark_details: Dict[str, Dict[str, Any]] = {}

    def find_optimal_batch_size(
        self,
        model: torch.nn.Module,
        sample_input: torch.Tensor,
        start_batch: int | None = None,
        max_batch: int | None = None,
    ) -> int:
        """查找最大可用批大小，并在结束后恢复模型的训练状态。"""
        logger.info("正在寻找最优batch size...")
        optimal = self._batch_searcher.find(
            model,
            sample_input,
            start_batch=start_batch,
            max_batch=max_batch,
        )
        logger.info(f"✅ 最优batch_size: {optimal}")
        return optimal

    def benchmark_backends(
        self,
        model_path: str,
        test_image: str,
        backends: List[str] = None,
        *,
        num_runs: int | None = None,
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
            backends = list(
                self.backend_settings.gpu_backends
                if self.profiler.gpu_info["available"]
                else self.backend_settings.cpu_backends
            )
        normalized_backends = normalize_backends(backends)

        results = {}
        self.last_benchmark_details = {}

        for backend in normalized_backends:
            try:
                logger.info(f"测试 {backend} 后端...")
                fps = self._benchmark_single_backend(
                    model_path,
                    test_image,
                    backend,
                    num_runs=num_runs,
                )
                results[backend] = fps
                logger.info(f"{backend}: {fps:.1f} FPS")
            except Exception as e:
                logger.warning(f"{backend} 测试失败: {e}")
                results[backend] = 0.0

        successful = {key: value for key, value in results.items() if value > 0}
        if successful:
            best_backend = max(successful, key=successful.get)
            logger.info(
                f"✅ 最快后端: {best_backend} ({successful[best_backend]:.1f} FPS)"
            )
        else:
            logger.warning("没有后端完成有效基准测试")

        return results

    def _benchmark_single_backend(
        self,
        model_path: str,
        test_image: str,
        backend: str,
        num_runs: int | None = None,
    ) -> float:
        """单个后端基准测试"""
        result = self._backend_runner.benchmark(
            model_path,
            test_image,
            backend,
            num_runs=num_runs,
        )
        self.last_benchmark_details[backend] = result.as_dict()
        return result.fps

    def generate_optimal_config(
        self,
        output_path: str | Path | None = None,
        model_size: str | None = None,
        task: str | None = None,
    ) -> Path:
        """生成并原子保存基于当前硬件的推荐配置。"""
        logger.info("生成自动优化配置...")

        settings = self.config_generation_settings
        resolved_model_size = settings.resolve_model_size(model_size)
        resolved_task = settings.resolve_task(task)
        config = self.profiler.recommend_config(
            model_size=resolved_model_size,
            task=resolved_task,
        )
        saved_path = write_yaml_atomic(
            config,
            settings.output_path if output_path is None else output_path,
            filesystem_retry_settings=load_filesystem_retry_settings(
                self._config
            ),
        )
        logger.info("✅ 配置已保存: %s", saved_path)

        if settings.print_summary:
            print("\n" + "=" * 60)
            print("自动优化配置摘要")
            print("=" * 60)
            print(f"批大小: {config['training'].get('batch_size', 'N/A')}")
            print(f"Workers: {config['training']['max_workers']}")
            print(
                "混合精度: "
                + (
                    "启用"
                    if config["training"]["mixed_precision"]["enabled"]
                    else "禁用"
                )
            )
            print(f"推理后端: {config['prediction']['backend']}")
            print(f"TensorRT精度: {config['prediction']['tensorrt']['precision']}")
            print("=" * 60)
        return saved_path


if __name__ == "__main__":
    # 示例使用
    tuner = AutoTuner()
    tuner.generate_optimal_config()
