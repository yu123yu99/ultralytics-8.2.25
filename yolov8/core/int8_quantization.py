"""
INT8量化支持
提供最快的推理速度，精度损失最小
"""

from typing import Optional, List, Dict, Any
from pathlib import Path
from importlib import import_module
import logging
import shutil
import numpy as np

from yolov8.core.int8_calibration import temporary_calibration_dataset_config
from yolov8.utils.inference_config import DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)


class INT8Quantizer:
    """
        INT8量化器

        使用方法:
    >>> quantizer = INT8Quantizer("yolov8/weights/yolov8n.pt")
            >>>
            >>> # 创建校准数据集
            >>> calibration_data = quantizer.create_calibration_dataset(
            >>>     "datasets/coco/images/val2017",
            >>>     num_samples=100
            >>> )
            >>>
            >>> # 导出INT8模型
            >>> quantizer.export_int8(
            >>>     output_path="yolov8n_int8.engine",
            >>>     calibration_data=calibration_data
            >>> )
    """

    def __init__(self, model_path: str):
        """
        初始化量化器

        Args:
            model_path: PyTorch模型路径
        """
        self.model_path = Path(model_path)
        self._check_dependencies()

    def _check_dependencies(self) -> bool:
        """检查依赖"""
        try:
            import tensorrt as trt

            logger.info(f"TensorRT版本: {trt.__version__}")
            return True
        except ImportError:
            logger.error("TensorRT未安装，无法使用INT8量化")
            return False

    def create_calibration_dataset(
        self, dataset_path: str, num_samples: int = 100, strategy: str = "random"
    ) -> List[str]:
        """
        创建校准数据集

        Args:
            dataset_path: 数据集目录路径
            num_samples: 校准样本数量（推荐100-1000）
            strategy: 采样策略 ('random', 'diverse')

        Returns:
            校准图像路径列表
        """
        if strategy not in {"random", "diverse"}:
            raise ValueError(f"未知的采样策略: {strategy}")
        if num_samples <= 0:
            logger.warning("校准样本数必须大于0")
            return []

        dataset_dir = Path(dataset_path)

        # 查找所有图像
        image_files = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            image_files.extend(dataset_dir.glob(ext))

        total_images = len(image_files)
        logger.info(f"找到{total_images}张图像")

        if total_images == 0:
            logger.warning("校准数据集为空")
            return []

        if total_images < num_samples:
            logger.warning(
                f"图像数量({total_images})少于请求的校准样本数({num_samples})"
            )
            num_samples = total_images

        # 采样策略
        if strategy == "random":
            # 随机采样
            import random

            calibration_images = random.sample(image_files, num_samples)
            logger.info(f"随机采样{num_samples}张图像")

        elif strategy == "diverse":
            # 多样性采样（简化版：均匀分布）
            step = max(1, total_images // num_samples)
            calibration_images = image_files[::step][:num_samples]
            logger.info(f"均匀采样{num_samples}张图像")

        return [str(img) for img in calibration_images]

    def export_int8(
        self,
        output_path: str,
        calibration_data: List[str],
        workspace_gb: int = 4,
        batch_size: int = 1,
        img_size: tuple = (640, 640),
    ) -> bool:
        """
        导出INT8 TensorRT引擎

        Args:
            output_path: 输出引擎路径
            calibration_data: 校准图像路径列表
            workspace_gb: 工作空间大小(GB)
            batch_size: 批大小
            img_size: 输入图像大小

        Returns:
            bool: 是否成功
        """
        try:
            from ultralytics import YOLO

            import_module("tensorrt")

            if len(calibration_data) < batch_size:
                logger.error(
                    "校准图像数量(%s)少于批大小(%s)",
                    len(calibration_data),
                    batch_size,
                )
                return False

            logger.info(f"开始INT8量化导出: {self.model_path} → {output_path}")
            logger.info(f"使用{len(calibration_data)}张图像进行校准")

            # 加载模型
            model = YOLO(str(self.model_path))

            # 导出为INT8 TensorRT
            # Ultralytics YOLO内置INT8支持
            with temporary_calibration_dataset_config(
                calibration_data, getattr(model, "names", None)
            ) as calibration_config:
                exported = model.export(
                    format="engine",
                    imgsz=img_size,
                    int8=True,
                    data=str(calibration_config),
                    batch=batch_size,
                    workspace=workspace_gb,
                    device=0,
                    verbose=True,
                )

            exported_path = Path(str(exported))
            if not exported_path.is_file():
                logger.error("INT8导出未生成有效文件: %s", exported_path)
                return False

            requested_path = Path(output_path)
            if exported_path.resolve() != requested_path.resolve():
                requested_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(exported_path, requested_path)
            artifact_path = requested_path

            if artifact_path.is_file():
                logger.info(f"✅ INT8模型导出成功: {artifact_path}")

                # 显示文件大小对比
                original_size = self.model_path.stat().st_size / 1024 / 1024
                int8_size = artifact_path.stat().st_size / 1024 / 1024
                logger.info(
                    f"模型大小: {original_size:.1f}MB → {int8_size:.1f}MB "
                    f"(减少{(1 - int8_size / original_size) * 100:.1f}%)"
                )
                return True

            logger.error("❌ INT8模型导出失败")
            return False

        except Exception as e:
            logger.error(f"INT8量化导出失败: {e}", exc_info=True)
            return False

    def benchmark_int8(
        self, engine_path: str, test_images: List[str], num_runs: int = 100
    ) -> Dict[str, Any]:
        """
        INT8模型性能基准测试

        Args:
            engine_path: INT8引擎路径
            test_images: 测试图像列表
            num_runs: 运行次数

        Returns:
            性能统计
        """
        try:
            from yolov8.core.tensorrt_support import TensorRTPredictor
            import time

            predictor = TensorRTPredictor(engine_path)

            # 预热
            for _ in range(10):
                predictor.predict(test_images[0])

            # 基准测试
            latencies = []
            for _ in range(num_runs):
                test_img = test_images[_ % len(test_images)]
                start = time.perf_counter()
                predictor.predict(test_img)
                latencies.append(time.perf_counter() - start)

            # 统计
            avg_latency = np.mean(latencies)
            min_latency = np.min(latencies)
            max_latency = np.max(latencies)
            std_latency = np.std(latencies)
            fps = 1.0 / avg_latency

            result = {
                "avg_latency_ms": avg_latency * 1000,
                "min_latency_ms": min_latency * 1000,
                "max_latency_ms": max_latency * 1000,
                "std_latency_ms": std_latency * 1000,
                "fps": fps,
                "throughput": fps * len(test_images),
            }

            logger.info(
                f"INT8性能: {fps:.1f} FPS, "
                f"延迟: {avg_latency * 1000:.2f}±{std_latency * 1000:.2f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"基准测试失败: {e}", exc_info=True)
            return {}


def auto_int8_export(
    model_path: str,
    dataset_path: str,
    output_path: Optional[str] = None,
    num_calibration_samples: int = 100,
) -> bool:
    """
    一键INT8导出（便捷函数）

    Args:
        model_path: 模型路径
        dataset_path: 数据集路径（用于校准）
        output_path: 输出路径（可选）
        num_calibration_samples: 校准样本数

    Returns:
        bool: 是否成功
    """
    # 自动生成输出路径
    if output_path is None:
        output_path = Path(model_path).with_suffix(".int8.engine")

    # 创建量化器
    quantizer = INT8Quantizer(model_path)

    # 创建校准数据
    calibration_data = quantizer.create_calibration_dataset(
        dataset_path=dataset_path,
        num_samples=num_calibration_samples,
        strategy="diverse",
    )

    # 导出
    return quantizer.export_int8(
        output_path=str(output_path), calibration_data=calibration_data
    )


if __name__ == "__main__":
    # 使用示例
    success = auto_int8_export(
        model_path=DEFAULT_MODEL_PATH,
        dataset_path="datasets/coco/images/val2017",
        num_calibration_samples=100,
    )

    if success:
        print("✅ INT8模型导出成功！")
