#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Jetson设备TensorRT配置助手
提供TensorRT安装检查、配置验证和安装指导
"""
import logging
import os
import sys
import subprocess
from typing import Optional, Dict, Tuple, List, Any
from pathlib import Path

from yolov8.utils.common.standardized_logger import get_logger


class JetsonTensorRTHelper:
    """Jetson设备TensorRT配置助手"""

    def __init__(self, logger=None):
        """
        初始化助手

        Args:
            logger: 日志记录器（可选，默认使用 StandardizedLogger）
        """
        logger = logger or get_logger(__name__)
        self._tensorrt_available = None
        self._tensorrt_version = None
        self._cuda_available = None
        self._cuda_version = None

        # ✅ 新增：Jetson助手统计
        self._total_checks = 0
        self._successful_checks = 0
        self._failed_checks = 0
        self._optimization_suggestions_count = 0

    def is_jetson_device(self) -> bool:
        """
        检查是否为Jetson设备

        Returns:
            是否为Jetson设备
        """
        # 方法1: 检查 /etc/nv_tegra_release 文件
        if os.path.exists("/etc/nv_tegra_release"):
            return True

        # 方法2: 检查环境变量
        if "TEGRA_ROOT" in os.environ or "JETSON_MODEL" in os.environ:
            return True

        # 方法3: 检查硬件信息
        try:
            with open("/proc/device-tree/model", "r") as f:
                model = f.read().strip()
                if "jetson" in model.lower() or "tegra" in model.lower():
                    return True
        except Exception as e:
            # 非Jetson设备或文件不存在，继续检测（预期行为）
            logger.debug(f"Jetson设备检测失败（预期行为）: {e}")

        return False

    def check_tensorrt_installation(self) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        检查TensorRT是否已安装

        Returns:
            (是否可用, 版本号, 错误信息)
        """
        if self._tensorrt_available is not None:
            return self._tensorrt_available, self._tensorrt_version, None

        self._total_checks += 1

        # 方法1: 尝试导入tensorrt模块
        try:
            import tensorrt as trt

            version = trt.__version__
            self._tensorrt_available = True
            self._tensorrt_version = version
            self._successful_checks += 1
            logger.info(f"✓ TensorRT已安装，版本: {version}")
            return True, version, None
        except ImportError:
            pass

        # 方法2: 检查系统包管理器（Jetson通常使用dpkg）
        try:
            result = subprocess.run(["dpkg", "-l"], capture_output=True, text=True, timeout=5)
            if "tensorrt" in result.stdout.lower():
                # 尝试提取版本号
                for line in result.stdout.split("\n"):
                    if "tensorrt" in line.lower() and "ii" in line:
                        parts = line.split()
                        if len(parts) >= 3:
                            version = parts[2]
                            self._tensorrt_available = True
                            self._tensorrt_version = version
                            self._successful_checks += 1
                            logger.info(f"✓ TensorRT已安装（系统包），版本: {version}")
                            return True, version, None
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            pass

        # 方法3: 检查TensorRT库路径
        tensorrt_paths = [
            "/usr/lib/aarch64-linux-gnu/libnvinfer.so",
            "/usr/local/lib/libnvinfer.so",
            "/usr/lib/x86_64-linux-gnu/libnvinfer.so",
        ]
        try:
            from yolov8.utils.common.env_config import get_config_manager
            cm = get_config_manager()
            if cm:
                configured_paths = cm.get("jetson.paths.tensorrt")
                if configured_paths:
                    tensorrt_paths = list(configured_paths)
        except Exception:
            pass

        for path in tensorrt_paths:
            if os.path.exists(path):
                self._tensorrt_available = True
                self._tensorrt_version = "未知（库文件存在）"
                self._successful_checks += 1
                logger.info(f"✓ 检测到TensorRT库文件: {path}")
                return True, self._tensorrt_version, None

        self._tensorrt_available = False
        self._failed_checks += 1
        logger.warning("⚠️  TensorRT未安装或不可用")
        return False, None, "TensorRT未安装"

    def check_cuda_installation(self) -> Tuple[bool, Optional[str]]:
        """
        检查CUDA是否已安装

        Returns:
            (是否可用, 版本号)
        """
        if self._cuda_available is not None:
            return self._cuda_available, self._cuda_version

        # 方法1: 检查PyTorch CUDA
        try:
            import torch

            if torch.cuda.is_available():
                cuda_version = torch.version.cuda
                self._cuda_available = True
                self._cuda_version = cuda_version
                logger.info(f"✓ CUDA可用（PyTorch），版本: {cuda_version}")
                return True, cuda_version
        except ImportError:
            pass

        # 方法2: 检查系统CUDA
        try:
            result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                for line in result.stdout.split("\n"):
                    if "release" in line.lower():
                        version = line.split("release")[1].split(",")[0].strip()
                        self._cuda_available = True
                        self._cuda_version = version
                        logger.info(f"✓ CUDA已安装（系统），版本: {version}")
                        return True, version
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            pass

        # 方法3: 检查CUDA路径
        cuda_paths = [
            "/usr/local/cuda",
            "/usr/local/cuda-11.0",
            "/usr/local/cuda-11.4",
            "/usr/local/cuda-12.0",
        ]
        try:
            from yolov8.utils.common.env_config import get_config_manager
            cm = get_config_manager()
            if cm:
                configured_paths = cm.get("jetson.paths.cuda")
                if configured_paths:
                    cuda_paths = list(configured_paths)
        except Exception:
            pass

        for path in cuda_paths:
            if os.path.exists(path):
                self._cuda_available = True
                self._cuda_version = "未知（路径存在）"
                logger.info(f"✓ 检测到CUDA路径: {path}")
                return True, self._cuda_version

        self._cuda_available = False
        logger.warning("⚠️  CUDA未安装或不可用")
        return False, None

    def get_installation_guide(self) -> Dict[str, List[str]]:
        """
        获取TensorRT安装指导

        Returns:
            安装指导字典
        """
        guide = {
            "jetson": [
                "Jetson设备TensorRT安装方法:",
                "",
                "方法1: 使用JetPack（推荐）",
                "  - TensorRT通常随JetPack一起安装",
                "  - 检查安装: dpkg -l | grep tensorrt",
                "  - 如果未安装，请重新刷写JetPack",
                "",
                "方法2: 手动安装TensorRT",
                "  - 从NVIDIA官网下载对应JetPack版本的TensorRT",
                "  - 下载地址: https://developer.nvidia.com/tensorrt",
                "  - 解压并安装:",
                "    sudo dpkg -i tensorrt*.deb",
                "    sudo apt-get install -f",
                "",
                "方法3: 使用pip安装（如果可用）",
                "  - pip install nvidia-tensorrt",
                "  - 注意: 需要匹配CUDA和cuDNN版本",
                "",
                "验证安装:",
                "  python -c 'import tensorrt; print(tensorrt.__version__)'",
            ],
            "gpu": [
                "GPU设备TensorRT安装方法:",
                "",
                "1. 从NVIDIA官网下载TensorRT",
                "   https://developer.nvidia.com/tensorrt",
                "",
                "2. 选择与CUDA版本匹配的TensorRT版本",
                "   - CUDA 11.x -> TensorRT 8.x",
                "   - CUDA 12.x -> TensorRT 8.6+",
                "",
                "3. 安装TensorRT:",
                "   tar -xzvf TensorRT-*.tar.gz",
                "   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT/lib",
                "   pip install TensorRT-*/python/tensorrt-*.whl",
                "",
                "4. 验证安装:",
                "   python -c 'import tensorrt; print(tensorrt.__version__)'",
            ],
        }

        return guide

    def get_optimization_recommendations(self) -> List[str]:
        """
        获取优化建议（增强版：新增功能）

        Returns:
            优化建议列表
        """
        recommendations = []
        self._optimization_suggestions_count += 1

        # 检查TensorRT
        trt_available, trt_version, _ = self.check_tensorrt_installation()
        if not trt_available:
            recommendations.append("安装TensorRT以获得最佳性能")
            recommendations.append("TensorRT可以显著提升推理速度（通常2-5倍）")

        # 检查CUDA
        cuda_available, cuda_version = self.check_cuda_installation()
        if not cuda_available:
            recommendations.append("确保CUDA正确安装和配置")

        # 检查Jetson型号
        if self.is_jetson_device():
            model = self._get_jetson_model()
            if model:
                if "nano" in model.lower():
                    recommendations.append("Jetson Nano建议使用INT8量化以减少内存使用")
                    recommendations.append("考虑降低输入图像分辨率以提高速度")
                elif "xavier" in model.lower():
                    recommendations.append("Jetson Xavier可以使用FP16或INT8量化")
                    recommendations.append("可以支持更大的批次大小")

        # 性能优化建议
        recommendations.extend(
            [
                "使用TensorRT引擎格式进行推理",
                "启用混合精度训练（FP16）",
                "优化批次大小以平衡速度和内存",
                "使用NVIDIA提供的性能分析工具（如Nsight Systems）",
            ]
        )

        return recommendations

    def _get_jetson_model(self) -> Optional[str]:
        """获取Jetson型号"""
        try:
            if os.path.exists("/proc/device-tree/model"):
                with open("/proc/device-tree/model", "r") as f:
                    return f.read().strip()
        except Exception as e:
            # 设备树文件读取失败，返回None（预期行为）
            logger.debug(f"设备树文件读取失败（预期行为）: {e}")
        return None

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取Jetson助手统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_checks": self._total_checks,
            "successful_checks": self._successful_checks,
            "failed_checks": self._failed_checks,
            "success_rate": self._successful_checks / self._total_checks if self._total_checks > 0 else 0.0,
            "optimization_suggestions_count": self._optimization_suggestions_count,
            "self.is_jetson_device": self.is_jetson_device(),
            "tensorrt_available": self._tensorrt_available,
            "tensorrt_version": self._tensorrt_version,
            "cuda_available": self._cuda_available,
            "cuda_version": self._cuda_version,
        }
        return stats

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_checks = 0
        self._successful_checks = 0
        self._failed_checks = 0
        self._optimization_suggestions_count = 0

    def cleanup(self):
        """清理资源（增强版：新增功能）"""
        # 重置缓存状态
        self._tensorrt_available = None
        self._tensorrt_version = None
        self._cuda_available = None
        self._cuda_version = None

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        self.cleanup()
        return False

    def validate_tensorrt_setup(self) -> Tuple[bool, List[str]]:
        """
        验证TensorRT配置是否完整

        Returns:
            (是否完整, 问题列表)
        """
        issues = []

        # 检查是否为Jetson设备
        if not self.is_jetson_device():
            return False, ["当前设备不是Jetson设备"]

        # 检查TensorRT
        tensorrt_available, tensorrt_version, error = self.check_tensorrt_installation()
        if not tensorrt_available:
            issues.append(f"TensorRT未安装: {error}")
            issues.append("请参考安装指导安装TensorRT")

        # 检查CUDA
        cuda_available, cuda_version = self.check_cuda_installation()
        if not cuda_available:
            issues.append("CUDA未安装或不可用")
            issues.append("TensorRT需要CUDA支持")

        # 检查版本兼容性
        if tensorrt_available and cuda_available:
            # 基本兼容性检查（可以根据实际情况扩展）
            logger.info("✓ TensorRT和CUDA配置检查通过")

        return len(issues) == 0, issues

    def print_installation_guide(self, device_type: str = "jetson"):
        """
        打印安装指导

        Args:
            device_type: 设备类型 ('jetson' 或 'gpu')
        """
        guide = self.get_installation_guide()
        if device_type in guide:
            # ✅ 保留print()用于直接输出给用户，同时使用logger记录
            print("=" * 60)
            print("TensorRT安装指导")
            print("=" * 60)
            logger.info("=" * 60)
            logger.info("TensorRT安装指导")
            logger.info("=" * 60)
            for line in guide[device_type]:
                print(line)
                logger.info(line)
            print("=" * 60)
            logger.info("=" * 60)
        else:
            logger.warning(f"未知设备类型: jetson")


def check_jetson_tensorrt_setup(logger: Optional[logging.Logger] = None) -> Tuple[bool, List[str]]:
    """
    便捷函数：检查Jetson设备TensorRT配置
    """
    helper = JetsonTensorRTHelper(logger)
    return helper.validate_tensorrt_setup()


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    from yolov8.utils.common.standardized_logger import get_logger

    logger = get_logger(__name__)
    helper = JetsonTensorRTHelper(logger)

    print("=" * 60)
    print("Jetson TensorRT配置检查")
    print("=" * 60)

    is_jetson = helper.is_jetson_device()
    print(f"是否为Jetson设备: {is_jetson}")

    if is_jetson:
        tensorrt_ok, version, error = helper.check_tensorrt_installation()
        print(f"TensorRT状态: {'✓ 已安装' if tensorrt_ok else '✗ 未安装'}")
        if version:
            print(f"TensorRT版本: {version}")

        cuda_ok, cuda_version = helper.check_cuda_installation()
        print(f"CUDA状态: {'✓ 已安装' if cuda_ok else '✗ 未安装'}")
        if cuda_version:
            print(f"CUDA版本: {cuda_version}")

        is_valid, issues = helper.validate_tensorrt_setup()
        print(f"\n配置完整性: {'✓ 完整' if is_valid else '✗ 不完整'}")
        if issues:
            print("\n问题列表:")
            for issue in issues:
                print(f"  - {issue}")
            print("\n安装指导:")
            helper.print_installation_guide("jetson")
    else:
        print("当前设备不是Jetson设备")
