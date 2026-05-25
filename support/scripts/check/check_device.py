#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查当前训练使用的设备（GPU/CPU）
"""
import sys
import os

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def check_device():
    """检查当前可用的设备"""
    print("=" * 60)
    print("设备检测报告")
    print("=" * 60)

    # 1. 检查 PyTorch 和 CUDA
    try:
        import torch

        print(f"\n[OK] PyTorch 版本: {torch.__version__}")

        # CUDA 可用性
        cuda_available = torch.cuda.is_available()
        print(f"[OK] CUDA 可用: {cuda_available}")

        if cuda_available:
            device_count = torch.cuda.device_count()
            print(f"[OK] GPU 数量: {device_count}")

            for i in range(device_count):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
                print(f"  - GPU {i}: {gpu_name} ({gpu_memory:.2f} GB)")

            # 当前设备
            current_device = torch.cuda.current_device()
            print(f"\n[OK] 当前使用的 GPU: {current_device} ({torch.cuda.get_device_name(current_device)})")

            # 测试在GPU上创建张量
            try:
                test_tensor = torch.zeros(1).cuda()
                print(f"[OK] GPU 测试: 成功在 GPU 上创建张量")
                del test_tensor
            except Exception as e:
                print(f"[ERROR] GPU 测试失败: {e}")
        else:
            print("\n[WARNING] CUDA 不可用，将使用 CPU")
            print("  可能的原因：")
            print("  1. 未安装 CUDA 版本的 PyTorch")
            print("  2. 系统没有 NVIDIA GPU")
            print("  3. CUDA 驱动未正确安装")

    except ImportError:
        print("\n[ERROR] PyTorch 未安装")
        return

    # 2. 检查配置文件中的设备设置
    print("\n" + "=" * 60)
    print("配置文件设备设置")
    print("=" * 60)

    try:
        from yolov8.utils.config import ConfigManager

        config = ConfigManager("config.yaml")
        device_config = config.get("training.device", default="auto")
        print(f"[OK] 配置的设备设置: {device_config}")

        if device_config == "auto" or device_config == "Auto":
            print("  -> 自动检测模式")
            if cuda_available:
                print("  -> 检测结果: 将使用 GPU (device=0)")
            else:
                print("  -> 检测结果: 将使用 CPU")
        elif isinstance(device_config, int) or (isinstance(device_config, str) and str(device_config).isdigit()):
            print(f"  -> 指定使用 GPU (device={device_config})")
            if not cuda_available:
                print("  [WARNING] 警告: 配置指定了GPU，但CUDA不可用，将回退到CPU")
        elif device_config == "cpu":
            print("  -> 强制使用 CPU")
        else:
            print(f"  -> 设备设置: {device_config}")

    except Exception as e:
        print(f"[ERROR] 读取配置失败: {e}")

    # 3. 模拟训练时的设备选择逻辑
    print("\n" + "=" * 60)
    print("训练时将使用的设备")
    print("=" * 60)

    try:
        from yolov8.core.trainer_utils import setup_distributed, get_config_value
        from yolov8.utils.standardized_logger import get_logger

        logger = get_logger(__name__)
        config = ConfigManager("config.yaml")

        distributed, device = setup_distributed(config, logger)

        if distributed:
            print(f"[OK] 分布式训练: 是")
            print(f"[OK] 使用设备: {device}")
        else:
            if device == "cpu":
                print(f"[OK] 使用设备: CPU")
            elif isinstance(device, int):
                if cuda_available:
                    gpu_name = torch.cuda.get_device_name(device)
                    print(f"[OK] 使用设备: GPU {device} ({gpu_name})")
                else:
                    print(f"[OK] 使用设备: CPU (GPU不可用，已回退)")
            else:
                print(f"[OK] 使用设备: {device}")

    except Exception as e:
        print(f"[ERROR] 设备检测失败: {e}")
        import traceback

        traceback.print_exc()

    # 4. 性能建议
    print("\n" + "=" * 60)
    print("性能建议")
    print("=" * 60)

    if cuda_available:
        print("[OK] 检测到 GPU，训练将使用 GPU 加速")
        print("  建议：")
        print("  - 可以增加 batch_size 以提高训练速度")
        print("  - 可以启用混合精度训练 (AMP) 以节省显存")
    else:
        print("[WARNING] 未检测到 GPU，训练将使用 CPU")
        print("  建议：")
        print("  - CPU 训练速度较慢，建议使用 GPU")
        print("  - 如果系统有 GPU，请检查：")
        print("    1. 是否安装了 CUDA 版本的 PyTorch")
        print("    2. CUDA 驱动是否正确安装")
        print("    3. 运行: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    check_device()
