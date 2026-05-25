#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查所有依赖版本并生成报告
"""
import sys
import os
from pathlib import Path

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def get_installed_version(package_name):
    """获取已安装包的版本"""
    try:
        import importlib

        module = importlib.import_module(package_name.replace("-", "_"))
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return "not installed"


def check_requirements():
    """检查 requirements.txt 中的版本要求"""
    requirements_file = Path("yolov8/requirements.txt")
    if not requirements_file.exists():
        return {}

    requirements = {}
    with open(requirements_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                if ">=" in line:
                    parts = line.split(">=")
                    pkg = parts[0].strip()
                    version = parts[1].split("#")[0].strip()
                    requirements[pkg] = f">={version}"
                elif "==" in line:
                    parts = line.split("==")
                    pkg = parts[0].strip()
                    version = parts[1].split("#")[0].strip()
                    requirements[pkg] = f"=={version}"
                elif ">" in line:
                    parts = line.split(">")
                    pkg = parts[0].strip()
                    version = parts[1].split("#")[0].strip()
                    requirements[pkg] = f">{version}"
                elif "<" in line:
                    parts = line.split("<")
                    pkg = parts[0].strip()
                    version = parts[1].split("#")[0].strip()
                    requirements[pkg] = f"<{version}"
                else:
                    requirements[line] = "any"

    return requirements


def main():
    print("=" * 80)
    print("依赖版本检查报告")
    print("=" * 80)

    # 主要依赖包
    key_packages = {
        "torch": "torch",
        "torchvision": "torchvision",
        "torchaudio": "torchaudio",
        "ultralytics": "ultralytics",
        "opencv-python": "cv2",
        "numpy": "numpy",
        "pyyaml": "yaml",
        "Pillow": "PIL",
        "PySide6": "PySide6",
        "psutil": "psutil",
        "tensorboard": "tensorboard",
        "tqdm": "tqdm",
        "scikit-optimize": "skopt",
        "matplotlib": "matplotlib",
        "colorlog": "colorlog",
    }

    # 读取 requirements.txt
    requirements = check_requirements()

    print("\n主要依赖包版本:")
    print("-" * 80)
    print(f"{'包名':<25} {'requirements.txt要求':<25} {'已安装版本':<25} {'状态'}")
    print("-" * 80)

    issues = []

    for req_name, import_name in key_packages.items():
        installed = get_installed_version(import_name)
        required = requirements.get(req_name, "not specified")

        # 检查状态
        if installed == "not installed":
            status = "[ERROR] 未安装"
            issues.append(f"{req_name}: 未安装但 requirements.txt 要求 {required}")
        elif installed == "unknown":
            status = "[WARNING] 版本未知"
        elif required == "not specified":
            status = "[OK]"
        else:
            # 简单版本比较（只检查 >=）
            if required.startswith(">="):
                min_version = required[2:].strip()
                try:
                    from packaging import version

                    if version.parse(installed) >= version.parse(min_version):
                        status = "[OK]"
                    else:
                        status = "[ERROR] 版本过低"
                        issues.append(f"{req_name}: 要求 {required}，但安装的是 {installed}")
                except Exception:
                    status = "[OK] (无法比较)"
            else:
                status = "[OK]"

        print(f"{req_name:<25} {required:<25} {installed:<25} {status}")

    # 检查 PyTorch 相关
    print("\n" + "=" * 80)
    print("PyTorch 详细信息:")
    print("-" * 80)

    try:
        import torch

        print(f"PyTorch 版本: {torch.__version__}")
        print(f"CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    except ImportError:
        print("[ERROR] PyTorch 未安装")
        issues.append("PyTorch 未安装")

    # 检查代码中的版本要求
    print("\n" + "=" * 80)
    print("代码中的版本要求检查:")
    print("-" * 80)

    code_issues = []

    # 检查 auto_setup.py
    auto_setup_file = Path("yolov8/utils/auto_setup.py")
    if auto_setup_file.exists():
        with open(auto_setup_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "torch>=1.13.0" in content:
                code_issues.append("yolov8/utils/auto_setup.py 中硬编码了 torch>=1.13.0")
                print("[WARNING] yolov8/utils/auto_setup.py 中发现硬编码版本: torch>=1.13.0")

    # 检查 compatibility_shim.py
    compat_file = Path("yolov8/utils/compatibility_shim.py")
    if compat_file.exists():
        with open(compat_file, "r", encoding="utf-8") as f:
            content = f.read()
            if "torch.__version__" in content:
                print("[INFO] yolov8/utils/compatibility_shim.py 中有版本检查（动态检查，无需修改）")

    # 总结
    print("\n" + "=" * 80)
    print("问题总结:")
    print("-" * 80)

    if not issues and not code_issues:
        print("[OK] 未发现依赖版本问题")
    else:
        if issues:
            print("\n依赖安装问题:")
            for issue in issues:
                print(f"  - {issue}")
        if code_issues:
            print("\n代码中的版本要求问题:")
            for issue in code_issues:
                print(f"  - {issue}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
