#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 Doctor - 系统诊断与自修复工具
用于检查环境依赖、硬件加速、文件权限等。
"""

import os
import sys
import platform
import subprocess
from pathlib import Path

def print_result(category, status, message, suggestion=None):
    symbol = "[PASS]" if status == "PASS" else ("[WARN]" if status == "WARN" else "[FAIL]")
    print(f"{symbol} [{category}] {message}")
    if suggestion:
        print(f"   💡 建议: {suggestion}")

def check_python():
    version = platform.python_version()
    major, minor = sys.version_info[:2]
    if major == 3 and minor >= 8:
        print_result("环境", "PASS", f"Python 版本: {version}")
    else:
        print_result("环境", "FAIL", f"Python 版本: {version}", "要求 Python 3.8 或以上。")

def check_pytorch():
    try:
        import torch
        print_result("核心", "PASS", f"PyTorch 版本: {torch.__version__}")
        
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            name = torch.cuda.get_device_name(0)
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print_result("硬件", "PASS", f"CUDA 可用 (设备: {name}, 总显存: {total_mem:.2f} GB)")
            
            # 检测显存使用情况
            used_mem = torch.cuda.memory_allocated(0) / 1e9
            if used_mem / total_mem > 0.9:
                print_result("硬件", "WARN", f"显存占用极高: {used_mem:.2f} GB", "建议关闭其他占用显存的程序。")
        else:
            print_result("硬件", "WARN", "CUDA 不可用 (将运行在 CPU 模式)", "如果已安装显卡，请检查 CUDA 驱动和显存。")
    except ImportError:
        print_result("核心", "FAIL", "未安装 PyTorch", "运行: pip install torch torchvision")

def check_opencv():
    try:
        import cv2
        print_result("核心", "PASS", f"OpenCV 版本: {cv2.__version__}")
    except ImportError:
        print_result("核心", "FAIL", "未安装 OpenCV", "运行: pip install opencv-python")

def check_dependencies():
    deps = {
        "PySide6": "GUI 框架",
        "requests": "网络通信 (VLM)",
        "pandas": "数据统计",
        "matplotlib": "绘图支持"
    }
    for pkg, desc in deps.items():
        try:
            __import__(pkg)
            print_result("依赖", "PASS", f"{pkg} 已安装 ({desc})")
        except ImportError:
            print_result("依赖", "WARN", f"{pkg} 未安装", f"建议运行: pip install {pkg}")

def check_network():
    import socket
    try:
        # 尝试连接 Google DNS 或知名地址以验证联网状态 (针对 VLM API)
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        print_result("网络", "PASS", "互联网连接正常 (VLM 后端可用)")
    except OSError:
        print_result("网络", "WARN", "互联网连接不可达", "如果您使用云端 VLM (如 Gemini/Claude)，请检查网络。")

def check_paths():
    # 动态导入以防路径未配置
    try:
        from yolov8.utils.path import get_path_helper
        from yolov8.utils.config import get_config_manager
        
        path_helper = get_path_helper(get_config_manager())
        dirs = {
            "模型": path_helper.get_model_dir(),
            "运行": path_helper.get_output_root(),
            "日志": path_helper.get_log_root(),
            "报告": path_helper.get_report_dir()
        }
        
        for name, path in dirs.items():
            if path.exists():
                if os.access(path, os.W_OK):
                    print_result("文件", "PASS", f"{name}目录权限正常: {path}")
                else:
                    print_result("文件", "FAIL", f"{name}目录不可写: {path}", f"请手动修改权限")
            else:
                print_result("文件", "WARN", f"{name}目录缺失: {path}", "系统将在运行时自动尝试创建。")
    except Exception as e:
        print_result("文件", "WARN", f"路径检查跳过: {e}")

def main():
    print("\n" + "="*50)
    print("      [Doctor] YOLOv8 诊断中心 (优化版)")
    print("="*50 + "\n")
    
    # 确保项目根目录在 sys.path 中
    project_root = Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    check_python()
    check_pytorch()
    check_dependencies()
    check_network()
    check_paths()
    
    print("\n" + "="*50)
    print("诊断完成！如有失败项，请参考建议进行修复。")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
