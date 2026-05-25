#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试模型文件下载工具
自动下载测试所需的模型文件
"""
import os
import sys
from pathlib import Path
import urllib.request
import hashlib

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# YOLOv8n模型URL（官方预训练模型）
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt"
MODEL_NAME = "yolov8n.pt"
MODEL_SIZE_MB = 6.2  # 预期文件大小（MB）

# 模型文件校验和（SHA256）
MODEL_CHECKSUM = None  # 可选：添加校验和验证


def download_file(url: str, dest_path: str, chunk_size: int = 8192) -> bool:
    """
    下载文件
    
    Args:
        url: 文件URL
        dest_path: 目标路径
        chunk_size: 块大小
        
    Returns:
        是否成功
    """
    try:
        print(f"正在下载: {url}")
        print(f"保存到: {dest_path}")
        
        # 创建目录
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        # 下载文件
        urllib.request.urlretrieve(url, dest_path, reporthook=download_progress)
        print("\n下载完成！")
        
        # 验证文件大小
        file_size = os.path.getsize(dest_path) / (1024 * 1024)  # MB
        if file_size < 1:  # 小于1MB可能不完整
            print(f"警告: 文件大小异常 ({file_size:.2f}MB)")
            return False
        
        print(f"文件大小: {file_size:.2f}MB")
        return True
        
    except Exception as e:
        print(f"下载失败: {e}")
        return False


def download_progress(block_num, block_size, total_size):
    """下载进度回调"""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100, (downloaded * 100) / total_size)
        bar_length = 40
        filled_length = int(bar_length * downloaded // total_size)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)
        print(f'\r进度: [{bar}] {percent:.1f}%', end='', flush=True)
    else:
        print(f'\r已下载: {downloaded / (1024*1024):.2f}MB', end='', flush=True)


def verify_model_file(file_path: str) -> bool:
    """
    验证模型文件
    
    Args:
        file_path: 模型文件路径
        
    Returns:
        是否有效
    """
    if not os.path.exists(file_path):
        return False
    
    # 检查文件大小
    file_size = os.path.getsize(file_path)
    if file_size < 100 * 1024:  # 小于100KB
        return False
    
    # 尝试加载模型验证
    try:
        from ultralytics import YOLO
        model = YOLO(file_path)
        del model
        return True
    except Exception as e:
        print(f"模型文件验证失败: {e}")
        return False


def get_test_model_path() -> str:
    """
    获取测试模型路径
    
    Returns:
        模型文件路径
    """
    # 优先查找项目根目录
    possible_paths = [
        (Path(project_root) / MODEL_NAME),
        (Path(project_root) / "ultralytics-8.2.25", MODEL_NAME),
        (Path(project_root) / "test_assets", "fixtures", MODEL_NAME),
    ]
    
    for path in possible_paths:
        if os.path.exists(path) and verify_model_file(path):
            return path
    
    return None


def ensure_test_model() -> str:
    """
    确保测试模型文件存在
    
    Returns:
        模型文件路径，如果失败返回None
    """
    # 首先检查是否已存在
    model_path = get_test_model_path()
    if model_path:
        print(f"找到现有模型文件: {model_path}")
        return model_path
    
    # 下载到fixtures目录
    fixtures_dir = project_root / "test_assets" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = fixtures_dir / MODEL_NAME
    
    print("=" * 60)
    print("测试模型文件不存在，开始下载...")
    print("=" * 60)
    
    if download_file(MODEL_URL, str(model_path)):
        if verify_model_file(str(model_path)):
            print("✅ 模型文件下载并验证成功！")
            return str(model_path)
        else:
            print("❌ 模型文件验证失败")
            if os.path.exists(model_path):
                os.remove(model_path)
            return None
    else:
        print("❌ 模型文件下载失败")
        return None


if __name__ == "__main__":
    model_path = ensure_test_model()
    if model_path:
        print(f"\n✅ 测试模型文件已就绪: {model_path}")
        sys.exit(0)
    else:
        print("\n❌ 无法获取测试模型文件")
        sys.exit(1)
