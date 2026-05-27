#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
依赖检查工具 - P1 高优先级问题修复
检查项目依赖是否正确安装和版本兼容
"""
import sys
import importlib
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

class DependencyChecker:
    """依赖检查器"""
    
    def __init__(self):
        self.results = {
            'critical': [],  # 严重问题
            'warnings': [],  # 警告
            'info': [],      # 信息
        }
        
    def check_python_version(self) -> bool:
        """检查 Python 版本"""
        required_version = (3, 8)
        current_version = sys.version_info[:2]
        
        if current_version < required_version:
            self.results['critical'].append(
                f"❌ Python 版本过低: {current_version} < {required_version}"
            )
            return False
        else:
            self.results['info'].append(
                f"✅ Python 版本: {'.'.join(map(str, current_version))}"
            )
            return True
    
    def check_package(self, package_name: str, min_version: Optional[str] = None) -> bool:
        """检查单个包"""
        try:
            module = importlib.import_module(package_name)
            version = getattr(module, '__version__', 'unknown')
            
            if min_version and version != 'unknown':
                # 简单版本比较（仅适用于主版本号）
                current_major = int(version.split('.')[0])
                required_major = int(min_version.split('.')[0])
                
                if current_major < required_major:
                    self.results['warnings'].append(
                        f"⚠️  {package_name} 版本可能过低: {version} < {min_version}"
                    )
                    return False
            
            self.results['info'].append(
                f"✅ {package_name}: {version}"
            )
            return True
            
        except ImportError:
            self.results['critical'].append(
                f"❌ 缺少必需包: {package_name}"
            )
            return False
    
    def check_ultralytics(self) -> bool:
        """检查 ultralytics 包"""
        try:
            import ultralytics
            version = ultralytics.__version__
            
            # 检查关键模块
            critical_modules = [
                'ultralytics.nn.modules',
                'ultralytics.utils',
                'ultralytics.data',
                'ultralytics.models',
            ]
            
            missing_modules = []
            for module_name in critical_modules:
                try:
                    importlib.import_module(module_name)
                except ImportError:
                    missing_modules.append(module_name)
            
            if missing_modules:
                self.results['critical'].append(
                    f"❌ ultralytics 缺少关键模块: {', '.join(missing_modules)}"
                )
                return False
            
            self.results['info'].append(
                f"✅ ultralytics: {version} (所有关键模块已加载)"
            )
            return True
            
        except ImportError:
            self.results['critical'].append(
                "❌ ultralytics 包未安装 - 这是项目运行的关键依赖！"
            )
            return False
    
    def check_pytorch(self) -> bool:
        """检查 PyTorch 和 CUDA"""
        try:
            import torch
            version = torch.__version__
            cuda_available = torch.cuda.is_available()
            
            self.results['info'].append(f"✅ PyTorch: {version}")
            
            if cuda_available:
                cuda_version = torch.version.cuda
                device_count = torch.cuda.device_count()
                device_name = torch.cuda.get_device_name(0) if device_count > 0 else "N/A"
                
                self.results['info'].append(
                    f"✅ CUDA: {cuda_version} ({device_count} 设备, {device_name})"
                )
            else:
                self.results['warnings'].append(
                    "⚠️  CUDA 不可用 - 训练将使用 CPU（速度较慢）"
                )
            
            return True
            
        except ImportError:
            self.results['critical'].append("❌ PyTorch 未安装")
            return False
    
    def check_gui_dependencies(self) -> bool:
        """检查 GUI 依赖"""
        gui_packages = {
            'PyQt6': '6.4.0',
            'PyQt6.QtWidgets': None,
            'PyQt6.QtCore': None,
            'PyQt6.QtGui': None,
        }
        
        all_ok = True
        for package, min_ver in gui_packages.items():
            if not self.check_package(package, min_ver):
                all_ok = False
        
        return all_ok
    
    def check_all_dependencies(self) -> Dict[str, List[str]]:
        """检查所有依赖"""
        print("="*60)
        print("YOLOv8 项目依赖检查")
        print("="*60)
        print()
        
        # 核心依赖
        print("1. 检查 Python 版本...")
        self.check_python_version()
        
        print("2. 检查 ultralytics 基础包...")
        self.check_ultralytics()
        
        print("3. 检查 PyTorch...")
        self.check_pytorch()
        
        print("4. 检查其他核心包...")
        # 包名映射：{pip包名: 导入名}
        package_mapping = {
            'numpy': 'numpy',
            'opencv-python': 'cv2',  # pip install opencv-python, import cv2
            'Pillow': 'PIL',         # pip install Pillow, import PIL
            'pyyaml': 'yaml',        # pip install pyyaml, import yaml
            'tqdm': 'tqdm',
            'matplotlib': 'matplotlib',
            'seaborn': 'seaborn',
            'pandas': 'pandas',
        }
        
        for pip_name, import_name in package_mapping.items():
            self.check_package(import_name, None)
        
        print("5. 检查 GUI 依赖...")
        self.check_gui_dependencies()
        
        print()
        print("="*60)
        print("检查结果汇总")
        print("="*60)
        
        return self.results
    
    def print_results(self):
        """打印结果"""
        # 严重问题
        if self.results['critical']:
            print("\n🔴 严重问题（必须解决）:")
            for msg in self.results['critical']:
                print(f"   {msg}")
        
        # 警告
        if self.results['warnings']:
            print("\n🟡 警告（建议处理）:")
            for msg in self.results['warnings']:
                print(f"   {msg}")
        
        # 信息
        if self.results['info']:
            print("\n✅ 正常项:")
            for msg in self.results['info']:
                print(f"   {msg}")
        
        # 总结
        print()
        print("="*60)
        has_critical = len(self.results['critical']) > 0
        has_warnings = len(self.results['warnings']) > 0
        
        if has_critical:
            print("❌ 状态: 依赖检查失败 - 存在严重问题")
            print("   请安装缺少的包后再运行项目")
            return False
        elif has_warnings:
            print("⚠️  状态: 依赖基本满足，但存在警告")
            print("   可以运行，但建议处理警告项")
            return True
        else:
            print("✅ 状态: 所有依赖检查通过")
            return True
    
    def generate_install_commands(self):
        """生成安装命令"""
        if not self.results['critical']:
            return
        
        print("\n" + "="*60)
        print("建议的安装命令")
        print("="*60)
        
        missing_packages = []
        for msg in self.results['critical']:
            if '缺少必需包:' in msg:
                package = msg.split(':')[1].strip()
                missing_packages.append(package)
        
        if missing_packages:
            print(f"\npip install {' '.join(missing_packages)}")
        
        # 检查 ultralytics
        if any('ultralytics' in msg for msg in self.results['critical']):
            print("\n# 安装 ultralytics 基础包")
            print("pip install ultralytics==8.4.19")

def main():
    """主函数"""
    checker = DependencyChecker()
    checker.check_all_dependencies()
    success = checker.print_results()
    checker.generate_install_commands()
    
    print()
    print("="*60)
    
    sys.exit(0 if success else 1)

if __name__ == '__main__':
    main()
