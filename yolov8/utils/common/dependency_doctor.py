#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境诊断与依赖医生 (Dependency Doctor)
负责检测加速驱动(CUDA, TensorRT, OpenVINO)的完整性并提供自愈方案。
"""

import os
import sys
import shlex
import subprocess
import importlib.util
import ctypes
import logging
from typing import Dict, List
import torch

logger = logging.getLogger(__name__)


class DependencyDoctor:
    """视觉中枢依赖诊断专家"""

    def __init__(self):
        self.report = []
        self.needs_repair = False
        # 🔴 新增：容器环境感知
        self.is_in_container = self._detect_container()

    def _detect_container(self) -> bool:
        """识别是否在容器环境下运行"""
        # 方法 1：检查 .dockerenv
        if os.path.exists('/.dockerenv'):
            return True
        # 方法 2：检查 cgroup
        try:
            with open('/proc/1/cgroup', 'rt') as f:
                return 'docker' in f.read() or 'kubepods' in f.read()
        except Exception as exc:
            logger.debug("[DependencyDoctor] container detection via cgroup skipped: %s", exc, exc_info=True)
        return False

    def check_core(self):
        """核心运行库诊断"""
        # 1. CUDA 基础
        cuda_ok = torch.cuda.is_available()
        status = "✅ 正常" if cuda_ok else "❌ 缺失 (仅能运行 CPU 模式)"
        self.report.append(f"CUDA Runtime: {status}")
        if cuda_ok:
            self.report.append(f"  - Device: {torch.cuda.get_device_name(0)}")
            self.report.append(f"  - VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def check_boosters(self):
        """加速套件诊断"""
        # 2. TensorRT
        trt_spec = importlib.util.find_spec("tensorrt")
        if trt_spec:
            import tensorrt as trt

            self.report.append(f"TensorRT Engine: ✅ 已安装 (v{trt.__version__})")
        else:
            self.report.append("TensorRT Engine: ❌ 未检测到 (无法执行 GPU 极致加速)")
            self.needs_repair = True

        # 3. OpenVINO
        ov_spec = importlib.util.find_spec("openvino")
        if ov_spec:
            import openvino as ov

            self.report.append(f"OpenVINO Core: ✅ 已安装 (v{ov.__version__})")
        else:
            self.report.append("OpenVINO Core: ❌ 未检测到 (无法执行 Intel 硬件加速)")
            self.needs_repair = True

    def check_booster_runtime(self) -> Dict[str, bool]:
        """🔴 增强：物理探测推理后端运行时 (DLL/SO)"""
        results = {"tensorrt": False, "openvino": False}
        
        # 探测 TensorRT (Windows 示例：nvinfer.dll)
        try:
            if os.name == 'nt':
                ctypes.windll.kernel32.LoadLibraryW("nvinfer.dll")
                results["tensorrt"] = True
            else:
                import ctypes.util
                if ctypes.util.find_library("nvinfer"):
                    results["tensorrt"] = True
        except Exception as exc:
            logger.debug("[DependencyDoctor] TensorRT runtime probe failed: %s", exc, exc_info=True)
        # 探测 OpenVINO
        try:
            import openvino.runtime as ov
            ov.Core()
            results["openvino"] = True
        except ImportError as exc:
            logger.debug("[DependencyDoctor] OpenVINO runtime import unavailable: %s", exc)
        except Exception as exc:
            logger.debug("[DependencyDoctor] OpenVINO runtime probe failed: %s", exc, exc_info=True)
            
        return results

    def get_repair_commands(self) -> List[str]:
        """生成一键修复指令"""
        cmds = []
        if not importlib.util.find_spec("tensorrt") and torch.cuda.is_available():
            cmds.append("pip install nvidia-tensorrt")
        if not importlib.util.find_spec("openvino"):
            cmds.append("pip install openvino>=2024.0.0")
        if not importlib.util.find_spec("ultralytics"):
            cmds.append("pip install ultralytics")
        return cmds

    @staticmethod
    def _build_python_module_command(module_command: str) -> List[str]:
        return [sys.executable, "-m", *shlex.split(module_command)]

    def auto_fix_pipeline(self, silent=True):
        """执行自动修复流水线 (🔴 极致体验：静默修复)"""
        cmds = self.get_repair_commands()
        if not cmds:
            return True, "环境已是最佳状态"
        
        success_count = 0
        total = len(cmds)
        for cmd in cmds:
            try:
                # 仅修复非破坏性依赖
                if "tensorrt" in cmd or "openvino" in cmd:
                    subprocess.check_call(
                        self._build_python_module_command(cmd),
                        stdout=subprocess.DEVNULL if silent else None,
                    )
                    success_count += 1
            except Exception:
                logger.debug("[DependencyDoctor] auto repair command failed: %s", cmd, exc_info=True)
                continue
        
        return success_count == total, f"已自动修复 {success_count}/{total} 个环境组件"

    def check_runtime_libraries(self):
        """🔴 探测底层 C++ 运行时 (DLL/SO)"""
        import ctypes
        libs = {
            "nt": ["msvcp140.dll", "vcruntime140.dll", "nvinfer.dll"],
            "posix": ["libstdc++.so.6", "libnvonnxparser.so"]
        }
        
        target_libs = libs.get(os.name, [])
        for lib in target_libs:
            try:
                if os.name == 'nt':
                    handle = ctypes.windll.kernel32.GetModuleHandleW(lib)
                    if not handle:
                        ctypes.WinDLL(lib) # 尝试加载
                self.report.append(f"Runtime Lib: {lib} [✅ FOUND]")
            except Exception:
                self.report.append(f"Runtime Lib: {lib} [❌ MISSING or INCOMPATIBLE]")

    def check_python_version(self):
        """检查 Python 版本"""
        self.report.append(f"Python Version: {sys.version.split(' ')[0]}")

    def check_all(self):
        """执行全项环境检查"""
        self.report = ["=== YOLOSHOW 工业级运行环境诊断报告 ==="]
        # 🔴 容器环境特殊标识
        if self.is_in_container:
            self.report.append("Runtime Environment: 🐳 Docker Container")
            
        try:
            self.check_core()
            self.check_boosters()
            # 🔴 新增：底层 C++ 运行时探测
            self.check_runtime_libraries()
            self.check_python_version()
        except Exception as e:
            self.report.append(f"🚑 诊断过程中发生异常: {e}")

        return "\n".join(self.report)


if __name__ == "__main__":
    doctor = DependencyDoctor()
    print(doctor.check_all())
    if doctor.needs_repair:
        print("\n🔧 修复建议:")
        for cmd in doctor.get_repair_commands():
            print(f"  > {cmd}")
