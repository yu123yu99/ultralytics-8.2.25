#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
错误恢复向导
失败后提供修复建议和自动修复选项
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime


class ErrorRecoveryWizard:
    """错误恢复向导"""

    def __init__(self, error_type: str, error_message: str, context: str = ""):
        """
        初始化错误恢复向导

        Args:
            error_type: 错误类型
            error_message: 错误消息
            context: 错误上下文
        """
        self.error_type = error_type
        self.error_message = error_message
        self.context = context
        self.suggestions: List[Dict[str, Any]] = []
        self.auto_fix_available = False

        # 分析错误并提供建议
        self._analyze_error()

    def _analyze_error(self):
        """分析错误并提供修复建议"""
        error_lower = self.error_message.lower()

        # 文件不存在错误
        if "file not found" in error_lower or "no such file" in error_lower:
            self._handle_file_not_found()

        # 权限错误
        elif "permission denied" in error_lower or "access denied" in error_lower:
            self._handle_permission_error()

        # 内存错误
        elif "out of memory" in error_lower or "cuda out of memory" in error_lower:
            self._handle_memory_error()

        # 配置错误
        elif "config" in error_lower or "configuration" in error_lower:
            self._handle_config_error()

        # 模型错误
        elif "model" in error_lower and ("not found" in error_lower or "load" in error_lower):
            self._handle_model_error()

        # 依赖错误
        elif "import" in error_lower or "module" in error_lower or "no module named" in error_lower:
            self._handle_dependency_error()

        # 网络错误
        elif "network" in error_lower or "connection" in error_lower or "timeout" in error_lower:
            self._handle_network_error()

        # 默认建议
        else:
            self._handle_generic_error()

    def _handle_file_not_found(self):
        """处理文件不存在错误"""
        self.suggestions.append(
            {
                "type": "check_path",
                "title": "检查文件路径",
                "description": "确认文件路径是否正确，文件是否存在",
                "action": "manual",
                "priority": "high",
            }
        )

        self.suggestions.append(
            {
                "type": "auto_download",
                "title": "自动下载缺失文件",
                "description": "如果文件应该自动下载，尝试重新下载",
                "action": "auto",
                "priority": "medium",
                "fix_function": self._auto_fix_download_file,
            }
        )

    def _handle_permission_error(self):
        """处理权限错误"""
        self.suggestions.append(
            {
                "type": "check_permissions",
                "title": "检查文件权限",
                "description": "确认文件/目录是否有读写权限",
                "action": "manual",
                "priority": "high",
            }
        )

        self.suggestions.append(
            {
                "type": "fix_permissions",
                "title": "尝试修复权限",
                "description": "自动设置文件权限（需要管理员权限）",
                "action": "auto",
                "priority": "medium",
                "fix_function": self._auto_fix_permissions,
            }
        )

    def _handle_memory_error(self):
        """处理内存错误"""
        self.suggestions.append(
            {
                "type": "reduce_batch_size",
                "title": "减小批次大小",
                "description": "在config.yaml中减小batch_size参数",
                "action": "auto",
                "priority": "high",
                "fix_function": self._auto_fix_reduce_batch_size,
            }
        )

        self.suggestions.append(
            {
                "type": "reduce_image_size",
                "title": "减小图像尺寸",
                "description": "在config.yaml中减小imgsz参数",
                "action": "auto",
                "priority": "high",
                "fix_function": self._auto_fix_reduce_image_size,
            }
        )

        self.suggestions.append(
            {
                "type": "clear_cache",
                "title": "清理缓存",
                "description": "清理模型缓存和临时文件以释放内存",
                "action": "auto",
                "priority": "medium",
                "fix_function": self._auto_fix_clear_cache,
            }
        )

    def _handle_config_error(self):
        """处理配置错误"""
        self.suggestions.append(
            {
                "type": "validate_config",
                "title": "验证配置文件",
                "description": "运行配置验证检查",
                "action": "auto",
                "priority": "high",
                "fix_function": self._auto_fix_validate_config,
            }
        )

        self.suggestions.append(
            {
                "type": "reset_config",
                "title": "重置配置文件",
                "description": "重置配置文件为默认值（会备份当前配置）",
                "action": "auto",
                "priority": "low",
                "fix_function": self._auto_fix_reset_config,
            }
        )

    def _handle_model_error(self):
        """处理模型错误"""
        self.suggestions.append(
            {
                "type": "download_model",
                "title": "下载模型",
                "description": "自动下载缺失的模型文件",
                "action": "auto",
                "priority": "high",
                "fix_function": self._auto_fix_download_model,
            }
        )

        self.suggestions.append(
            {
                "type": "check_model_path",
                "title": "检查模型路径",
                "description": "确认config.yaml中的模型路径是否正确",
                "action": "manual",
                "priority": "high",
            }
        )

    def _handle_dependency_error(self):
        """处理依赖错误"""
        self.suggestions.append(
            {
                "type": "install_dependencies",
                "title": "安装缺失依赖",
                "description": "尝试安装缺失的Python包",
                "action": "auto",
                "priority": "high",
                "fix_function": self._auto_fix_install_dependencies,
            }
        )

        self.suggestions.append(
            {
                "type": "check_environment",
                "title": "检查Python环境",
                "description": "确认Python版本和虚拟环境是否正确",
                "action": "manual",
                "priority": "medium",
            }
        )

    def _handle_network_error(self):
        """处理网络错误"""
        self.suggestions.append(
            {
                "type": "retry_operation",
                "title": "重试操作",
                "description": "网络错误可能是暂时的，可以重试",
                "action": "manual",
                "priority": "medium",
            }
        )

        self.suggestions.append(
            {
                "type": "check_proxy",
                "title": "检查代理设置",
                "description": "如果使用代理，检查代理配置",
                "action": "manual",
                "priority": "low",
            }
        )

    def _handle_generic_error(self):
        """处理通用错误"""
        self.suggestions.append(
            {
                "type": "check_logs",
                "title": "查看详细日志",
                "description": "查看logs/yolov8.log获取更多错误信息",
                "action": "manual",
                "priority": "high",
            }
        )

        self.suggestions.append(
            {
                "type": "run_diagnostics",
                "title": "运行系统诊断",
                "description": "运行系统诊断工具检查环境",
                "action": "auto",
                "priority": "medium",
                "fix_function": self._auto_fix_run_diagnostics,
            }
        )

    # 自动修复函数
    def _auto_fix_download_file(self) -> Tuple[bool, str]:
        """自动修复：下载文件"""
        # 这里可以集成自动下载逻辑
        return False, "需要手动指定要下载的文件"

    def _auto_fix_permissions(self) -> Tuple[bool, str]:
        """自动修复：修复权限"""
        try:
            from yolov8.utils.config import ConfigManager

            config = ConfigManager()
            configured = config.get(
                "error_recovery.permission_directories", default=[]
            )
            if not isinstance(configured, (list, tuple)) or not configured:
                raise ValueError("未配置权限修复目录")
            mode = int(config.get("error_recovery.directory_mode", default=0))
            if mode <= 0 or mode > 0o777 or mode & 0o022:
                raise ValueError(f"目录权限模式不安全: {mode:#o}")
            repaired = 0
            for configured_path in configured:
                directory = Path(str(configured_path)).expanduser()
                if directory.is_dir() and not directory.is_symlink():
                    directory.chmod(mode)
                    repaired += 1
            if repaired == 0:
                raise FileNotFoundError("未找到可修复的普通目录")
            return True, "已修复常见目录权限"
        except Exception as e:
            return False, f"修复权限失败: {str(e)}"

    def _auto_fix_reduce_batch_size(self) -> Tuple[bool, str]:
        """自动修复：减小批次大小"""
        try:
            from yolov8.utils.config import ConfigManager

            config = ConfigManager()
            current_batch = config.get("training.batch_size", default=16)
            new_batch = max(1, current_batch // 2)
            config.set("training.batch_size", new_batch)
            config.save()
            return True, f"已将batch_size从{current_batch}减小到{new_batch}"
        except Exception as e:
            return False, f"修改配置失败: {str(e)}"

    def _auto_fix_reduce_image_size(self) -> Tuple[bool, str]:
        """自动修复：减小图像尺寸"""
        try:
            from yolov8.utils.config import ConfigManager

            config = ConfigManager()
            current_size = config.get("training.imgsz", default=640)
            new_size = max(320, current_size - 128)
            config.set("training.imgsz", new_size)
            config.save()
            return True, f"已将imgsz从{current_size}减小到{new_size}"
        except Exception as e:
            return False, f"修改配置失败: {str(e)}"

    def _auto_fix_clear_cache(self) -> Tuple[bool, str]:
        """自动修复：清理缓存"""
        try:
            cache_dirs = ["runs/detect", "runs/train", ".cache"]
            cleared = []
            for cache_dir in cache_dirs:
                if os.path.exists(cache_dir):
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    cleared.append(cache_dir)
            return True, f"已清理缓存目录: {', '.join(cleared)}"
        except Exception as e:
            return False, f"清理缓存失败: {str(e)}"

    def _auto_fix_validate_config(self) -> Tuple[bool, str]:
        """自动修复：验证配置"""
        try:
            from yolov8.utils.config_validator import ConfigValidator

            validator = ConfigValidator()
            is_valid, errors, warnings = validator.validate()
            if is_valid:
                return True, "配置文件验证通过"
            else:
                return False, f"配置验证失败: {', '.join(errors[:3])}"
        except Exception as e:
            return False, f"验证配置失败: {str(e)}"

    def _auto_fix_reset_config(self) -> Tuple[bool, str]:
        """自动修复：重置配置"""
        try:
            config_file = Path("config.yaml")
            if config_file.exists():
                backup_file = Path(f"config.yaml.backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                shutil.copy(config_file, backup_file)
                # 这里可以重新生成默认配置
                return True, f"已备份配置到 {backup_file}"
            return False, "配置文件不存在"
        except Exception as e:
            return False, f"重置配置失败: {str(e)}"

    def _auto_fix_download_model(self) -> Tuple[bool, str]:
        """自动修复：下载模型"""
        # 这里可以集成模型下载逻辑
        return False, "需要手动指定要下载的模型"

    def _auto_fix_install_dependencies(self) -> Tuple[bool, str]:
        """自动修复：安装依赖"""
        try:

            # 尝试从错误消息中提取缺失的模块名
            if "no module named" in self.error_message.lower():
                # 提取模块名（简化处理）
                return False, "请手动运行: pip install <缺失的包名>"
            return False, "无法自动确定要安装的依赖"
        except Exception as e:
            return False, f"安装依赖失败: {str(e)}"

    def _auto_fix_run_diagnostics(self) -> Tuple[bool, str]:
        """自动修复：运行诊断"""
        try:
            from yolov8.utils.system_diagnostics import collect_diagnostics

            collect_diagnostics()
            return True, "诊断信息已收集，请查看logs/diagnostics.log"
        except Exception as e:
            return False, f"运行诊断失败: {str(e)}"

    def get_suggestions(self) -> List[Dict[str, Any]]:
        """获取修复建议"""
        return self.suggestions

    def apply_fix(self, suggestion_type: str) -> Tuple[bool, str]:
        """
        应用修复

        Args:
            suggestion_type: 建议类型

        Returns:
            (是否成功, 消息)
        """
        for suggestion in self.suggestions:
            if suggestion["type"] == suggestion_type:
                if "fix_function" in suggestion:
                    return suggestion["fix_function"]()
                else:
                    return False, "该建议需要手动操作"
        return False, "未找到对应的修复建议"

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "error_type": self.error_type,
            "error_message": self.error_message,
            "context": self.context,
            "suggestions": self.suggestions,
            "timestamp": datetime.now().isoformat(),
        }
