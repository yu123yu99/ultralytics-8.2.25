#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置快照工具
保存训练/评估时的完整配置快照，便于复现实验
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import yaml

# ✅ 统一日志和错误处理导入
try:
    from yolov8.utils.common.standardized_logger import get_logger
    from yolov8.utils.common.error_management import handle_file_errors

    logger = get_logger(__name__)
except ImportError:
    import logging

    def handle_file_errors(func):
        return func

    logger = logging.getLogger(__name__)


class ConfigSnapshotManager:
    """配置快照管理器"""

    def __init__(self, snapshots_dir: str | Path | None = None):
        """
        初始化快照管理器

        Args:
            snapshots_dir: 快照保存目录
        """
        if snapshots_dir is None:
            from yolov8.utils.common.path import get_path_helper

            snapshots_dir = get_path_helper().get_output_root(create=False) / "config_snapshots"
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    @handle_file_errors
    def save_snapshot(
        self,
        operation_type: str,
        config: Dict[str, Any],
        cli_args: Optional[Dict[str, Any]] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        保存配置快照

        Args:
            operation_type: 操作类型 ('train', 'eval', 'predict', 'deploy')
            config: 配置字典
            cli_args: CLI参数（可选）
            additional_info: 额外信息（可选）

        Returns:
            保存的文件路径
        """
        snapshot_data = {
            "timestamp": datetime.now().isoformat(),
            "operation_type": operation_type,
            "config": config,
            "cli_args": cli_args or {},
            "additional_info": additional_info or {},
            "python_version": sys.version,
            "platform": sys.platform,
        }

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{operation_type}_{timestamp}.yaml"
        filepath = self.snapshots_dir / filename

        # 保存为YAML格式（更易读）
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                yaml.dump(snapshot_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        except Exception:
            # 如果YAML保存失败，尝试JSON
            filepath = filepath.with_suffix(".json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(snapshot_data, f, indent=2, ensure_ascii=False)

        return str(filepath)

    @handle_file_errors
    def list_snapshots(self, operation_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        列出所有快照

        Args:
            operation_type: 过滤操作类型（可选）

        Returns:
            快照信息列表
        """
        snapshots = []

        # 查找所有快照文件
        pattern = f"{operation_type}_*.yaml" if operation_type else "*_*.yaml"
        snapshot_files = sorted(self.snapshots_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)

        for snapshot_file in snapshot_files:
            try:
                if snapshot_file.suffix == ".yaml":
                    with open(snapshot_file, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                else:
                    with open(snapshot_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                snapshots.append(
                    {
                        "file": str(snapshot_file),
                        "timestamp": data.get("timestamp", ""),
                        "operation_type": data.get("operation_type", ""),
                        "config": data.get("config", {}),
                    }
                )
            except Exception as e:
                logger.warning(f"加载快照失败 {snapshot_file}: {e}")

        return snapshots

    @handle_file_errors
    def compare_snapshots(self, snapshot1_path: str, snapshot2_path: str) -> Dict[str, Any]:
        """
        比较两个快照的差异

        Args:
            snapshot1_path: 快照1路径
            snapshot2_path: 快照2路径

        Returns:
            差异字典
        """

        @handle_file_errors
        def load_snapshot(path: str) -> Dict[str, Any]:
            path_obj = Path(path)
            if path_obj.suffix == ".yaml":
                with open(path_obj, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f)
            else:
                with open(path_obj, "r", encoding="utf-8") as f:
                    return json.load(f)

        snap1 = load_snapshot(snapshot1_path)
        snap2 = load_snapshot(snapshot2_path)

        def dict_diff(d1: Dict, d2: Dict, prefix: str = "") -> List[str]:
            """递归比较字典差异"""
            diffs = []
            all_keys = set(d1.keys()) | set(d2.keys())

            for key in all_keys:
                key_path = f"{prefix}.{key}" if prefix else key

                if key not in d1:
                    diffs.append(f"+ {key_path}: {d2[key]} (新增)")
                elif key not in d2:
                    diffs.append(f"- {key_path}: {d1[key]} (删除)")
                elif isinstance(d1[key], dict) and isinstance(d2[key], dict):
                    diffs.extend(dict_diff(d1[key], d2[key], key_path))
                elif d1[key] != d2[key]:
                    diffs.append(f"~ {key_path}: {d1[key]} -> {d2[key]}")

            return diffs

        config1 = snap1.get("config", {})
        config2 = snap2.get("config", {})

        differences = dict_diff(config1, config2)

        return {
            "snapshot1": snapshot1_path,
            "snapshot2": snapshot2_path,
            "timestamp1": snap1.get("timestamp", ""),
            "timestamp2": snap2.get("timestamp", ""),
            "differences": differences,
            "total_diffs": len(differences),
        }
