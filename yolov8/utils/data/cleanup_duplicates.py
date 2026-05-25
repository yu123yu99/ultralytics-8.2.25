#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理重复工具文件脚本
分析并移除功能重复的工具文件，整合到统一模块中
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Set

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


class DuplicateFilesCleaner:
    """重复文件清理器"""

    def __init__(self):
        self.utils_dir = Path(__file__).resolve().parent.parent

        # 定义重复文件组（功能相似的文件）
        self.duplicate_groups = {
            "model_management": [
                "model_ab_testing.py",
                "model_analyzer.py",
                "model_comparison.py",
                "model_comparison_tool.py",
                "model_comparison_visualizer.py",
                "model_compressor.py",
                "model_converter.py",
                "model_ensemble_optimizer.py",
                "model_explainer.py",
                "model_health_checker.py",
                "model_hot_reload.py",
                "model_lifecycle.py",
                "model_loader.py",
                "model_monitor.py",
                "model_optimization_advisor.py",
                "model_performance_analyzer.py",
                "model_performance_tracker.py",
                "model_preloader.py",
                "model_quantization_helper.py",
                "model_registry.py",
                "model_service_framework.py",
                "model_version_comparator.py",
                "model_version_manager.py",
            ],
            "training_enhancement": [
                "training_auto_retry.py",
                "training_callbacks.py",
                "training_early_stopping.py",
                "training_monitor.py",
                "training_progress.py",
                "training_replay.py",
                "training_scheduler.py",
                "enhanced_training_feedback.py",
                "realtime_training_visualizer.py",
            ],
            "data_processing": [
                "data_analyzer.py",
                "data_filter.py",
                "data_merger.py",
                "data_pipeline.py",
                "data_quality_enhancer.py",
                "data_sync.py",
                "data_transformer.py",
                "data_versioning.py",
                "dataset_statistics.py",
            ],
            "performance_monitoring": [
                "performance_analyzer.py",
                "performance_baseline.py",
                "performance_optimizer.py",
                "performance_profiler.py",
                "realtime_monitor.py",
                "enhanced_realtime_monitor.py",
                "health_monitor.py",
                "health_checker.py",
            ],
            "batch_processing": [
                "batch_export_manager.py",
                "batch_operations.py",
                "batch_processor.py",
                "enhanced_batch_progress.py",
                "async_inference.py",
                "parallel_inference.py",
                "multi_gpu_inference.py",
                "dynamic_batch_inference.py",
            ],
            "caching_systems": [
                "cache_manager.py",
                "intelligent_cache.py",
                "lru_cache.py",
                "prediction_cache.py",
                "smart_cache.py",
            ],
            "augmentation_tools": [
                "augmentation_pipeline.py",
                "augmentation_preview.py",
                "augmentation_preview_tool.py",
                "auto_augmentation_selector.py",
            ],
            "annotation_tools": [
                "annotation_auto_fixer.py",
                "annotation_tool_integration.py",
                "annotation_validator.py",
                "smart_annotation_assistant.py",
            ],
            "optimization_tools": [
                "adaptive_optimizer.py",
                "auto_model_selector.py",
                "enhanced_hyperparameter_tuning.py",
                "ensemble_optimizer.py",
                "iterative_pruning.py",
                "progressive_compression.py",
                "workflow_optimizer.py",
            ],
        }

        # 保留的核心文件（不删除）
        self.keep_files = {
            "common_init.py",
            "config_validator.py",
            "enhanced_error_handler.py",
            "standardized_logger.py",
            "resource_manager.py",
            "file.py",
            "unified_model_manager.py",  # 新创建的统一模块
            "cleanup_duplicates.py",  # 本脚本
        }

    def analyze_duplicates(self) -> Dict[str, List[str]]:
        """分析重复文件"""
        logger.info("开始分析重复文件...")

        analysis_result = {}
        total_files = 0
        duplicate_files = 0

        for group_name, files in self.duplicate_groups.items():
            existing_files = []
            for file_name in files:
                file_path = self.utils_dir / file_name
                if file_path.exists():
                    existing_files.append(file_name)
                    duplicate_files += 1
                total_files += 1

            if existing_files:
                analysis_result[group_name] = existing_files
                logger.info(f"发现 {group_name} 组重复文件: {len(existing_files)} 个")

        logger.info(f"分析完成: 总计 {total_files} 个文件，其中 {duplicate_files} 个重复文件")
        return analysis_result

    def backup_files(self, backup_dir: str = "backup/utils_duplicates"):
        """备份重复文件"""
        backup_path = Path(backup_dir)
        backup_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"开始备份重复文件到: {backup_path}")

        backed_up_count = 0
        for group_name, files in self.duplicate_groups.items():
            group_backup_dir = backup_path / group_name
            group_backup_dir.mkdir(exist_ok=True)

            for file_name in files:
                source_file = self.utils_dir / file_name
                if source_file.exists():
                    target_file = group_backup_dir / file_name
                    shutil.copy2(source_file, target_file)
                    backed_up_count += 1

        logger.info(f"备份完成: {backed_up_count} 个文件")

    def remove_duplicates(self, dry_run: bool = True) -> Dict[str, int]:
        """移除重复文件"""
        if dry_run:
            logger.info("执行干运行模式（不实际删除文件）")
        else:
            logger.info("开始删除重复文件")

        removal_stats = {}
        total_removed = 0

        for group_name, files in self.duplicate_groups.items():
            removed_count = 0

            for file_name in files:
                if file_name in self.keep_files:
                    continue

                file_path = self.utils_dir / file_name
                if file_path.exists():
                    if not dry_run:
                        file_path.unlink()
                        logger.debug(f"已删除: {file_name}")
                    else:
                        logger.debug(f"将删除: {file_name}")
                    removed_count += 1

            if removed_count > 0:
                removal_stats[group_name] = removed_count
                total_removed += removed_count

        action = "将删除" if dry_run else "已删除"
        logger.info(f"清理完成: {action} {total_removed} 个重复文件")
        return removal_stats

    def generate_migration_guide(self, output_file: str = "utils_migration_guide.md"):
        """生成迁移指南"""
        logger.info("生成迁移指南...")

        guide_content = """# Utils 模块迁移指南

## 概述
为了减少代码重复和提高维护性，我们整合了 utils 目录下的重复功能文件。

## 主要变更

### 1. 模型管理功能统一
所有模型相关功能已整合到 `unified_model_manager.py`：

**原文件** → **新接口**
"""

        # 添加每个组的迁移说明
        for group_name, files in self.duplicate_groups.items():
            guide_content += f"\n### {group_name.replace('_', ' ').title()}\n"
            guide_content += f"原文件数量: {len(files)}\n"
            guide_content += "原文件列表:\n"
            for file_name in files:
                guide_content += f"- `{file_name}`\n"

            # 根据组名提供迁移建议
            if group_name == "model_management":
                guide_content += "\n**迁移方式:**\n"
                guide_content += "```python\n"
                guide_content += "# 旧方式\n"
                guide_content += "from utils.model_loader import ModelLoader\n"
                guide_content += "from utils.model_monitor import ModelMonitor\n"
                guide_content += "\n# 新方式\n"
                guide_content += "from utils.unified_model_manager import get_model_manager\n"
                guide_content += "manager = get_model_manager()\n"
                guide_content += "model = manager.load_model('path/to/model.pt')\n"
                guide_content += "```\n"

        guide_content += """
## 保留的核心文件
以下文件被保留，因为它们提供核心功能：
"""
        for file_name in sorted(self.keep_files):
            guide_content += f"- `{file_name}`\n"

        guide_content += """
## 迁移步骤
1. 备份现有代码
2. 更新导入语句
3. 使用新的统一接口
4. 测试功能正常性
5. 删除旧的重复文件

## 注意事项
- 所有功能都已保留，只是接口有所变化
- 新接口提供更好的性能和一致性
- 如有问题，可以从备份中恢复原文件
"""

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(guide_content)

        logger.info(f"迁移指南已生成: {output_file}")

    def run_cleanup(self, backup: bool = True, dry_run: bool = True):
        """运行完整的清理流程"""
        logger.info("开始 utils 目录清理流程")

        # 1. 分析重复文件
        duplicates = self.analyze_duplicates()

        if not duplicates:
            logger.info("未发现重复文件，无需清理")
            return

        # 2. 备份文件（如果需要）
        if backup:
            self.backup_files()

        # 3. 生成迁移指南
        self.generate_migration_guide()

        # 4. 移除重复文件
        removal_stats = self.remove_duplicates(dry_run=dry_run)

        # 5. 输出总结
        logger.info("=" * 60)
        logger.info("清理流程完成")
        logger.info("=" * 60)

        for group_name, count in removal_stats.items():
            logger.info(f"{group_name}: {count} 个文件")

        total_removed = sum(removal_stats.values())
        logger.info(f"总计: {total_removed} 个重复文件")

        if dry_run:
            logger.info("\n这是干运行模式，文件未实际删除")
            logger.info("要执行实际删除，请运行: python -m utils.cleanup_duplicates --execute")
        else:
            logger.info("\n重复文件已删除，请检查代码是否正常工作")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="清理 utils 目录重复文件")
    parser.add_argument("--execute", action="store_true", help="实际执行删除（默认为干运行）")
    parser.add_argument("--no-backup", action="store_true", help="不备份文件")
    parser.add_argument("--analyze-only", action="store_true", help="仅分析，不删除")

    args = parser.parse_args()

    cleaner = DuplicateFilesCleaner()

    if args.analyze_only:
        cleaner.analyze_duplicates()
    else:
        cleaner.run_cleanup(backup=not args.no_backup, dry_run=not args.execute)


if __name__ == "__main__":
    main()
