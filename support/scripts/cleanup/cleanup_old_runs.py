#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练输出清理脚本
自动清理旧的训练输出，只保留最新的N次训练结果
"""

import os
import shutil
import argparse
from pathlib import Path
from datetime import datetime
import json


class TrainingRunsCleaner:
    """训练输出清理器"""

    def __init__(self, runs_dir="yolov8/runs", keep_latest=None, dry_run=False):
        """
        初始化清理器

        Args:
            runs_dir: 训练输出目录
            keep_latest: 保留最新的N次训练 (可选覆盖)
            dry_run: 是否为试运行（不实际删除）
        """
        self.runs_dir = Path(runs_dir)
        try:
            from yolov8.utils.common_init import init_common_modules
            config, _, _ = init_common_modules()
            self.keep_days = config.get("maintenance.keep_runs_days", default=7)
        except Exception:
            self.keep_days = 7
            
        self.keep_latest = keep_latest
        self.dry_run = dry_run
        self.stats = {"total_dirs": 0, "kept_dirs": 0, "deleted_dirs": 0, "freed_space_mb": 0}

    def get_dir_size(self, path):
        """获取目录大小（MB）"""
        total_size = 0
        try:
            for dirpath, dirnames, filenames in os.walk(path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        total_size += os.path.getsize(filepath)
        except Exception as e:
            print(f"警告: 无法计算目录大小 {path}: {e}")
        return total_size / (1024 * 1024)  # 转换为MB

    def get_dir_mtime(self, path):
        """获取目录的最后修改时间"""
        try:
            return os.path.getmtime(path)
        except Exception:
            return 0

    def find_training_runs(self):
        """查找所有训练输出目录"""
        training_runs = []

        if not self.runs_dir.exists():
            print(f"警告: 训练输出目录不存在: {self.runs_dir}")
            return training_runs

        # 遍历所有任务类型目录（detect, segment, pose等）
        for task_dir in self.runs_dir.iterdir():
            if not task_dir.is_dir():
                continue

            # 查找训练运行目录
            for run_dir in task_dir.iterdir():
                if not run_dir.is_dir():
                    continue

                # 检查是否是训练输出目录（包含weights子目录）
                weights_dir = run_dir / "weights"
                if weights_dir.exists() and weights_dir.is_dir():
                    training_runs.append(
                        {
                            "path": run_dir,
                            "task": task_dir.name,
                            "name": run_dir.name,
                            "mtime": self.get_dir_mtime(run_dir),
                            "size_mb": self.get_dir_size(run_dir),
                        }
                    )

        return training_runs

    def group_runs_by_task(self, runs):
        """按任务类型分组训练运行"""
        grouped = {}
        for run in runs:
            task = run["task"]
            if task not in grouped:
                grouped[task] = []
            grouped[task].append(run)
        return grouped

    def clean_runs(self):
        """清理训练输出"""
        print("=" * 60)
        print("训练输出清理工具")
        print("=" * 60)
        print(f"训练输出目录: {self.runs_dir.absolute()}")
        print(f"保留最新: {self.keep_latest} 次训练")
        print(f"模式: {'试运行（不实际删除）' if self.dry_run else '实际删除'}")
        print("=" * 60)

        # 查找所有训练运行
        all_runs = self.find_training_runs()
        self.stats["total_dirs"] = len(all_runs)

        if not all_runs:
            print("\n未找到训练输出目录")
            return

        print(f"\n找到 {len(all_runs)} 个训练输出目录")

        # 按任务类型分组
        grouped_runs = self.group_runs_by_task(all_runs)

        # 处理每个任务类型
        for task, runs in grouped_runs.items():
            print(f"\n处理任务类型: {task}")
            print(f"  找到 {len(runs)} 个训练运行")

            # 按修改时间排序（最新的在前）
            runs.sort(key=lambda x: x["mtime"], reverse=True)

            import time
            current_time = time.time()
            to_keep = []
            to_delete = []
            
            for run in runs:
                # 如果 keep_latest 不是 None，则 fallback 到原来的按数量保留的逻辑
                if self.keep_latest is not None:
                    if len(to_keep) < self.keep_latest:
                        to_keep.append(run)
                    else:
                        to_delete.append(run)
                else:
                    # 否则按配置的时间 (天数) 保留
                    if (current_time - run["mtime"]) <= self.keep_days * 86400:
                        to_keep.append(run)
                    else:
                        to_delete.append(run)

            # 显示保留的目录
            print(f"\n  保留 {len(to_keep)} 个:")
            for run in to_keep:
                mtime_str = datetime.fromtimestamp(run["mtime"]).strftime("%Y-%m-%d %H:%M:%S")
                print(f"    [保留] {run['name']} ({run['size_mb']:.1f}MB, {mtime_str})")
                self.stats["kept_dirs"] += 1

            # 显示要删除的目录
            if to_delete:
                print(f"\n  {'[试运行] 将要删除' if self.dry_run else '删除'} {len(to_delete)} 个:")
                for run in to_delete:
                    mtime_str = datetime.fromtimestamp(run["mtime"]).strftime("%Y-%m-%d %H:%M:%S")
                    print(
                        f"    {'[试运行] ' if self.dry_run else ''}[删除] {run['name']} ({run['size_mb']:.1f}MB, {mtime_str})"
                    )

                    if not self.dry_run:
                        try:
                            shutil.rmtree(run["path"])
                            self.stats["deleted_dirs"] += 1
                            self.stats["freed_space_mb"] += run["size_mb"]
                            print(f"      已删除")
                        except Exception as e:
                            print(f"      删除失败: {e}")
                    else:
                        self.stats["freed_space_mb"] += run["size_mb"]
            else:
                print(f"\n  无需删除")

        # 显示统计信息
        self.print_stats()

    def print_stats(self):
        """打印统计信息"""
        print("\n" + "=" * 60)
        print("清理统计")
        print("=" * 60)
        print(f"总训练目录数: {self.stats['total_dirs']}")
        print(f"保留目录数: {self.stats['kept_dirs']}")
        print(f"{'[试运行] 将要删除' if self.dry_run else '已删除'}目录数: {self.stats['deleted_dirs']}")
        print(f"{'[试运行] 将要释放' if self.dry_run else '已释放'}空间: {self.stats['freed_space_mb']:.1f} MB")
        print("=" * 60)

    def export_report(self, output_file="cleanup_report.json"):
        """导出清理报告"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "runs_dir": str(self.runs_dir.absolute()),
            "keep_latest": self.keep_latest,
            "dry_run": self.dry_run,
            "stats": self.stats,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\n清理报告已导出到: {output_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="训练输出清理工具 - 自动清理旧的训练输出",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 试运行，查看将要删除什么（推荐先运行）
  python cleanup_old_runs.py --dry-run
  
  # 保留最新的2次训练，删除其他
  python cleanup_old_runs.py --keep 2
  
  # 保留最新的5次训练
  python cleanup_old_runs.py --keep 5
  
  # 指定训练输出目录
  python cleanup_old_runs.py --runs-dir yolov8/runs --keep 3
  
  # 导出清理报告
  python cleanup_old_runs.py --keep 2 --export-report cleanup_report.json
        """,
    )

    parser.add_argument("--runs-dir", default="yolov8/runs", help="训练输出目录路径 (默认: yolov8/runs)")

    parser.add_argument("--keep", type=int, default=2, help="保留最新的N次训练 (默认: 2)")

    parser.add_argument("--dry-run", action="store_true", help="试运行模式，不实际删除文件")

    parser.add_argument("--export-report", metavar="FILE", help="导出清理报告到JSON文件")

    args = parser.parse_args()

    # 创建清理器
    cleaner = TrainingRunsCleaner(runs_dir=args.runs_dir, keep_latest=args.keep, dry_run=args.dry_run)

    # 执行清理
    cleaner.clean_runs()

    # 导出报告
    if args.export_report:
        cleaner.export_report(args.export_report)

    # 提示
    if args.dry_run:
        print("\n提示: 这是试运行模式，没有实际删除任何文件")
        print("如果确认要删除，请去掉 --dry-run 参数重新运行")


if __name__ == "__main__":
    main()
