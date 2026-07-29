#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 进度条支持
为批量处理添加进度显示
"""

from typing import List, Callable, Any
from importlib import import_module
import sys


class ProgressBar:
    """简单的进度条实现"""

    def __init__(self, total: int, desc: str = "Processing"):
        """
        初始化进度条

        Args:
            total: 总数
            desc: 描述
        """
        self.total = total
        self.desc = desc
        self.current = 0
        self.use_tqdm = self._check_tqdm()

        if self.use_tqdm:
            from tqdm import tqdm

            self.pbar = tqdm(total=total, desc=desc)
        else:
            self.pbar = None

    def _check_tqdm(self) -> bool:
        """检查 tqdm 是否可用"""
        try:
            import_module("tqdm")

            return True
        except ImportError:
            return False

    def update(self, n: int = 1):
        """更新进度"""
        self.current += n

        if self.use_tqdm and self.pbar:
            self.pbar.update(n)
        else:
            # 简单的文本进度
            percent = (self.current / self.total) * 100
            bar_length = 50
            filled = int(bar_length * self.current / self.total)
            bar = "█" * filled + "-" * (bar_length - filled)
            sys.stdout.write(f"\r{self.desc}: |{bar}| {percent:.1f}%")
            sys.stdout.flush()

    def close(self):
        """关闭进度条"""
        if self.use_tqdm and self.pbar:
            self.pbar.close()
        else:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def process_with_progress(items: List[Any], process_func: Callable, desc: str = "Processing") -> List[Any]:
    """
    带进度条的批量处理

    Args:
        items: 要处理的项目列表
        process_func: 处理函数
        desc: 进度描述

    Returns:
        处理结果列表
    """
    results = []

    with ProgressBar(len(items), desc=desc) as pbar:
        for item in items:
            result = process_func(item)
            results.append(result)
            pbar.update(1)

    return results


# 使用示例
if __name__ == "__main__":
    import time

    def process_item(item):
        time.sleep(0.1)
        return item * 2

    items = list(range(20))
    results = process_with_progress(items, process_item, "测试进度条")
    print(f"处理完成: {len(results)} 个项目")
