#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试 CLI（从 benchmark.py 抽离）
"""

from __future__ import annotations

import argparse
import logging
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    from yolov8.optimization.benchmark import PerformanceBenchmark

    parser = argparse.ArgumentParser(description="YOLO 模型性能基准测试/对比")
    parser.add_argument("model_path", help="待测试模型路径（或 original_model）")
    parser.add_argument("optimized_model", nargs="?", default=None, help="可选：优化后模型路径（用于对比）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)

    benchmark = PerformanceBenchmark(logger)
    if args.optimized_model:
        _ = benchmark.compare_models(args.model_path, args.optimized_model)
        print("\n对比完成！")
        return 0

    results = benchmark.benchmark_model(args.model_path)
    print("\n测试结果:")
    for k, v in results.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

