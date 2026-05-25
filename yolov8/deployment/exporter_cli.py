#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 模型导出工具 (Exporter CLI)
职责：封装底层的导出逻辑，提供便捷的命令行接口。
"""

import argparse
import sys
from pathlib import Path

# 路径处理
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.deployment.deployer import UnifiedEdgeDeployer
from yolov8.utils.config import get_config_manager

logger = get_logger("Exporter")

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Model Export Tool")
    parser.add_argument("--model", type=str, required=True, help="Path to .pt model")
    parser.add_argument("--format", type=str, choices=["onnx", "engine", "all"], default="onnx", 
                        help="Export format (engine = TensorRT)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--half", action="store_true", help="Use half precision (FP16)")
    parser.add_argument("--output", type=str, help="Output directory")

    args = parser.parse_args()
    
    config = get_config_manager()
    
    # 覆盖配置中的优化参数
    config.set("deployment.optimization.onnx", args.format in ["onnx", "all"])
    config.set("deployment.optimization.tensorrt", args.format in ["engine", "all"])
    config.set("deployment.optimization.fp16", args.half)
    if args.output:
        config.set("paths.output", args.output)

    try:
        logger.info(f"🚚 正在初始化部署器以导出模型: {args.model}")
        deployer = UnifiedEdgeDeployer(auto_detect=True)
        
        # 执行优化与导出
        output_path = deployer.optimize_model(model_path=args.model)
        
        logger.info(f"✅ 导出成功！文件保存至: {output_path}")
    except Exception as e:
        logger.error(f"❌ 导出失败: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
