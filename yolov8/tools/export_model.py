#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型导出与部署优化工具 (Model Export & Deployment Tool)
支持将 .pt 模型导出为 ONNX, TensorRT, OpenVINO 等格式，并自动存放到 deployed_models 目录。
"""

import os
import sys
import argparse
from pathlib import Path

# Ensure the script can find the yolov8 package when run directly
if __package__ is None:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from yolov8.utils.common_init import init_common_modules
from yolov8.utils.model_loader import load_yolo_module_with_retry

def run_export(
    model_path: str,
    format: str = "onnx",
    imgsz: int = 640,
    half: bool = True,
    dynamic: bool = False,
    opset: int = 12
):
    """
    执行模型导出
    
    Args:
        model_path: 输入的 .pt 模型路径
        format: 导出格式 (onnx, engine, openvino, etc.)
        imgsz: 图像尺寸
        half: 是否使用 FP16 量化
        dynamic: 是否支持动态尺寸
        opset: ONNX opset 版本
    """
    config, logger, path_helper = init_common_modules()
    
    # 确定输入路径
    input_path = Path(model_path)
    if not input_path.exists():
        # 尝试在 weights 目录下查找
        alt_path = Path("yolov8/weights") / model_path
        if alt_path.exists():
            input_path = alt_path
        else:
            logger.error(f"找不到输入的模型文件: {model_path}")
            return

    # 确定输出路径 (deployed_models)
    deploy_dir = Path("yolov8/deployed_models")
    deploy_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"=" * 60)
    logger.info(f"开始导出模型: {input_path.name} -> 格式: {format}")
    logger.info(f"配置参数: imgsz={imgsz}, half={half}, dynamic={dynamic}, opset={opset}")
    
    try:
        _, YOLO = load_yolo_module_with_retry(logger=logger)
        if YOLO is None:
            raise RuntimeError("无法导入 Ultralytics 模块。")
            
        model = YOLO(str(input_path))
        
        # 导出模型
        # export 方法会返回导出的文件路径（可能是字符串或路径对象）
        exported_path_raw = model.export(
            format=format,
            imgsz=imgsz,
            half=half,
            dynamic=dynamic,
            opset=opset
        )
        
        if not exported_path_raw:
            logger.error("导出失败：导出器未返回有效路径。")
            return

        # 处理导出的文件，移动到 deployed_models 目录
        src_path = Path(exported_path_raw)
        dst_name = f"{input_path.stem}_{format}{src_path.suffix}"
        
        # 对于某些格式（如 TensorRT），导出可能生成的是文件夹或特定名称
        # 这里做简单的移动和重命名处理
        final_dst = deploy_dir / dst_name
        
        import shutil
        if src_path.exists():
            if final_dst.exists():
                logger.warning(f"目标文件已存在，将覆盖: {final_dst.name}")
                if final_dst.is_dir():
                    shutil.rmtree(final_dst)
                else:
                    final_dst.unlink()
            
            shutil.move(str(src_path), str(final_dst))
            logger.info(f"✅ 导出成功!")
            logger.info(f"部署模型保存至: {final_dst}")
        else:
            logger.error(f"意外错误：模型已导出但找不到物理文件 {src_path}")

    except Exception as e:
        logger.error(f"❌ 导出过程中发生异常: {e}")
        import traceback
        logger.debug(traceback.format_exc())

    logger.info(f"=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 模型导出与部署优化工具")
    parser.add_argument("--model", "-m", type=str, required=True, help="输入的 .pt 模型路径")
    parser.add_argument("--format", "-f", type=str, default="onnx", help="导出格式: onnx, engine, openvino, torchscript")
    parser.add_argument("--imgsz", type=int, default=640, help="图像尺寸 (默认 640)")
    parser.add_argument("--half", action="store_true", default=True, help="开启 FP16 量化")
    parser.add_argument("--dynamic", action="store_true", help="支持动态尺寸")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset (默认 12)")
    
    args = parser.parse_args()
    
    run_export(
        model_path=args.model,
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        dynamic=args.dynamic,
        opset=args.opset
    )
