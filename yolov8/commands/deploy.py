"""yolov8/commands/deploy.py — 由CLI智能体维护"""
import argparse
from yolov8.commands.base import BaseCommand


class DeployCommand(BaseCommand):
    """自动完成 ONNX/TensorRT 的框架转换与模型封装"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="全局网络结构描述与基础参数控制路径")
        parser.add_argument(
            "--format",
            choices=["onnx", "engine", "openvino"],
            default="onnx",
            help="你要转化并输出给部署端的环境类型（默认 ONNX）"
        )
        parser.add_argument("--half", action="store_true", help="允许 FP16（半精度）执行转化过程以增加计算优势并降低内存用量")
        parser.add_argument("--dynamic", action="store_true", help="启动基于动静长宽兼容的输入图形状导出特性")


    def execute(self, args: argparse.Namespace) -> int:
        from yolov8.utils.config import get_config
        # 通过统一代理拦截的 Export 管理层进行执行
        # 若系统中不存在完整的 deployment 导出专用抽象这里做一个简单的指代（按 pipeline 此时一定完成了 YOLO 阶段）
        print(">> 载入模型导出优化模块...")
        
        cfg = get_config(args.config)
        weights_path = cfg.get("model.weights_path")
        
        if not weights_path:
             print("E: 获取底层 weights_path 失败，请检查你的全局文件。")
             return 1
             
        try:
             # 遵循架构隔离，调用统一边缘部署器
             from yolov8.deployment.deployer import UnifiedEdgeDeployer
             deployer = UnifiedEdgeDeployer(cfg)
             print(f"模型当前正导出至 [{args.format.upper()}] ...")
             
             export_args = {
                  "format": args.format,
                  "half": args.half,
                  "dynamic": args.dynamic,
                  "simplify": True if args.format == "onnx" else False 
             }
             
             # 获取统一代理层的底层句柄，进行安全导出
             result_path = deployer.export_model(weights_path, **export_args)
             
             print(f"\n✓ 成功导出优化包！输出资源地址在: {result_path}")
             return 0
        except Exception as e:
             import traceback
             print(f"X 模型优化期间发生灾难性故障: {e}")
             traceback.print_exc()
             return 1
