"""yolov8/commands/deploy.py — 由CLI智能体维护"""
import argparse
from yolov8.commands.base import BaseCommand


class DeployCommand(BaseCommand):
    """自动完成 ONNX/TensorRT 的框架转换与模型封装"""

    @staticmethod
    def _apply_export_format(
        deployer,
        export_format: str,
        half: bool,
        dynamic: bool = False,
    ) -> None:
        deployer.onnx = export_format == "onnx"
        deployer.tensorrt = export_format == "engine"
        deployer.openvino = export_format == "openvino"
        deployer.fp16 = bool(half)
        config_manager = getattr(deployer, "config_manager", None)
        if config_manager is not None and hasattr(config_manager, "set"):
            config_manager.set("optimization.onnx_dynamic", bool(dynamic))
            config_manager.set("optimization.openvino_dynamic", bool(dynamic))
            config_manager.set("optimization.fp16", bool(half))
            config_manager.set("optimization.openvino_half", bool(half))

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="全局网络结构描述与基础参数控制路径")
        parser.add_argument(
            "--format",
            choices=["onnx", "engine", "openvino"],
            default=None,
            help="你要转化并输出给部署端的环境类型（默认从配置读取）"
        )
        parser.add_argument("--half", action="store_true", help="允许 FP16（半精度）执行转化过程以增加计算优势并降低内存用量")
        parser.add_argument("--dynamic", action="store_true", help="启动基于动静长宽兼容的输入图形状导出特性")
        parser.add_argument("--benchmark", action="store_true", help="在模型导出成功后执行 Latency 和 FPS 的推理性能压测并追加至元数据中")


    def execute(self, args: argparse.Namespace) -> int:
        import yolov8.utils.config as config_module
        # 通过统一代理拦截 of Export 管理层进行执行
        # 若系统中不存在完整的 deployment 导出专用抽象这里做一个简单的指代（按 pipeline 此时一定完成了 YOLO 阶段）
        print(">> 载入模型导出优化模块...")

        config_path = getattr(args, "config", "config.yaml")
        try:
            cfg = config_module.get_config(config_path)
            weights_path = cfg.get("model.weights_path")
        except Exception as e:
            print(f"E: 读取部署配置失败: {e}")
            return 1
        
        if not weights_path:
             print("E: 获取底层 weights_path 失败，请检查你的全局文件。")
             return 1
             
        try:
             # 遵循架构隔离，调用统一边缘部署器
             from yolov8.deployment.deployer import UnifiedEdgeDeployer
             deployer = UnifiedEdgeDeployer(config_path=config_path)
             
             # 默认值同步自全局配置
             export_format = getattr(args, "format", None) or cfg.get("deployment.target", "onnx")
             
             self._apply_export_format(
                  deployer,
                  export_format,
                  getattr(args, "half", False),
                  getattr(args, "dynamic", False),
             )
             print(f"模型当前正导出至 [{export_format.upper()}] ...")

             result_path = deployer.create_deployment_package(
                  model_path=weights_path,
                  run_benchmark=getattr(args, "benchmark", False),
             )
             
             print(f"\n✓ 成功导出优化包！输出资源地址在: {result_path}")
             return 0
        except Exception as e:
             print(f"X 模型优化期间发生故障: {e}")
             return 1
