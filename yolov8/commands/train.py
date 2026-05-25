"""yolov8/commands/train.py — 由CLI智能体维护"""
import argparse
from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config


class TrainCommand(BaseCommand):
    """启动 YOLOv8 模型训练"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        # 所有默认值均从 config.yaml 读取，不硬编码
        parser.add_argument("--config",  default="config.yaml",   help="指定运行所用的配置环境 (默认 config.yaml)")
        parser.add_argument("--epochs",  type=int,  default=None, help="覆盖 config 中的训练轮数")
        parser.add_argument("--batch",   type=int,  default=None, help="覆盖 config 中的批次大小")
        parser.add_argument("--resume",  action="store_true",     help="从上次训练崩溃或中断的检查点恢复训练")
        parser.add_argument("--device",  default=None,            help="覆盖 config 中的硬件设备设定 ('cpu'或'cuda')")

    def execute(self, args: argparse.Namespace) -> int:
        """解析参数后，委托给 YOLOTrainer 执行，不在此实现训练逻辑"""
        cfg = get_config(args.config)
        
        # 智能覆盖 config 中已有的参数选项 (如果终端上有传参)
        if args.epochs is not None:
             cfg.override("training.epochs", args.epochs)
        if args.batch is not None:
             cfg.override("training.batch_size", args.batch)
        if args.device is not None:
             cfg.override("training.device", args.device)
        if args.resume:
             cfg.override("training.resume", True)

        # 绝对禁忌：禁止直接调用 `ultralytics.YOLO` 的 .train() 方法。必须统一委托至核心对象。
        from yolov8.core.trainer import YOLOTrainer
        trainer = YOLOTrainer(cfg)
        trainer.run()
        return 0
