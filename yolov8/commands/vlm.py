"""yolov8/commands/vlm.py — 由CLI智能体维护"""
import argparse
import sys
from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config


class VLMCommand(BaseCommand):
    """启动 VLM 视觉大模型执行语义目标挖掘、安全风控和辅助自动化标注"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("image", help="必填图像文件地址")
        parser.add_argument("--prompt", type=str, default=None, help="传入指定的 Prompt 让大模型做出阅读分析，不传将执行通用的识别模式。")
        parser.add_argument("--mode", choices=["chat", "label"], default="label", help="执行的工作模式。(label为生成YOLO标准结果)")
        parser.add_argument("--backend", type=str, default=None, help="强制选择并覆盖默认通信模型（gemini/claude/llava）")
        parser.add_argument("--config", default="config.yaml")

    def execute(self, args: argparse.Namespace) -> int:
        cfg = get_config(args.config)
        import os
        if not os.path.exists(args.image):
            print(f"E: 提供的图片路径 [{args.image}] 无法识别！请重试。")
            return 1
            
        print(f"正在接入系统 VLM ({args.backend or cfg.get('vlm.default_backend')}) ···")
        
        # 将操作代理给专门的 VLM 处理器集群来完成
        if args.mode == "label":
            from yolov8.vlm.labeling_engine import LabelingEngine
            engine = LabelingEngine(cfg)
            results = engine.label_image(args.image)
            
            print("【自动辅助标注分析结果】:")
            if not results:
                 print("  > 没有任何可用的规范坐标输出。")
            for idx, res in enumerate(results):
                 print(f"  [{idx}] {res['class_name']} \t Conf: {res.get('confidence', 0):.2f} \t BOX[norm]: {res.get('bbox_norm')}")
                 
        elif args.mode == "chat":
            from yolov8.vlm.vlm_router import VLMRouter
            from yolov8.vlm.vlm_schema import VLMRequest, VLMBackend
            
            prmpt = args.prompt or cfg.get("vlm.prompt") or "请详细描述并且用中文分析给定画面中的行为特征及其可能的风险隐患。"
            req = VLMRequest(prompt=prmpt)
            setattr(req, "image_path", args.image)
            
            if args.backend:
                 req.backend = VLMBackend(args.backend.lower())
                 
            router = VLMRouter(cfg)
            response = router.query(req)
            
            if not response.success:
                 print(f"E: 通信失败拉取终端回复异常 -> {response.error_message}")
                 return 2
                 
            print("【VLM 全景语言分析】:")
            print("-" * 50)
            print(f"{response.raw_text}")
            print("-" * 50)
            print(f"   [引擎: {response.backend.value}] [耗时: {response.latency_ms} ms]")
            
        return 0
