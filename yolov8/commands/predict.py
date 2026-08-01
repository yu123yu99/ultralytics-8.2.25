"""yolov8/commands/predict.py — 由CLI智能体维护"""

import argparse

from yolov8.commands.base import BaseCommand


class PredictCommand(BaseCommand):
    """对单张图片/连续视频/固定摄像头运行 YOLOv8 推理"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        # positional args
        parser.add_argument("source", help="必填的输入源：本地图片路径、视频路径、RTMP 流地址 或摄像头数字索引 (例如 0)")
        
        # optional kwargs
        parser.add_argument("--config", default="config.yaml", help="指定配置项环境，默认 config.yaml")
        parser.add_argument(
            "--model",
            default=None,
            help="显式指定模型产物；省略时使用全局后端策略自动选择",
        )
        parser.add_argument("--conf", type=float, default=None, help="覆盖 config 中的最低截断置信度，不填写默认加载全局配置设定")
        parser.add_argument("--save", action="store_true", help="启用这此选项以保存渲染检测边界框后的结果文件至临时输出槽")

    def execute(self, args: argparse.Namespace) -> int:
        """委托推理作业给单例隔离模式的 InferenceEngine 执行，禁止导入实际具体框架。"""
        from yolov8.core.inference.inference_engine import InferenceEngine
        from yolov8.utils.config import get_config
        from yolov8.utils.inference_config import get_inference_output_dir

        cfg = get_config(args.config)
        predict_kwargs = {}

        if args.conf is not None:
            cfg.override("prediction.conf", args.conf)
            predict_kwargs["conf"] = args.conf

        engine = InferenceEngine(cfg)
        try:
            engine.load_model(getattr(args, "model", None))

            # 支持 0 等摄像头序列纯数字被作为 Index 解析
            source = int(args.source) if args.source.isdigit() else args.source

            print(f"开始推理解析 >> Source: {source}...")
            results = engine.predict(source, **predict_kwargs)

            if not results:
                print("推理结束。未能成功接收目标反馈。")
                return 0

            # 判断数据返回的 Pydantic 类型结构
            total_objects = getattr(results, "detections", None)
            length = len(total_objects) if total_objects is not None else 0

            print(
                f"单帧检测任务结束，一共抓取了 {length} 种可疑对象。"
                f"耗时 {getattr(results, 'inference_time_ms', '?')} ms"
            )

            if args.save:
                import os
                from pathlib import Path

                import cv2

                save_dir = Path(get_inference_output_dir(cfg))
                save_dir.mkdir(parents=True, exist_ok=True)

                if isinstance(source, str) and os.path.isfile(source):
                    img = cv2.imread(source)
                    if img is not None and total_objects:
                        for det in results.detections:
                            x1, y1, x2, y2 = map(
                                int,
                                [det.x1, det.y1, det.x2, det.y2],
                            )
                            cv2.rectangle(
                                img,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2,
                            )
                            cv2.putText(
                                img,
                                f"{det.class_name} {det.confidence:.2f}",
                                (x1, max(y1 - 10, 0)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 0),
                                2,
                            )
                        save_path = save_dir / Path(source).name
                        cv2.imwrite(str(save_path), img)
                        print(f"检测结果可视化已保存至: {save_path}")
                else:
                    print(
                        f"当前源 {source} 非本地静态图片，结果将仅输出至控制台"
                        "（需通过 GUI 或视频专用流保存）。"
                    )

            return 0
        finally:
            engine.release()
