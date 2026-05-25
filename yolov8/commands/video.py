"""yolov8/commands/video.py — 由CLI智能体维护"""
import argparse
from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config


class VideoCommand(BaseCommand):
    """启动针对视频或流媒体的视频推理解析"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="目标本地视频序列（如 *.mp4, *.avi）或者在线视频流")
        parser.add_argument("--config", default="config.yaml", help="指定配置文件")
        parser.add_argument("--save", action="store_true", help="允许输出经过渲染的结果视频")
        parser.add_argument("--show", action="store_true", help="允许开启 GUI 追踪绘制显示视窗（必须有图形化桌面环境）")
        parser.add_argument("--save-frames", action="store_true", help="开启该项可向工程目录下切片保存命中的报警图片")


    def execute(self, args: argparse.Namespace) -> int:
        
        cfg = get_config(args.config)
        import os
        from yolov8.core.inference.inference_engine import InferenceEngine
        
        # OpenCV 对于网络流是允许不存在文件的。
        is_stream = str(args.source).startswith("rtmp://") or str(args.source).startswith("http")
        if not is_stream and not os.path.exists(args.source):
            print(f"E: 文件未能成功索引 -> {args.source}")
            return 1

        engine = InferenceEngine(cfg)
        engine.load_model(cfg.get("model.weights_path"))
        
        print(f"视频引擎正在解析源： {args.source}")
        print(f"  >>> 显示视窗: {args.show}")
        print(f"  >>> 文件回录: {args.save}")
        
        # 交给统一接口处理（此处假设 engine 已经做过类似 OpenCV VideoCapture 的 generator 封装及保存流能力支持）
        if hasattr(engine, 'predict_video_stream'):
            engine.predict_video_stream(
                 source=args.source, 
                 show=args.show, 
                 save_video=args.save, 
                 save_hit_frames=args.save_frames
            )
        else:
            print("注意：如果当前 `InferenceEngine` 实现的是逐帧传递给 `predict(frame)` 的低级形态。你需要补充 VideoStream 处理器包装它。")
            import cv2
            try:
                cap = cv2.VideoCapture(args.source)
            except Exception as exc:
                print(f"E: VideoCapture 初始化失败: {exc}")
                return 1
            if not cap.isOpened():
                cap.release()
                print("E: cv2 读取视频流失败")
                return 1

            frame_cnt = 0
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # predict 的 source 若不传入图片路径而传入 frame array，直接支持 OpenCV Numpy格式
                    res = engine.predict(frame)
                    frame_cnt += 1

                    # 绘制检测边界框
                    if getattr(res, "detections", None):
                        for det in res.detections:
                            x1, y1, x2, y2 = map(int, [det.x1, det.y1, det.x2, det.y2])
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, f"{det.class_name} {det.confidence:.2f}", (x1, max(y1-10, 0)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    if args.show:
                        cv2.imshow("Video Inference", frame)
                        if cv2.waitKey(1) == ord('q'):
                            print("主动终止推流。")
                            break
            finally:
                cap.release()
                cv2.destroyAllWindows()

            
        print(">> 视频源结束读取，任务已关闭。")
        return 0
