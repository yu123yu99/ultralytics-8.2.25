"""yolov8/commands/webcam.py — 由CLI智能体维护"""
import argparse
from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config


class WebcamCommand(BaseCommand):
    """启动本地或者指定序号的 USB 摄像头执行高帧率推理及可视化"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--device", type=int, default=None, help="摄像头硬设备号索引 (如自带摄像头取 0，外接 1)")
        parser.add_argument("--config", default="config.yaml")
        parser.add_argument("--hide", action="store_true", help="禁用实时 GUI 预览窗口，转为纯后端命令行打印追踪（适合 SSH 部署）")


    def execute(self, args: argparse.Namespace) -> int:
        from yolov8.core.inference.inference_engine import InferenceEngine
        cfg = get_config(args.config)
        
        # 默认值同步自全局配置
        device_id = args.device
        if device_id is None:
            device_id = int(cfg.get("webcam.device", 0))
        
        # 为了防静待卡死
        print(f">> 启动设备摄像侦测...")
        print(f">> 摄像头阵列索引 = [{device_id}]")
        print(f">> 取消可视绘图  = [{args.hide}]")
        
        engine = InferenceEngine(cfg)
        model_path = cfg.get(
            "model.paths.predict",
            cfg.get("model.weights_path", "yolov8/weights/yolov8n.pt"),
        )
        engine.load(model_path)
        
        import cv2
        try:
            cap = cv2.VideoCapture(device_id)
        except Exception as exc:
            print(f"E: VideoCapture 初始化失败: {exc}")
            return 1
        if not cap.isOpened():
            cap.release()
            print(f"E: 无法打开摄像头 {device_id}，端口可能被占用。")
            return 1

            
        print("\n [开始运行] 请按下键盘 (q) 以中止退出\n")
        
        try:
             while True:
                  ret, frame = cap.read()
                  if not ret:
                       break
                  
                  # 纯净代理：直接发回帧并获取数据结构。不做越级调用。
                  results = engine.predict(frame)
                  
                  if not args.hide:
                       # 如果不禁止显示，我们临时借用 OpenCV 显示带有绑定矩形的绘制画面。
                       # （注意：专业的应用应该交由 PyQt GUI 层处理，这里的CLI仅作简单骨架展示预览）
                       
                       for det in getattr(results, "detections", []):
                           bx = getattr(det, "bbox", [0,0,0,0])
                           cv2.rectangle(frame, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255,100,0), 2)
                           cv2.putText(frame, getattr(det,"class_name","?"), (int(bx[0]), int(bx[1])-5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 100), 1)
                                       
                       cv2.imshow("Webcam Live Preview", frame)
                       
                       if cv2.waitKey(1) == ord('q'):
                            print("收到终止请求指令。")
                            break
                  else:
                       # 纯后端跑字模式
                       import time
                       time.sleep(0.01) # 简单限速防止刷新死循环卡死控制台
                       if results and getattr(results, "detections", []):
                            print(f"\r 当前侦测到 {len(results.detections)} 组目标实体！", end="", flush=True)

        finally:
             cap.release()
             if not args.hide:
                  cv2.destroyAllWindows()
                  
        print("\n >> 资源已释放干净！")
        return 0
