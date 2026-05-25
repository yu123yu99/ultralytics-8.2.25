import cv2
import os
import time
import threading
import queue
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union
from yolov8.utils.logger import get_logger

logger = get_logger(__name__)

class VideoStreamHandler:
    """专门负责视频 I/O、重连和编码器管理的类"""
    
    def __init__(self, config_manager, path_helper):
        self.config = config_manager
        self.path_helper = path_helper
        self.cap = None
        self.out = None
        self.is_webcam = False
        self.video_name = ""

    def open_source(self, video_path: str) -> Tuple[cv2.VideoCapture, str, bool]:
        """打开视频源，支持重试机制"""
        from yolov8.utils.common.retry import retry
        default_source = self.config.get("video.default_source", default="0")

        @retry(max_attempts=3, initial_delay=1.0, backoff="exponential")
        def _open():
            # 🔴 实施：引入硬件加速嗅探 (针对大规模服务器优化)
            hw_accel = self.config.get("video.hardware_acceleration", default="auto")
            api_preference = cv2.CAP_ANY
            
            if hw_accel == "cuda" or (hw_accel == "auto" and os.name != "nt"):
                 # Linux 下优先尝试 FFMPEG + CUDA
                 api_preference = cv2.CAP_FFMPEG
            
            if video_path == "0" or video_path == default_source:
                source_id = int(self.config.get("webcam.device_id", default=0))
                cap = cv2.VideoCapture(source_id)
                v_name = "webcam"
                is_cam = True
            else:
                cap = cv2.VideoCapture(video_path, api_preference)
                # 如果指定了硬件加速，尝试注入后端参数 (OpenCV 4.x+)
                if hw_accel in ["cuda", "cuvid"]:
                    cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
                
                v_name = Path(video_path).stem
                is_cam = False

            if not cap.isOpened():
                raise ConnectionError(f"无法打开视频源: {video_path}")
            return cap, v_name, is_cam

        self.cap, self.video_name, self.is_webcam = _open()
        return self.cap, self.video_name, self.is_webcam

    def get_video_info(self):
        """获取当前视频源的元数据"""
        if not self.cap:
            return 0, 0, 0, 0
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fps, width, height, total_frames

    def setup_writer(self, output_path: str, width: int, height: int, fps: int, fourcc_str: Optional[str] = None):
        """根据 OS 和配置设置视频写入器"""
        if not output_path:
            return None

        if fourcc_str is None:
            if os.name == "nt":
                fourcc_str = self.config.get("video.encoders.windows", default="mp4v")
            else:
                fourcc_str = self.config.get("video.encoders.linux", default="mp4v")
        
        try:
            fourcc_code = cv2.VideoWriter_fourcc(*fourcc_str)
            webcam_fps = self.config.get("video.webcam_fps", default=30.0)
            target_fps = fps if not self.is_webcam else webcam_fps
            self.out = cv2.VideoWriter(output_path, fourcc_code, target_fps, (width, height))
            return self.out
        except Exception as e:
            logger.warning(f"无法创建视频写入器: {e}")
            return None

    def release(self):
        """释放所有 OpenCV 资源"""
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        cv2.destroyAllWindows()

class QueuedVideoStreamHandler(VideoStreamHandler):
    """
    [高并发增强] 生产者-消费者模式视频流处理器。
    通过后台线程预读帧到队列，解决 I/O 阻塞主推理循环的问题。
    """
    
    def __init__(self, config_manager, path_helper, queue_size: int = 128):
        super().__init__(config_manager, path_helper)
        self.frame_queue = queue.Queue(maxsize=queue_size)
        self.stop_event = threading.Event()
        self.read_thread = None
        self.last_frame = None
        self.is_running = False

    def start_reading(self, video_path: str):
        """启动后台读取线程"""
        self.open_source(video_path)
        self.is_running = True
        self.read_thread = threading.Thread(target=self._read_worker, daemon=True)
        self.read_thread.start()
        logger.info(f"[QueuedVideoStreamHandler] 异步读取线程已启动: {video_path}")

    def _read_worker(self):
        """后台读取工作循环 (🔴 增强：引入自适应背压逻辑)"""
        while not self.stop_event.is_set():
            if self.cap and self.cap.isOpened():
                # 背压检测：如果队列积压严重（超过 80%），则主动 Sleep 降低 CPU/内存压力
                fill_rate = self.frame_queue.qsize() / self.frame_queue.maxsize
                if fill_rate > 0.8:
                    time.sleep(0.01 if self.is_webcam else 0.05) # 实时流微调，文件流重调
                
                ret, frame = self.cap.read()
                if not ret:
                    logger.info("视频读取结束或中断")
                    self.is_running = False
                    break
                
                # 如果是实时流（摄像头/RTSP），当队列满时直接丢弃最老的一帧，保证低延迟
                if self.is_webcam and self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                try:
                    # 对于非实时流，put 会在队列满时阻塞，天然形成反压
                    self.frame_queue.put(frame, timeout=2.0)
                except queue.Full:
                    logger.warning("[Backpressure] 视频帧队列溢出，跳帧中...")
                    continue
            else:
                time.sleep(0.1)

    def read_frame(self) -> Tuple[bool, Optional[Any]]:
        """从队列中获取一帧"""
        try:
            frame = self.frame_queue.get(timeout=2.0)
            return True, frame
        except queue.Empty:
            return False, None

    def release(self):
        """释放资源并停止线程"""
        self.stop_event.set()
        if self.read_thread:
            self.read_thread.join(timeout=1.0)
        super().release()
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        logger.info("[QueuedVideoStreamHandler] 异步处理器已释放")
