"""yolov8/plugins/gesture_engine.py — 由插件智能体维护"""
from yolov8.plugins import BasePlugin, PluginNotAvailable
from yolov8.plugins.gesture_backends import MediaPipeTasksHandTracker
from yolov8.utils.common.env_config import ConfigManager
from PySide6.QtCore import QThread, Signal
import logging

logger = logging.getLogger(__name__)


class GestureEngine(QThread):
    """
    手势识别引擎，继承 QThread 在后台持续捕获手势。
    检测到手势时通过 Signal 通知 GUI 或主核心程序，严禁直接调用任何包外处理逻辑。
    """

    # QT 信号槽绑定点：发散向外的映射
    gesture_detected = Signal(str)   # 发送手势名称的字符串形式
    action_triggered = Signal(str)   # 发送根据映射表被翻译后的操作字符串
    runtime_error = Signal(str)

    def __init__(self, cfg: ConfigManager = None) -> None:
        super().__init__()
        if cfg is None:
            try:
                from yolov8.utils.common.env_config import get_config_manager
                cfg = get_config_manager()
            except Exception as exc:
                logger.warning("[GestureEngine] Failed to load global configuration: %s", exc)
        self.cfg = cfg
        self._enabled = False

        self._is_enabled = bool(self._require_config("plugins.gesture.enabled"))
        self._camera_index = int(self._require_config("plugins.gesture.camera_index"))
        self._sensitivity = float(self._require_config("plugins.gesture.sensitivity"))
        self._tracking_sensitivity = float(
            self._require_config("plugins.gesture.tracking_sensitivity")
        )
        self._max_num_hands = int(self._require_config("plugins.gesture.max_num_hands"))
        self._model_path = str(self._require_config("plugins.gesture.model_path"))
        self._model_url = str(self._require_config("plugins.gesture.model_url"))
        self._model_sha256 = str(self._require_config("plugins.gesture.model_sha256"))
        self._auto_download_model = bool(
            self._require_config("plugins.gesture.auto_download_model")
        )
        self._download_timeout_sec = float(
            self._require_config("plugins.gesture.download_timeout_sec")
        )
        self._download_chunk_bytes = int(
            self._require_config("plugins.gesture.download_chunk_bytes")
        )
        self._gesture_map = dict(self._require_config("plugins.gesture.gesture_map"))
        self._debounce_frames = int(self._require_config("plugins.gesture.debounce_frames"))
        self._sleep_ms = int(self._require_config("plugins.gesture.thread_sleep_ms"))
        self._stop_timeout_ms = int(self._require_config("plugins.gesture.stop_timeout_ms"))
        self._stop_flag     = False
        self._validate_config()

    def _require_config(self, key: str):
        value = self.cfg.get(key, None)
        if value is None:
            raise ValueError(f"缺少手势插件配置项: {key}")
        return value

    def _validate_config(self) -> None:
        if self._max_num_hands <= 0:
            raise ValueError("plugins.gesture.max_num_hands 必须大于 0")
        for key, value in {
            "plugins.gesture.sensitivity": self._sensitivity,
            "plugins.gesture.tracking_sensitivity": self._tracking_sensitivity,
        }.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{key} 必须在 0 到 1 之间")
        positive_values = {
            "plugins.gesture.debounce_frames": self._debounce_frames,
            "plugins.gesture.thread_sleep_ms": self._sleep_ms,
            "plugins.gesture.stop_timeout_ms": self._stop_timeout_ms,
        }
        invalid = [key for key, value in positive_values.items() if value <= 0]
        if invalid:
            raise ValueError(f"手势插件配置必须大于 0: {', '.join(invalid)}")

    @property
    def is_running(self) -> bool:
        return self._enabled

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def start(self) -> None:
        """启动手势识别线程"""
        if not self._is_enabled:
            logger.info("手势引擎在启动时发现未在配置文件中标记开机自启。跳过装载。")
            return
        if self.isRunning():
            logger.debug("手势识别线程已在运行")
            return

        try:
            import mediapipe as mp # noqa: F401
            import cv2             # noqa: F401
        except ImportError as e:
            raise PluginNotAvailable(
                f"手势识别依赖库组装失败：{e}。尝试使用该插件请安装 `pip install mediapipe opencv-python`"
            ) from e

        self._enabled = True
        self._stop_flag = False

        # 激活 QT 线程
        logger.info(f"手势守护进程已被唤醒 [摄像头频道: {self._camera_index}]")
        QThread.start(self)

    def stop(self) -> None:
        """打断循环标签并等待引擎停转"""
        self._stop_flag = True
        if not self.isRunning():
            self._enabled = False
            return
        if self.wait(int(self._stop_timeout_ms)):
            self._enabled = False
        else:
            logger.warning("手势识别线程未能在 %d ms 内停止", self._stop_timeout_ms)

    def run(self) -> None:
        """QThread 主体：死循环阻塞式分析摄像头并将动作通过 Signal 泵入前端总线"""
        cap = None
        hands = None
        try:
            import cv2

            cap = cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                message = f"无法打开用于手势检测的设备 {self._camera_index}"
                logger.warning(message)
                self.runtime_error.emit(message)
                return

            hands = MediaPipeTasksHandTracker(
                model_path=self._model_path,
                max_num_hands=int(self._max_num_hands),
                detection_confidence=float(self._sensitivity),
                tracking_confidence=float(self._tracking_sensitivity),
                model_url=self._model_url,
                model_sha256=self._model_sha256,
                auto_download=self._auto_download_model,
                download_timeout_sec=self._download_timeout_sec,
                download_chunk_bytes=self._download_chunk_bytes,
            )

            # 加入一个简单的帧状态计数器防止一个动作被无限频率发射
            last_gesture = None
            consecutive_frames = 0

            while not self._stop_flag:
                try:
                    ret, frame = cap.read()
                    if not ret:
                        message = f"手势摄像头 {self._camera_index} 画面读取失败"
                        logger.warning(message)
                        self.runtime_error.emit(message)
                        break

                    # 返回我们目前分析出的字符串意图
                    gesture = self._recognize(frame, hands)

                    # 防抖控制（只当连看五帧同类型手势在发脉冲）
                    if gesture and gesture == last_gesture:
                        consecutive_frames += 1
                    else:
                        consecutive_frames = 0
                        last_gesture = gesture

                    if consecutive_frames == self._debounce_frames:
                        logger.debug(f">> 识别确定手势动作：{gesture}")
                        self.gesture_detected.emit(gesture)

                        # 取出预设在 config 中的命令执行代号并广播出去
                        action = self._gesture_map.get(gesture)
                        if action:
                            self.action_triggered.emit(action)

                except Exception as loop_e:
                    logger.warning(f"单个手势计算帧发送异常: {loop_e}")

                # 给 QT 主循环切片休息时间
                self.msleep(self._sleep_ms)

        except Exception as e:
            message = f"手势识别线程异常: {e}"
            logger.error(message, exc_info=True)
            self.runtime_error.emit(message)
        finally:
            try:
                if cap is not None:
                    cap.release()
                if hands is not None:
                    hands.close()
            except Exception:
                logger.debug("手势资源释放失败", exc_info=True)
            self._enabled = False

    def _recognize(self, frame, hands) -> str | None:
        """读取关键点计算拓扑结构推导出指定语义模型"""
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None

        # 获取第一只手的 21 个空间节点
        landmarks = results.multi_hand_landmarks[0].landmark

        if len(landmarks) < 21:
            return None

        # 使用指尖与近端指间关节的相对位置，减少手掌大小对结果的影响。
        thumb_tip = landmarks[4].y
        thumb_joint = landmarks[3].y
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        fingers_folded = all(landmarks[tip].y > landmarks[joint].y for tip, joint in finger_pairs)
        fingers_extended = all(landmarks[tip].y < landmarks[joint].y for tip, joint in finger_pairs)

        is_thumbs_up = thumb_tip < thumb_joint and fingers_folded
        is_thumbs_down = thumb_tip > thumb_joint and fingers_folded
        is_open_palm = fingers_extended

        if is_thumbs_up:
            return "thumbs_up"
        if is_thumbs_down:
            return "thumbs_down"
        if is_open_palm:
            return "open_palm"
             
        return None


BasePlugin.register(GestureEngine)
GesturePlugin = GestureEngine
