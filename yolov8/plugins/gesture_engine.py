"""yolov8/plugins/gesture_engine.py — 由插件智能体维护"""
from yolov8.plugins import BasePlugin, PluginNotAvailable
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

    def __init__(self, cfg: ConfigManager = None) -> None:
        super().__init__()
        if cfg is None:
            try:
                from yolov8.utils.common.env_config import get_config_manager
                cfg = get_config_manager()
            except Exception:
                pass
        self.cfg = cfg
        self._enabled = False
        
        self._is_enabled    = self.cfg.get("plugins.gesture.enabled", False)
        self._camera_index  = self.cfg.get("plugins.gesture.camera_index", 0)
        self._sensitivity   = self.cfg.get("plugins.gesture.sensitivity", 0.7)
        self._gesture_map   = self.cfg.get("plugins.gesture.gesture_map", {})
        self._debounce_frames = self.cfg.get("plugins.gesture.debounce_frames", 5)
        self._sleep_ms      = self.cfg.get("plugins.gesture.thread_sleep_ms", 30)
        self._stop_flag     = False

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
        self.wait(timeout=3000)
        self._enabled = False

    def run(self) -> None:
        """QThread 主体：死循环阻塞式分析摄像头并将动作通过 Signal 泵入前端总线"""
        try:
            import cv2
            import mediapipe as mp
            
            cap = cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                logger.warning(f"无法打开用于手势检测的设备 {self._camera_index}")
                return
                
            # 设定手部解析管道
            hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,         # 只识别一只主导手避免抖动
                min_detection_confidence=self._sensitivity,
                min_tracking_confidence=0.5
            )
        except Exception as e:
            logger.error(f"手势引擎环境装载失败: {e}")
            return
             
        try:
            # 加入一个简单的帧状态计数器防止一个动作被无限频率发射
            last_gesture = None
            consecutive_frames = 0
            
            while not self._stop_flag:
                try:
                    ret, frame = cap.read()
                    if not ret:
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
            logger.error(f"手势守卫线程遭受致命中断: {e}", exc_info=True)
        finally:
            try:
                cap.release()
                hands.close()
            except Exception: pass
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
        
        # [特征设计]
        # 判断大拇指 y 坐标和其余手指的拓扑关系
        thumb_tip = landmarks[4].y
        index_tip = landmarks[8].y
        middle_tip = landmarks[12].y
        ring_tip = landmarks[16].y
        pinky_tip = landmarks[20].y
        
        thumb_mcp = landmarks[2].y
        
        # 当只有大拇指伸出且指尖朝上
        is_thumbs_up = (thumb_tip < thumb_mcp) and (index_tip > thumb_mcp) and (middle_tip > thumb_mcp)
        # 当所有手指散开发射
        is_open_palm = (thumb_tip < landmarks[0].y) and (index_tip < landmarks[5].y) and (middle_tip < landmarks[9].y) and (pinky_tip < landmarks[17].y)
        
        # 这是只是一个为了展示而使用的大致估计方式，真正业务往往采用距离算法。这里演示为主：
        if is_thumbs_up:
             return "thumbs_up"
        if is_open_palm:
             return "open_palm"
             
        return None


BasePlugin.register(GestureEngine)
GesturePlugin = GestureEngine
