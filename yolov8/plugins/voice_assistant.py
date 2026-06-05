"""yolov8/plugins/voice_assistant.py — 由插件智能体维护"""
from abc import ABCMeta
from yolov8.plugins import BasePlugin, PluginNotAvailable
from yolov8.utils.common.env_config import ConfigManager
import logging

try:
    from PyQt6.QtCore import QThread, pyqtSignal
    PYQT_AVAILABLE = True
except ImportError:
    import threading
    PYQT_AVAILABLE = False

    class QThread(threading.Thread):
        def __init__(self, parent=None):
            super().__init__(daemon=True)
        def wait(self, timeout=None):
            if self.is_alive():
                self.join(timeout=timeout/1000.0 if timeout else None)

    class pyqtSignal:
        def __init__(self, *args, **kwargs):
            self._callbacks = []
        def connect(self, cb):
            self._callbacks.append(cb)
        def emit(self, *args, **kwargs):
            for cb in self._callbacks:
                try:
                    cb(*args, **kwargs)
                except Exception:
                    pass

logger = logging.getLogger(__name__)


class VoiceAssistantMeta(ABCMeta, type(QThread)):
    pass


def get_voice_assistant(*args, **kwargs):
    """获取语音助手实例的存根函数，用于兼容旧导入"""
    return None


class VoiceAssistantPlugin(BasePlugin, QThread, metaclass=VoiceAssistantMeta):
    """
    智能语音助理触发台。
    在独立的监听线程等待语音关键词。触发之后将识别文本派发至后端.
    """
    
    # 唤醒确认反馈（比如用来发出 “滴” 提示音，或是告知外部切换 UI 状态）
    assistant_woken = pyqtSignal()
    # 当听到并成功转录某句话后丢出的完整文字串
    command_recognized = pyqtSignal(str)

    def __init__(self, cfg: ConfigManager = None) -> None:
        if cfg is None:
            try:
                from yolov8.utils.common.env_config import get_config_manager
                cfg = get_config_manager()
            except Exception:
                pass
        BasePlugin.__init__(self, cfg)
        QThread.__init__(self)
        
        self._is_enabled  = self.cfg.get("plugins.voice_assistant.enabled", False)
        self._wake_word   = self.cfg.get("plugins.voice_assistant.wake_word", "小牛")
        self._asr_backend = self.cfg.get("plugins.voice_assistant.asr_backend", "whisper")
        self._listen_timeout = float(self.cfg.get("plugins.voice_assistant.listen_timeout", 2.0))
        self._phrase_time_limit = float(self.cfg.get("plugins.voice_assistant.phrase_time_limit", 5.0))
        self._stop_flag   = False
        
        self._recognizer = None
        self._mic = None

    def start(self) -> None:
        if not self._is_enabled:
            logger.info("语音助理（ASR）目前处于系统禁用状态。退出环境装备。")
            return
            
        try:
            import speech_recognition as sr # noqa: F401
        except ImportError as e:
            raise PluginNotAvailable(
                f"唤醒助理需要的录音套件不齐全：{e}。如需开启该组件请检查环境（pip install SpeechRecognition PyAudio）"
            ) from e
            
        self._enabled = True
        self._stop_flag = False
        logger.info(f"智能语音接线员已上线！期待的防区唤醒词为：【{self._wake_word}】")
        QThread.start(self)

    def stop(self) -> None:
        self._stop_flag = True
        self.wait(timeout=3000)
        self._enabled = False

    def run(self) -> None:
        """主录音与识别循环"""
        try:
            import speech_recognition as sr
            # 🔴 架构与品控修复：跨线程（C 层）资源对象严禁在外部主线程实例化！
            # 必须在 run (自身的真正工作线程空间) 中完成麦克风的实例化绑定。
            self._recognizer = sr.Recognizer()
            self._mic = sr.Microphone()
            
            # 调整基准底噪，校准持续时间1秒
            with self._mic as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=1.0)
                
            while not self._stop_flag:
                with self._mic as source:
                    # 获取简短分段片段的数据。超时由配置决定。为保证停止标志生效不能无限 block。
                    try:
                        audio = self._recognizer.listen(source, timeout=self._listen_timeout, phrase_time_limit=self._phrase_time_limit)
                    except sr.WaitTimeoutError:
                        continue 
                        
                # 尝试对音频进行切分翻译
                try:
                    if self._asr_backend == "whisper":
                        # (简单演示: 对于 whisper_api / openai 等云端端点，或者本地载入 vosk)
                        # 这里受制于运行环境使用 google 免费端点兜底防止崩溃。
                        text = self._recognizer.recognize_google(audio, language="zh-CN")
                    else:
                        text = self._recognizer.recognize_sphinx(audio, language="zh-CN")
                        
                    text = text.strip()
                    if not text:
                         continue
                         
                    # 判断热词被囊括
                    if self._wake_word in text:
                         logger.info(f">> 被击中唤醒词 ({self._wake_word}) !")
                         self.assistant_woken.emit()
                         
                         clean_command = text.replace(self._wake_word, "").strip()
                         if clean_command:
                             # 如果除了热词还带了具体的句子，抛给路由核心或者是上层 GUI 事件去做分流处理
                             logger.debug(f">> 拆解并发出语音指令包裹： {clean_command}")
                             self.command_recognized.emit(clean_command)
                             
                except sr.UnknownValueError:
                    # 识别到了噪音没翻译出来，直接忽略掉不占用报错位
                    pass
                except sr.RequestError as e:
                    logger.error(f"语音请求远端后端识别出错: {e}")
                    
        except Exception as e:
            logger.error(f"语音助理线程遭遇致命崩溃: {e}", exc_info=True)
        finally:
            self._recognizer = None
            self._mic = None
            self._enabled = False
