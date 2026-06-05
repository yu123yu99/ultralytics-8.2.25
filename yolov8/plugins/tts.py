"""yolov8/plugins/tts.py — 由插件智能体维护"""
from yolov8.plugins import BasePlugin, PluginNotAvailable
from yolov8.utils.common.env_config import ConfigManager
import logging

logger = logging.getLogger(__name__)


class TTSPlugin(BasePlugin):
    """
    文字转语音插件，用于播报检测结果。
    依赖缺失或手动未开启时以 PluginNotAvailable 优雅降级，绝不崩溃系统。
    """

    def __init__(self, cfg: ConfigManager = None) -> None:
        if cfg is None:
            try:
                from yolov8.utils.common.env_config import get_config_manager
                cfg = get_config_manager()
            except Exception:
                pass
        super().__init__(cfg)
        self._engine_name = self.cfg.get("plugins.tts.engine", "pyttsx3")
        self._rate   = self.cfg.get("plugins.tts.rate", 150)
        self._volume = self.cfg.get("plugins.tts.volume", 0.9)
        self._is_sys_enabled = self.cfg.get("plugins.tts.enabled", False)
        self._engine = None

    def start(self) -> None:
        """初始化 TTS 引擎，若依赖缺失则抛出 PluginNotAvailable"""
        if not self._is_sys_enabled:
            logger.info("TTS 插件已从配置文件级别主动禁用。")
            return
            
        try:
            if self._engine_name == "pyttsx3":
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate",   self._rate)
                self._engine.setProperty("volume", self._volume)
            else:
                 logger.warning(f"目前 TTS 不支持你填写的 {self._engine_name} 引擎。")
                 return
                 
            self._enabled = True
            logger.info(f"TTS 插件已启动（底层发声器：{self._engine_name}）")
        except ImportError as e:
            raise PluginNotAvailable(
                f"TTS 所需外接依赖树未挂载：{e}。如果需要请排查环境（例如: pip install pyttsx3）。"
            ) from e

    def stop(self) -> None:
        if self._engine:
            self._engine.stop()
        self._enabled = False

    def speak(self, text: str) -> None:
        """
        播报文本。若 TTS 未启动，自动尝试懒加载初始化。
        GUI 等上位控制台可以直接安全地调用盲发消息。
        """
        if not self._enabled or not self._engine:
            if self._is_sys_enabled and self._engine is None:
                try:
                    self.start()
                    if not self._enabled or not self._engine:
                        return
                except Exception as e:
                    logger.debug(f"TTS 懒加载启动失败: {e}")
                    return
            else:
                return
            
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except RuntimeError as e:
            # 个别系统并发请求 pyttsx3 可能会造成 EventLoop 重入，这里打日志降级
            logger.debug(f"TTS 发音排队冲突: {e}")
            pass

    def announce_detections(self, detections: list) -> None:
        """
        将检测结果列表聚合并转换为统一长句子的自然语言播报。
        输入：List[Dict]（InferenceEngine.predict() 的标准输出格式）
        """
        if not detections or not self._enabled:
            return
            
        # 统计各类别数量进行总结
        counts: dict = {}
        for det in detections:
            # 拿到类别标识
            name = det.get("class_name", "未知目标")
            counts[name] = counts.get(name, 0) + 1
            
        parts = [f"{v} 个 {k}" for k, v in counts.items()]
        text = "注意，画面内含有 " + "、".join(parts) + "。"
        
        self.speak(text)
