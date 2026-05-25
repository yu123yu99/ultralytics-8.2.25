import builtins
import subprocess
import sys
import types
from pathlib import Path

from yolov8.utils import security as security_module
from yolov8.utils.device import hardware_info
from yolov8.utils.device.gpu_detector import GPUDetector
from yolov8.utils.device.jetson_detector import JetsonDetector
from yolov8.utils.device.raspberry_detector import RaspberryDetector
from yolov8.utils.prediction_cache import PredictionCache


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []
        self.warning_calls = []
        self.critical_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))

    def warning(self, message, *args, **kwargs):
        self.warning_calls.append((message, args, kwargs))

    def critical(self, message, *args, **kwargs):
        self.critical_calls.append((message, args, kwargs))


def test_prediction_cache_logs_failed_corrupt_file_cleanup(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    cache = PredictionCache(cache_dir=str(tmp_path), logger=fake_logger)
    key = cache._make_key("frame.jpg", conf=None, iou=None)
    cache._disk_path(key).write_bytes(b"not a pickle")

    def _unlink(_self, *_, **__):
        raise OSError("cannot remove")

    monkeypatch.setattr(Path, "unlink", _unlink)

    assert cache.get("frame.jpg") is None
    assert any("删除损坏缓存文件失败" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_security_layer_logs_persistent_key_failure_and_verify_exception(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(security_module, "logger", fake_logger)

    import yolov8.utils.cluster_security_manager as cluster_security_module

    class _BrokenClusterSecurityManager:
        def get_key(self):
            raise RuntimeError("db unavailable")

    monkeypatch.setattr(cluster_security_module, "cluster_security_manager", _BrokenClusterSecurityManager())

    layer = security_module.SecurityLayer()

    assert layer.key
    assert any("读取持久化集群密钥失败" in call[0] for call in fake_logger.debug_calls)
    assert layer.verify_message(None) is None
    assert any("消息签名验证失败" in call[0] for call in fake_logger.debug_calls)


def test_gpu_detector_logs_cuda_probe_failure(monkeypatch):
    fake_logger = _FakeLogger()

    class _Cuda:
        @staticmethod
        def is_available():
            raise RuntimeError("cuda unavailable")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=_Cuda()))

    detector = GPUDetector(logger=fake_logger)

    assert detector.is_this_device() is False
    assert any("GPU可用性检测失败" in call[0] for call in fake_logger.debug_calls)


def test_jetson_detector_logs_cuda_feature_probe_failure(monkeypatch):
    fake_logger = _FakeLogger()

    class _Cuda:
        @staticmethod
        def is_available():
            raise RuntimeError("cuda unavailable")

    monkeypatch.setattr("os.path.exists", lambda _path: False)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=_Cuda()))

    detector = JetsonDetector(logger=fake_logger)

    assert detector.is_this_device() is False
    assert any("Jetson CUDA特征检测失败" in call[0] for call in fake_logger.debug_calls)


def test_raspberry_detector_logs_feature_file_read_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr("os.path.exists", lambda _path: True)

    def _open(*_args, **_kwargs):
        raise OSError("device tree unavailable")

    monkeypatch.setattr(builtins, "open", _open)

    detector = RaspberryDetector(logger=fake_logger)

    assert detector.is_this_device() is False
    assert any("读取树莓派特征文件失败" in call[0] for call in fake_logger.debug_calls)


def test_hardware_info_logs_platform_processor_fallback_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(hardware_info, "logger", fake_logger)
    monkeypatch.setattr(hardware_info.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware_info.platform, "processor", lambda: (_ for _ in ()).throw(RuntimeError("processor failed")))
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: (_ for _ in ()).throw(RuntimeError("wmic failed")))

    info = hardware_info.get_cpu_info()

    assert info["brand"] == "Unknown"
    assert any("platform.processor" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True
