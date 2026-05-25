import builtins
import sys
import types

from yolov8.core import cluster_discovery_engine, cluster_task_engine
from yolov8.optimization.tinynas_engine import TinyNASEngine
from yolov8.utils.common.dependency_doctor import DependencyDoctor


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))


def test_tinynas_hardware_detection_logs_torch_probe_failure(monkeypatch, caplog):
    class _BrokenCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("cuda probe failed")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=_BrokenCuda()))
    caplog.set_level("DEBUG", logger="yolov8.optimization.tinynas_engine")

    engine = object.__new__(TinyNASEngine)

    assert engine._detect_hardware() == "GENERIC_CPU"
    assert "hardware detection skipped" in caplog.text


def test_cluster_local_stats_logs_psutil_and_nvml_failures(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(cluster_discovery_engine, "logger", fake_logger)

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(
            cpu_percent=lambda interval=None: (_ for _ in ()).throw(RuntimeError("psutil failed")),
            virtual_memory=lambda: types.SimpleNamespace(percent=1.0),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        types.SimpleNamespace(nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("nvml failed"))),
    )

    stats = cluster_discovery_engine._collect_local_stats()

    assert stats["cpu_pct"] == 0.0
    assert stats["gpu_name"] == "N/A"
    messages = [call[0] for call in fake_logger.debug_calls]
    assert any("psutil local stats unavailable" in message for message in messages)
    assert any("NVML GPU stats unavailable" in message for message in messages)
    assert all(call[2].get("exc_info") for call in fake_logger.debug_calls)


def test_cluster_recv_msg_logs_decode_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(cluster_task_engine, "logger", fake_logger)

    class _Socket:
        def recv(self, _size):
            raise RuntimeError("socket read failed")

    assert cluster_task_engine._recv_msg(_Socket()) is None
    assert any("failed to receive message" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_dependency_doctor_container_detection_logs_cgroup_failure(monkeypatch, caplog):
    monkeypatch.setattr("os.path.exists", lambda _path: False)

    def _open(*_args, **_kwargs):
        raise OSError("cgroup unavailable")

    monkeypatch.setattr(builtins, "open", _open)
    caplog.set_level("DEBUG", logger="yolov8.utils.common.dependency_doctor")

    doctor = object.__new__(DependencyDoctor)

    assert doctor._detect_container() is False
    assert "container detection via cgroup skipped" in caplog.text
