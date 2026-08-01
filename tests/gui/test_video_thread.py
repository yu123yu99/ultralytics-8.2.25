import pytest
import numpy as np

from yolov8.gui.core import video_thread as video_thread_module
from yolov8.gui.core.video_thread import VideoThread

@pytest.fixture
def video_thread(qtbot):
    """
    提供一个初始化的 VideoThread 实例，
    利用 pytest-qt 的 qtbot 将其生命周期纳入管理。
    """
    # 这里我们使用一个极轻量的空模型/假路径，
    # 实际测试中如果不打算真正加载 YOLO，可以 mock 掉 ultralytics.YOLO
    thread = VideoThread()
    # 缩短重连延迟以加速测试
    thread._reconnect_delay = 0.1 
    yield thread
    if thread.isRunning():
        thread.stop()
        thread.wait(2000)

def test_video_thread_initial_state(video_thread):
    """测试 VideoThread 的初始状态"""
    assert video_thread._running is False
    assert video_thread._show_frames is True
    assert video_thread.source == "0"

def test_video_thread_set_show_frames(video_thread):
    """测试条件渲染开关"""
    video_thread.set_show_frames(False)
    assert video_thread._show_frames is False
    video_thread.set_show_frames(True)
    assert video_thread._show_frames is True

def test_video_thread_stop_is_non_blocking(video_thread, qtbot):
    """验证 stop() 方法本身绝对不能是阻塞的"""
    # 模拟启动标志
    video_thread._running = True
    
    # 调用 stop()，如果它内部有 wait(3000)，这里耗时会很久
    # 我们用一个极短的 timeout 断言它必须瞬间返回
    with qtbot.waitSignal(video_thread.finished, timeout=1000, raising=False):
        video_thread.stop()
    
    # 标志位应该被瞬间置为 False
    assert video_thread._running is False


def test_video_thread_releases_partial_engine_when_model_load_fails(
    video_thread,
    monkeypatch,
):
    from yolov8.core import hardware_watchdog

    class FakeWatchdog:
        def start(self):
            return None

    class FakeEngine:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True

    engine = FakeEngine()

    def fail_load():
        video_thread._engine = engine
        video_thread._model = object()
        video_thread._active_model_path = "partial.pt"
        raise RuntimeError("model load failed")

    monkeypatch.setattr(
        hardware_watchdog.HardwareWatchdog,
        "instance",
        classmethod(lambda _cls: FakeWatchdog()),
    )
    monkeypatch.setattr(video_thread, "load_model", fail_load)
    errors = []
    statuses = []
    video_thread.error_occurred.connect(errors.append)
    video_thread.status_changed.connect(statuses.append)

    video_thread.run()

    assert engine.released is True
    assert video_thread._running is False
    assert video_thread._engine is None
    assert video_thread._model is None
    assert video_thread.active_model_path == ""
    assert statuses == ["Running", "Error"]
    assert errors == ["模型加载失败：model load failed"]


def test_video_thread_releases_stream_and_engine_when_source_start_fails(
    video_thread,
    monkeypatch,
):
    from yolov8.core import hardware_watchdog, rtsp_stream_manager

    class FakeWatchdog:
        def start(self):
            return None

    class FakeEngine:
        def __init__(self):
            self.model = object()
            self.released = False

        def release(self):
            self.released = True

    class FakeStreamManager:
        instance = None

        def __init__(self, _config):
            self.stop_calls = 0
            FakeStreamManager.instance = self

        def add_stream(self, **_kwargs):
            return None

        def start_stream(self, _channel_id):
            return False

        def get_status(self):
            return [
                {
                    "channel_id": "gui_main_channel",
                    "error_msg": "camera open failed",
                }
            ]

        def stop_all(self):
            self.stop_calls += 1

    engine = FakeEngine()

    def load_model():
        video_thread._engine = engine
        video_thread._model = engine.model
        video_thread._active_model_path = "model.pt"

    monkeypatch.setattr(
        hardware_watchdog.HardwareWatchdog,
        "instance",
        classmethod(lambda _cls: FakeWatchdog()),
    )
    monkeypatch.setattr(rtsp_stream_manager, "RTSPStreamManager", FakeStreamManager)
    monkeypatch.setattr(video_thread, "load_model", load_model)
    errors = []
    statuses = []
    video_thread.error_occurred.connect(errors.append)
    video_thread.status_changed.connect(statuses.append)

    video_thread.run()

    assert FakeStreamManager.instance is not None
    assert FakeStreamManager.instance.stop_calls == 1
    assert engine.released is True
    assert video_thread._running is False
    assert video_thread._rtsp_manager is None
    assert video_thread._engine is None
    assert video_thread._model is None
    assert video_thread.active_model_path == ""
    assert statuses == ["Running", "Error"]
    assert errors and "camera open failed" in errors[0]


def test_video_thread_reports_image_failure_and_releases_engine(
    video_thread,
    monkeypatch,
):
    from yolov8.core import hardware_watchdog

    class FakeWatchdog:
        def start(self):
            return None

    class FakeEngine:
        def __init__(self):
            self.model = object()
            self.released = False

        def release(self):
            self.released = True

    engine = FakeEngine()

    def load_model():
        video_thread._engine = engine
        video_thread._model = engine.model
        video_thread._active_model_path = "model.pt"

    monkeypatch.setattr(
        hardware_watchdog.HardwareWatchdog,
        "instance",
        classmethod(lambda _cls: FakeWatchdog()),
    )
    monkeypatch.setattr(video_thread, "load_model", load_model)
    monkeypatch.setattr(video_thread_module.cv2, "imread", lambda _source: None)
    video_thread.set_source("missing.jpg")
    errors = []
    statuses = []
    video_thread.error_occurred.connect(errors.append)
    video_thread.status_changed.connect(statuses.append)

    video_thread.run()

    assert engine.released is True
    assert video_thread._running is False
    assert video_thread._engine is None
    assert video_thread._model is None
    assert video_thread.active_model_path == ""
    assert statuses == ["Running", "Error"]
    assert errors == ["图片推理错误：Unable to read image source: missing.jpg"]


def test_video_thread_update_params(video_thread):
    """验证运行时参数更新机制"""
    video_thread.update_params(conf=0.8, iou=0.6)
    assert video_thread.conf == 0.8
    assert video_thread.iou == 0.6


def test_video_thread_records_pending_model_reload(video_thread):
    video_thread.request_model_reload("yolov8/weights/runtime_best.pt")

    assert video_thread.pending_model_path == "yolov8/weights/runtime_best.pt"


def test_video_thread_uses_injected_engine_factory(qtbot, monkeypatch):
    del qtbot
    created_with = []

    class Engine:
        model = object()
        active_model_path = "selected.pt"
        active_backend = "pytorch"
        active_backend_device = "cpu"

        def load_model(self):
            return None

    engine = Engine()
    thread = VideoThread(
        engine_factory=lambda received: created_with.append(received) or engine
    )
    config = thread._config
    monkeypatch.setattr(thread, "_update_backend_status", lambda *_args: None)

    thread.load_model()

    assert created_with == [config]
    assert thread._engine is engine
    assert thread.active_model_path == "selected.pt"


def test_video_thread_applies_pending_backend_policy_reload(video_thread, monkeypatch):
    class ActiveEngine:
        def __init__(self):
            self.model = object()
            self.released = False

        def release(self):
            self.released = True

    class CandidateEngine:
        def __init__(self):
            self.model = object()
            self.active_model_path = "production.pt"
            self.active_backend_device = "cpu"
            self.load_calls = []

        def load_model(self):
            self.load_calls.append(None)
            self.active_model_path = "emergency_openvino"

    active_engine = ActiveEngine()
    candidate_engine = CandidateEngine()
    emitted = []
    video_thread._engine = active_engine
    video_thread._model = active_engine.model
    video_thread._active_model_path = "production.pt"
    video_thread._engine_factory = lambda _config: candidate_engine
    monkeypatch.setattr(
        video_thread,
        "_update_backend_status",
        lambda *_args: setattr(
            video_thread,
            "_backend_status",
            {
                "backend": "openvino",
                "device": "cpu",
                "model_path": candidate_engine.active_model_path,
                "admission": "emergency",
                "acceptance": "passed",
                "degraded": True,
            },
        ),
    )
    video_thread.backend_policy_reload_succeeded.connect(emitted.append)

    video_thread.request_backend_policy_reload()
    assert video_thread.backend_policy_reload_pending is True
    video_thread._apply_pending_backend_policy_reload()

    assert candidate_engine.load_calls == [None]
    assert video_thread.backend_policy_reload_pending is False
    assert video_thread._engine is candidate_engine
    assert video_thread.active_model_path == "emergency_openvino"
    assert active_engine.released is True
    assert emitted[0]["backend"] == "openvino"
    assert emitted[0]["reload_elapsed_ms"] >= 0.0


def test_video_thread_failed_policy_reload_preserves_active_engine(video_thread):
    class ActiveEngine:
        def __init__(self):
            self.model = object()
            self.released = False

        def release(self):
            self.released = True

    class CandidateEngine:
        def __init__(self):
            self.released = False

        def load_model(self):
            raise RuntimeError("policy reload boom")

        def release(self):
            self.released = True

    active_engine = ActiveEngine()
    candidate_engine = CandidateEngine()
    previous_status = {
        "backend": "openvino",
        "device": "cpu",
        "model_path": "emergency_openvino",
        "admission": "emergency",
        "acceptance": "failed",
        "degraded": True,
    }
    failures = []
    video_thread._engine = active_engine
    video_thread._model = active_engine.model
    video_thread._active_model_path = "emergency_openvino"
    video_thread._backend_status = previous_status
    video_thread._engine_factory = lambda _config: candidate_engine
    video_thread.backend_policy_reload_failed.connect(failures.append)

    video_thread.request_backend_policy_reload()
    video_thread._apply_pending_backend_policy_reload()

    assert failures == ["policy reload boom"]
    assert video_thread.backend_policy_reload_pending is False
    assert video_thread._engine is active_engine
    assert video_thread._model is active_engine.model
    assert video_thread.active_model_path == "emergency_openvino"
    assert video_thread.backend_status == previous_status
    assert active_engine.released is False
    assert candidate_engine.released is True


def test_video_thread_runtime_integrations_can_be_disabled(video_thread):
    video_thread.set_runtime_integrations_enabled(False)

    assert video_thread._runtime_integrations_enabled is False


def test_video_thread_reads_source_packet_metadata(video_thread):
    frame = np.zeros((2, 3, 3), dtype=np.uint8)

    class Manager:
        def get_frame_packet(self, channel_id, copy):
            assert (channel_id, copy) == ("camera", True)
            return frame, "session", 7, 12.5

    packet = video_thread._read_stream_packet(Manager(), "camera")

    assert packet[0] is frame
    assert packet[1:] == ("session", 7, 12.5)


def test_video_thread_falls_back_for_invalid_packet_reader(video_thread):
    frame = np.ones((2, 3, 3), dtype=np.uint8)

    class Manager:
        def get_frame_packet(self, _channel_id, copy):
            assert copy is True
            return object()

        def get_frame(self, _channel_id, copy):
            assert copy is True
            return frame

    packet = video_thread._read_stream_packet(Manager(), "camera")

    assert packet[0] is frame
    assert packet[1:] == ("", 0, 0.0)


def test_video_thread_applies_pending_model_reload(video_thread):
    class _Engine:
        def __init__(self):
            self.loaded = []
            self.model = object()

        def load_model(self, model_path):
            self.loaded.append(model_path)

    engine = _Engine()
    succeeded = []
    video_thread._engine = engine
    video_thread._active_model_path = "yolov8/weights/old.pt"
    video_thread.model_reload_succeeded.connect(succeeded.append)
    video_thread.request_model_reload("yolov8/weights/runtime_best.pt")

    video_thread._apply_pending_model_reload()

    assert engine.loaded == ["yolov8/weights/runtime_best.pt"]
    assert succeeded == ["yolov8/weights/runtime_best.pt"]
    assert video_thread.active_model_path == "yolov8/weights/runtime_best.pt"
    assert video_thread.pending_model_path == ""
    assert video_thread._model is engine.model


def test_video_thread_failed_model_reload_restores_previous_model(video_thread):
    class _Engine:
        def __init__(self):
            self.loaded = []
            self.model = "model:yolov8/weights/old.pt"

        def load_model(self, model_path):
            self.loaded.append(model_path)
            if model_path == "yolov8/weights/broken.pt":
                raise RuntimeError("load boom")
            self.model = f"model:{model_path}"

    engine = _Engine()
    failed = []
    video_thread._engine = engine
    video_thread._model = engine.model
    video_thread._active_model_path = "yolov8/weights/old.pt"
    video_thread.model_reload_failed.connect(
        lambda requested, restored, error: failed.append((requested, restored, error))
    )
    video_thread.request_model_reload("yolov8/weights/broken.pt")

    video_thread._apply_pending_model_reload()

    assert engine.loaded == [
        "yolov8/weights/broken.pt",
        "yolov8/weights/old.pt",
    ]
    assert video_thread.active_model_path == "yolov8/weights/old.pt"
    assert video_thread.pending_model_path == ""
    assert video_thread._model == "model:yolov8/weights/old.pt"
    assert failed == [
        ("yolov8/weights/broken.pt", "yolov8/weights/old.pt", "load boom")
    ]


def test_video_thread_loads_shared_alert_engine_once(video_thread, monkeypatch):
    class FakeAlertEngine:
        def __init__(self):
            self.load_count = 0

        def load_rules(self):
            self.load_count += 1

    engine = FakeAlertEngine()
    monkeypatch.setattr(
        video_thread_module.AlertRuleEngine,
        "instance",
        classmethod(lambda _cls: engine),
    )

    assert video_thread._get_alert_engine() is engine
    assert video_thread._get_alert_engine() is engine
    assert engine.load_count == 1


def test_video_thread_buffers_frame_only_for_existing_nvr(video_thread, monkeypatch):
    frames = []

    class FakeNVR:
        def push_frame(self, frame):
            frames.append(frame.copy())

    existing = [None]
    monkeypatch.setattr(
        video_thread_module.NVRClipper,
        "existing_instance",
        classmethod(lambda _cls: existing[0]),
    )
    frame = np.full((4, 4, 3), 9, dtype=np.uint8)

    video_thread._buffer_nvr_frame(frame)
    existing[0] = FakeNVR()
    video_thread._buffer_nvr_frame(frame)

    assert len(frames) == 1
    assert np.array_equal(frames[0], frame)


def test_single_image_source_uses_shared_alert_and_evidence_pipeline(
    video_thread,
    monkeypatch,
):
    from yolov8.core.autonomous_mlops import AutonomousMLOps

    class Boxes:
        cls = np.array([0])
        conf = np.array([0.9])
        xyxy = np.array([[2.0, 4.0, 10.0, 12.0]])
        id = None

        def __len__(self):
            return 1

    class Result:
        boxes = Boxes()
        names = {0: "person"}

    class InferenceEngine:
        model = object()

        def predict_raw(self, *_args, **_kwargs):
            return [Result()]

    class AlertEngine:
        def __init__(self):
            self.calls = []

        def evaluate(self, detections, cam_id):
            self.calls.append((detections, cam_id))
            return []

    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    buffered = []
    emitted = []
    stats = []
    mlops_batches = []
    alert_engine = AlertEngine()
    video_thread._engine = InferenceEngine()
    video_thread._alert_engine = alert_engine
    video_thread.set_show_frames(False)
    video_thread.detections_ready.connect(
        lambda _frame, detections: emitted.append(detections)
    )
    video_thread.stats_updated.connect(stats.append)
    monkeypatch.setattr(video_thread_module.cv2, "imread", lambda _source: frame.copy())
    monkeypatch.setattr(
        video_thread,
        "_buffer_nvr_frame",
        lambda item: buffered.append(item.copy()),
    )
    monkeypatch.setattr(
        AutonomousMLOps,
        "existing_instance",
        classmethod(
            lambda _cls: type(
                "FakeMLOps",
                (),
                {"record_batch_conf": lambda _self, values: mlops_batches.append(values)},
            )()
        ),
    )

    video_thread._run_single_image_source("image.jpg", 0.25, 0.45, 640)

    assert len(buffered) == 1
    assert emitted[0][0]["bbox"] == [2.0, 4.0, 10.0, 12.0]
    detections, camera_id = alert_engine.calls[0]
    assert camera_id == 0
    assert detections[0]["bbox"] == [0.05, 0.2, 0.25, 0.6]
    assert stats[0]["confidences"] == [0.9]
    assert mlops_batches == [[0.9]]
