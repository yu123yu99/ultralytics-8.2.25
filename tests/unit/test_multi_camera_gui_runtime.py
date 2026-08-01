from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.gui.core.multi_camera_runtime import MultiCameraRuntime


class FakeConfig:
    def __init__(self, tmp_path):
        self.values = {
            "tracking.simple_tracker.iou_threshold": 0.1,
            "tracking.simple_tracker.max_age": 3,
            "tracking.simple_tracker.frame_rate": 10.0,
            "multi_camera.iou_threshold": 0.45,
            "multi_camera.frame_skip": 0,
            "nvr.clip_dir": str(tmp_path),
            "nvr.pre_sec": 1.0,
            "nvr.post_sec": 1.0,
            "nvr.fps": 10,
            "nvr.max_buffer_frames": 20,
            "nvr.worker_join_timeout_sec": 1.0,
            "nvr.sample_interval_sec": 0.01,
            "nvr.task_queue_maxsize": 8,
            "nvr.task_submit_timeout_sec": 0.01,
            "nvr.staging_dirname": ".staging",
            "nvr.staging_max_age_sec": 60.0,
            "nvr.concurrent_clip_tasks": 2,
        }

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeBox:
    def __init__(self, class_id, bbox):
        self.cls = np.array([class_id])
        self.conf = np.array([0.9])
        self.xyxy = np.array([bbox], dtype=float)
        self.xyxyn = np.array([[value / 20 for value in bbox]], dtype=float)


class FakeResult:
    names = {0: "person"}

    def __init__(self, frame):
        self.boxes = [FakeBox(0, (2, 2, 12, 12))]
        self._frame = frame

    def plot(self):
        return self._frame.copy()


class FakeManager:
    def __init__(self):
        self.stopped = False

    def get_status(self):
        return []

    def stop_all(self):
        self.stopped = True


class FakeDetector:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.started = False
        self.closed = False
        self.stats = {"error_count": 2}

    def start(self):
        self.started = True

    def detect_all(self):
        return next(self.batches)

    def close(self):
        self.closed = True


class FakeAlertEngine:
    def __init__(self):
        self.loaded = False

    def load_rules(self):
        self.loaded = True

    def evaluate(self, detections, cam_id):
        assert detections[0]["track_id"] == 1
        if cam_id != 0:
            return []
        return [
            SimpleNamespace(
                rule_id="person-rule",
                rule_name="Person",
                cam_id=cam_id,
                triggered_at=123.0,
                matched_classes=["person"],
            )
        ]


class EvidenceAwareAlertEngine(FakeAlertEngine):
    def __init__(self):
        super().__init__()
        self.evidence_options = None

    def configure_evidence(self, **kwargs):
        self.evidence_options = kwargs


class FakeReID:
    def __init__(self):
        self.callback = None
        self.updates = []

    def register_callback(self, callback):
        self.callback = callback

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return 1

    def get_cross_camera_groups(self):
        return []


class FakeNVR:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.started = False
        self.stopped = False
        self.frames = []
        self.triggers = []

    def start(self):
        self.started = True

    def push_frame(self, frame):
        self.frames.append(frame.copy())

    def trigger_clip(self, **kwargs):
        self.triggers.append(kwargs)

    def stop(self):
        self.stopped = True


def _batch(frame0, frame1):
    return {
        0: {"frame": frame0, "result": FakeResult(frame0)},
        1: {"frame": frame1, "result": FakeResult(frame1)},
    }


def test_runtime_routes_tracking_alerts_and_nvr_per_camera(tmp_path) -> None:
    frame0 = np.full((20, 20, 3), 10, dtype=np.uint8)
    frame1 = np.full((20, 20, 3), 20, dtype=np.uint8)
    manager = FakeManager()
    detector = FakeDetector([_batch(frame0, frame1), _batch(frame0, frame1)])
    alert_engine = FakeAlertEngine()
    reid = FakeReID()
    nvrs = {}
    detector_kwargs = {}
    alerts = []

    def detector_factory(**kwargs):
        detector_kwargs.update(kwargs)
        return detector

    def nvr_factory(**kwargs):
        camera_id = int(kwargs["clips_dir"].rsplit("camera_", 1)[1])
        nvrs[camera_id] = FakeNVR(camera_id)
        return nvrs[camera_id]

    runtime = MultiCameraRuntime(
        model_path="model.pt",
        camera_sources=["rtsp://one", "rtsp://two"],
        confidence=0.3,
        config=FakeConfig(tmp_path),
        alert_callback=alerts.append,
        manager_factory=lambda _config: manager,
        detector_factory=detector_factory,
        alert_factory=lambda _config: alert_engine,
        reid_factory=lambda _config: reid,
        nvr_factory=nvr_factory,
    )

    runtime.start()
    first = runtime.process_once()
    runtime.process_once()

    assert sorted(first) == [0, 1]
    assert detector_kwargs["rtsp_manager"] is manager
    assert detector_kwargs["camera_sources"] == ["rtsp://one", "rtsp://two"]
    assert [update["local_track_id"] for update in reid.updates if update["cam_id"] == 0] == [1, 1]
    assert len(nvrs[0].frames) == 2
    assert len(nvrs[1].frames) == 2
    assert len(nvrs[0].triggers) == 2
    assert nvrs[1].triggers == []
    assert len(alerts) == 2
    assert runtime.get_detection_error_count() == 2

    runtime.close()
    assert detector.closed
    assert manager.stopped
    assert all(nvr.stopped for nvr in nvrs.values())


def test_runtime_rolls_back_all_owned_resources_when_detector_start_fails(tmp_path) -> None:
    manager = FakeManager()
    nvrs = []

    class FailingDetector(FakeDetector):
        def start(self):
            raise RuntimeError("detector startup failed")

    def nvr_factory(**_kwargs):
        nvr = FakeNVR(len(nvrs))
        nvrs.append(nvr)
        return nvr

    runtime = MultiCameraRuntime(
        model_path="model.pt",
        camera_sources=["0", "1"],
        confidence=0.3,
        config=FakeConfig(tmp_path),
        manager_factory=lambda _config: manager,
        detector_factory=lambda **_kwargs: FailingDetector([]),
        alert_factory=lambda _config: FakeAlertEngine(),
        reid_factory=lambda _config: FakeReID(),
        nvr_factory=nvr_factory,
    )

    with pytest.raises(RuntimeError, match="startup failed"):
        runtime.start()

    assert manager.stopped
    assert len(nvrs) == 2
    assert all(nvr.stopped for nvr in nvrs)


def test_runtime_registers_per_camera_clipper_without_duplicate_trigger(tmp_path) -> None:
    frame = np.full((20, 20, 3), 10, dtype=np.uint8)
    manager = FakeManager()
    detector = FakeDetector([_batch(frame, frame)])
    alert_engine = EvidenceAwareAlertEngine()
    nvrs = {}

    def nvr_factory(**kwargs):
        camera_id = int(kwargs["clips_dir"].rsplit("camera_", 1)[1])
        nvrs[camera_id] = FakeNVR(camera_id)
        return nvrs[camera_id]

    runtime = MultiCameraRuntime(
        model_path="model.pt",
        camera_sources=["rtsp://one", "rtsp://two"],
        confidence=0.3,
        config=FakeConfig(tmp_path),
        manager_factory=lambda _config: manager,
        detector_factory=lambda **_kwargs: detector,
        alert_factory=lambda _config: alert_engine,
        reid_factory=lambda _config: FakeReID(),
        nvr_factory=nvr_factory,
    )

    runtime.start()
    runtime.process_once()

    assert alert_engine.evidence_options["nvr_enabled"] is True
    resolver = alert_engine.evidence_options["clipper_resolver"]
    assert resolver(0) is nvrs[0]
    assert resolver(1) is nvrs[1]
    assert all(nvr.triggers == [] for nvr in nvrs.values())
    runtime.close()


def test_runtime_exposes_and_reloads_shared_backend_status(tmp_path) -> None:
    manager = FakeManager()

    class StatusDetector(FakeDetector):
        def __init__(self):
            super().__init__([])
            self.backend_status = {
                "backend": "openvino",
                "device": "cpu",
                "degraded": True,
            }

        def reload_backend_policy(self):
            self.backend_status = {
                "backend": "pytorch",
                "device": "cuda:0",
                "degraded": False,
                "recovery": {"state": "recovered"},
            }
            return self.backend_status

    detector = StatusDetector()
    runtime = MultiCameraRuntime(
        model_path=None,
        camera_sources=["0"],
        confidence=0.3,
        config=FakeConfig(tmp_path),
        enable_reid=False,
        enable_nvr=False,
        manager_factory=lambda _config: manager,
        detector_factory=lambda **_kwargs: detector,
        alert_factory=lambda _config: FakeAlertEngine(),
    )

    runtime.start()

    assert runtime.get_backend_status()["degraded"] is True
    assert runtime.reload_backend_policy()["backend"] == "pytorch"
    assert runtime.get_backend_status()["recovery"]["state"] == "recovered"
    runtime.close()


def test_runtime_isolates_invalid_camera_result_from_other_channels(tmp_path) -> None:
    frame = np.full((20, 20, 3), 10, dtype=np.uint8)

    class InvalidResult(FakeResult):
        def __init__(self, source_frame):
            super().__init__(source_frame)
            self.boxes[0].xyxy = np.array([[1.0, 2.0, 3.0]])

    class Tracker:
        def update(self, detections):
            return [
                {
                    **detection,
                    "track_id": index + 1,
                }
                for index, detection in enumerate(detections)
            ]

    detector = FakeDetector(
        [
            {
                0: {"frame": frame, "result": FakeResult(frame)},
                1: {"frame": frame, "result": InvalidResult(frame)},
            }
        ]
    )
    runtime = MultiCameraRuntime(
        model_path=None,
        camera_sources=["0", "1"],
        confidence=0.3,
        config=FakeConfig(tmp_path),
        enable_reid=False,
        enable_nvr=False,
        manager_factory=lambda _config: FakeManager(),
        detector_factory=lambda **_kwargs: detector,
        alert_factory=lambda _config: FakeAlertEngine(),
        tracker_factory=lambda **_kwargs: Tracker(),
    )

    runtime.start()
    processed = runtime.process_once()

    assert list(processed) == [0]
    runtime.close()
