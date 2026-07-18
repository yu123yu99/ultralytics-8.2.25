import sys
from types import SimpleNamespace

from yolov8.plugins.gesture_engine import GestureEngine


class _Config:
    values = {
        "plugins.gesture.enabled": False,
        "plugins.gesture.camera_index": 0,
        "plugins.gesture.sensitivity": 0.7,
        "plugins.gesture.tracking_sensitivity": 0.5,
        "plugins.gesture.max_num_hands": 1,
        "plugins.gesture.model_path": "yolov8/weights/hand_landmarker.task",
        "plugins.gesture.model_url": "https://example.test/hand_landmarker.task",
        "plugins.gesture.model_sha256": "test-sha256",
        "plugins.gesture.auto_download_model": False,
        "plugins.gesture.download_timeout_sec": 10.0,
        "plugins.gesture.download_chunk_bytes": 1024,
        "plugins.gesture.gesture_map": {},
        "plugins.gesture.debounce_frames": 3,
        "plugins.gesture.thread_sleep_ms": 5,
        "plugins.gesture.stop_timeout_ms": 1000,
    }

    def get(self, key, default=None):
        return self.values.get(key, default)


def _recognize(monkeypatch, thumb_tip, thumb_joint, fingers_extended):
    landmarks = [SimpleNamespace(y=0.5) for _ in range(21)]
    landmarks[4].y = thumb_tip
    landmarks[3].y = thumb_joint
    for tip, joint in ((8, 6), (12, 10), (16, 14), (20, 18)):
        landmarks[tip].y = 0.2 if fingers_extended else 0.8
        landmarks[joint].y = 0.5
    result = SimpleNamespace(
        multi_hand_landmarks=[SimpleNamespace(landmark=landmarks)]
    )
    hands = SimpleNamespace(process=lambda _frame: result)
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(COLOR_BGR2RGB=1, cvtColor=lambda frame, _mode: frame),
    )
    return GestureEngine(_Config())._recognize(object(), hands)


def test_gesture_recognizer_distinguishes_supported_commands(monkeypatch):
    assert _recognize(monkeypatch, 0.1, 0.4, False) == "thumbs_up"
    assert _recognize(monkeypatch, 0.8, 0.5, False) == "thumbs_down"
    assert _recognize(monkeypatch, 0.5, 0.5, True) == "open_palm"


def test_gesture_engine_emits_runtime_error_when_camera_cannot_open(monkeypatch):
    capture = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(VideoCapture=lambda _index: capture),
    )
    errors = []
    engine = GestureEngine(_Config())
    engine.runtime_error.connect(errors.append)

    engine.run()

    assert errors == ["无法打开用于手势检测的设备 0"]
