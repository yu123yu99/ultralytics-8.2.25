import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.apps.nvr_clipper import NVRClipper


def test_nvr_clipper_can_restart_after_clean_stop(tmp_path) -> None:
    clipper = NVRClipper(
        clips_dir=str(tmp_path),
        worker_join_timeout_sec=1.0,
    )

    clipper.start()
    first_worker = clipper._worker
    assert clipper.is_running
    assert clipper.stop()

    clipper.start()
    assert clipper.is_running
    assert clipper._worker is not first_worker
    assert clipper.stop()


def test_nvr_clipper_stop_interrupts_post_capture_wait(tmp_path) -> None:
    clipper = NVRClipper(
        post_sec=30.0,
        clips_dir=str(tmp_path),
        worker_join_timeout_sec=1.0,
        sample_interval_sec=0.01,
    )
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    clipper.trigger_clip(None, "rule", "Rule", time.time())

    started = time.monotonic()
    assert clipper.stop()

    assert time.monotonic() - started < 1.0


def test_nvr_encoding_does_not_mutate_ring_buffer_frames(tmp_path, monkeypatch) -> None:
    done = threading.Event()
    callback_order = []

    class FakeWriter:
        def __init__(self, path):
            self.path = path

        def isOpened(self):
            return True

        def write(self, _frame):
            return None

        def release(self):
            callback_order.append("release")
            with open(self.path, "wb") as output:
                output.write(b"fake-mp4")

    fake_cv2 = SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=0,
        LINE_AA=0,
        VideoWriter_fourcc=lambda *_args: 0,
        VideoWriter=lambda path, *_args: FakeWriter(path),
        putText=lambda frame, *_args, **_kwargs: frame.fill(255),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    clipper = NVRClipper(
        pre_sec=1.0,
        post_sec=0.0,
        clips_dir=str(tmp_path),
        worker_join_timeout_sec=1.0,
    )
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    clipper.trigger_clip(
        1,
        "rule",
        "Rule",
        time.time(),
        on_done=lambda _alert_id, _path: (
            callback_order.append("done"),
            done.set(),
        ),
    )

    assert done.wait(1.0)
    assert callback_order == ["release", "done"]
    assert np.count_nonzero(clipper.latest_frame.frame) == 0
    assert clipper.stop()


def test_nvr_releases_video_writer_when_encoding_fails(tmp_path, monkeypatch) -> None:
    released = threading.Event()
    failed = threading.Event()
    errors = []

    class FailingWriter:
        def isOpened(self):
            return True

        def write(self, _frame):
            raise RuntimeError("encode failed")

        def release(self):
            released.set()

    fake_cv2 = SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=0,
        LINE_AA=0,
        VideoWriter_fourcc=lambda *_args: 0,
        VideoWriter=lambda *_args: FailingWriter(),
        putText=lambda *_args, **_kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    clipper = NVRClipper(
        pre_sec=1.0,
        post_sec=0.0,
        clips_dir=str(tmp_path),
        worker_join_timeout_sec=1.0,
    )
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    clipper.trigger_clip(
        7,
        "rule",
        "Rule",
        time.time(),
        on_error=lambda alert_id, error: (
            errors.append((alert_id, error)),
            failed.set(),
        ),
    )

    assert released.wait(1.0)
    assert failed.wait(1.0)
    assert errors == [(7, "encode failed")]
    assert list(tmp_path.rglob("*.mp4")) == []
    assert clipper.stop()


def test_nvr_same_timestamp_tasks_have_distinct_correlated_paths(
    tmp_path,
    monkeypatch,
) -> None:
    completed = threading.Event()
    paths = []

    class FakeWriter:
        def __init__(self, path):
            self.path = path

        def isOpened(self):
            return True

        def write(self, _frame):
            return None

        def release(self):
            with open(self.path, "wb") as output:
                output.write(b"fake-mp4")

    fake_cv2 = SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=0,
        LINE_AA=0,
        VideoWriter_fourcc=lambda *_args: 0,
        VideoWriter=lambda path, *_args: FakeWriter(path),
        putText=lambda *_args, **_kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    clipper = NVRClipper(
        pre_sec=1.0,
        post_sec=0.0,
        clips_dir=str(tmp_path),
        worker_join_timeout_sec=1.0,
    )
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    triggered_at = time.time()

    def on_done(alert_id, path):
        paths.append((alert_id, path))
        if len(paths) == 2:
            completed.set()

    clipper.trigger_clip(10, "same-rule", "Rule", triggered_at, on_done=on_done)
    clipper.trigger_clip(11, "same-rule", "Rule", triggered_at, on_done=on_done)

    assert completed.wait(1.0)
    assert len({path for _, path in paths}) == 2
    assert {path.rsplit("_", 1)[1] for _, path in paths} == {"10.mp4", "11.mp4"}
    assert clipper.stop()


def test_disabled_nvr_reports_failure_instead_of_leaving_pending_task(tmp_path) -> None:
    failures = []
    clipper = NVRClipper(clips_dir=str(tmp_path))
    clipper.set_enabled(False)

    clipper.trigger_clip(
        3,
        "rule",
        "Rule",
        time.time(),
        on_error=lambda alert_id, error: failures.append((alert_id, error)),
    )

    assert failures == [(3, "NVR clipper is disabled")]
    assert not clipper.is_running


def test_nvr_production_singleton_reads_unified_config(monkeypatch) -> None:
    values = {
        "nvr.pre_sec": 2.0,
        "nvr.post_sec": 3.0,
        "nvr.fps": 12,
        "nvr.clip_dir": "configured/clips",
        "nvr.max_buffer_frames": 77,
        "nvr.worker_join_timeout_sec": 4.0,
        "nvr.sample_interval_sec": 0.08,
    }
    captured = {}

    class Config:
        def get(self, key):
            return values[key]

    monkeypatch.setattr(
        NVRClipper,
        "instance",
        classmethod(
            lambda _cls, **kwargs: captured.update(kwargs) or "configured-instance"
        ),
    )

    assert NVRClipper.instance_from_config(Config()) == "configured-instance"
    assert captured == {
        "pre_sec": 2.0,
        "post_sec": 3.0,
        "fps": 12,
        "clips_dir": "configured/clips",
        "max_buffer_frames": 77,
        "worker_join_timeout_sec": 4.0,
        "sample_interval_sec": 0.08,
    }


def test_nvr_input_sampling_keeps_latest_frame_without_duration_inflation(
    tmp_path,
) -> None:
    clipper = NVRClipper(
        clips_dir=str(tmp_path),
        sample_interval_sec=0.02,
        worker_join_timeout_sec=1.0,
    )
    first = np.zeros((8, 8, 3), dtype=np.uint8)
    latest = np.full((8, 8, 3), 9, dtype=np.uint8)

    clipper.push_frame(first)
    clipper.push_frame(latest)

    assert clipper.buffer_size == 1
    assert np.array_equal(clipper.latest_frame.frame, latest)
    time.sleep(0.03)
    clipper.push_frame(first)
    assert clipper.buffer_size == 2
    assert clipper.stop()


def test_nvr_rejects_invalid_frame_before_starting_worker(tmp_path) -> None:
    clipper = NVRClipper(clips_dir=str(tmp_path))

    with pytest.raises(ValueError, match="BGR ndarray"):
        clipper.push_frame(np.zeros((8, 8), dtype=np.uint8))

    assert not clipper.is_running
