import sys
import threading
import time
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from yolov8.apps.nvr_clipper import NVRClipper, _ClipWorker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    PROJECT_ROOT / "yolov8" / "deployment" / "package" / "configs" / "config.yaml",
    PROJECT_ROOT / "assets" / "config" / "config.yaml",
)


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
        "nvr.task_queue_maxsize": 9,
        "nvr.task_submit_timeout_sec": 0.15,
        "nvr.staging_dirname": ".pending",
        "nvr.staging_max_age_sec": 600.0,
        "nvr.concurrent_clip_tasks": 3,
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
        "task_queue_maxsize": 9,
        "task_submit_timeout_sec": 0.15,
        "staging_dirname": ".pending",
        "staging_max_age_sec": 600.0,
        "concurrent_clip_tasks": 3,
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

    with pytest.raises(ValueError, match="uint8"):
        clipper.push_frame(np.zeros((8, 8, 3), dtype=np.float32))

    assert not clipper.is_running


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("pre_sec", -0.1),
        ("post_sec", -0.1),
        ("fps", 0),
        ("max_buffer_frames", 0),
        ("worker_join_timeout_sec", 0),
        ("sample_interval_sec", 0),
        ("task_queue_maxsize", 0),
        ("task_submit_timeout_sec", -0.1),
        ("staging_max_age_sec", 0),
        ("concurrent_clip_tasks", 0),
    ],
)
def test_nvr_rejects_invalid_runtime_configuration(
    tmp_path,
    option,
    value,
) -> None:
    with pytest.raises(ValueError, match=option):
        NVRClipper(clips_dir=str(tmp_path), **{option: value})


def test_nvr_pre_snapshot_excludes_frames_after_trigger_timestamp(
    tmp_path,
    monkeypatch,
) -> None:
    clipper = NVRClipper(
        pre_sec=10.0,
        post_sec=0.0,
        clips_dir=str(tmp_path),
        sample_interval_sec=0.001,
    )
    captured = []

    class WorkerProbe:
        @staticmethod
        def submit(task):
            captured.append(task)

    monkeypatch.setattr(clipper, "start", lambda: None)
    clipper._worker = WorkerProbe()
    timestamps = iter((100.0, 110.0))
    monkeypatch.setattr(time, "time", lambda: next(timestamps, 110.0))
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    clipper.push_frame(np.ones((8, 8, 3), dtype=np.uint8))

    assert clipper.trigger_clip(None, "rule", "Rule", 105.0)
    assert [entry.ts for entry in captured[0].pre_frames] == [100.0]


def test_nvr_post_capture_does_not_duplicate_the_last_pre_frame(
    tmp_path,
    monkeypatch,
) -> None:
    done = threading.Event()
    written_frames = []

    class FakeWriter:
        def __init__(self, path):
            self.path = path

        @staticmethod
        def isOpened():
            return True

        def write(self, frame):
            written_frames.append(frame.copy())

        def release(self):
            Path(self.path).write_bytes(b"fake-mp4")

    fake_cv2 = SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=0,
        LINE_AA=0,
        INTER_LINEAR=0,
        VideoWriter_fourcc=lambda *_args: 0,
        VideoWriter=lambda path, *_args: FakeWriter(path),
        putText=lambda *_args, **_kwargs: None,
        resize=lambda frame, *_args, **_kwargs: frame,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    clipper = NVRClipper(
        pre_sec=1.0,
        post_sec=0.08,
        fps=10,
        clips_dir=str(tmp_path),
        sample_interval_sec=0.005,
        worker_join_timeout_sec=1.0,
    )
    clipper.push_frame(np.zeros((8, 8, 3), dtype=np.uint8))

    assert clipper.trigger_clip(
        1,
        "rule",
        "Rule",
        time.time(),
        on_done=lambda *_args: done.set(),
    )
    assert done.wait(1.0)
    assert len(written_frames) == 1
    assert clipper.stop()


def test_nvr_bounded_queue_reports_saturation(tmp_path, monkeypatch) -> None:
    processing = threading.Event()
    unblock = threading.Event()
    errors = []

    def block_processing(_worker, _task):
        processing.set()
        unblock.wait(2.0)

    monkeypatch.setattr(_ClipWorker, "_process", block_processing)
    clipper = NVRClipper(
        clips_dir=str(tmp_path),
        task_queue_maxsize=1,
        task_submit_timeout_sec=0.01,
        concurrent_clip_tasks=1,
        worker_join_timeout_sec=1.0,
    )

    assert clipper.trigger_clip(1, "one", "One", time.time())
    assert processing.wait(1.0)
    assert clipper.trigger_clip(2, "two", "Two", time.time())
    assert not clipper.trigger_clip(
        3,
        "three",
        "Three",
        time.time(),
        on_error=lambda alert_id, error: errors.append((alert_id, error)),
    )
    assert errors and errors[0][0] == 3
    assert "queue" in errors[0][1].lower()

    unblock.set()
    assert clipper.stop()


def test_nvr_calls_completion_callback_for_standalone_clip(
    tmp_path,
    monkeypatch,
) -> None:
    done = threading.Event()
    completed = []

    class FakeWriter:
        def __init__(self, path):
            self.path = path

        @staticmethod
        def isOpened():
            return True

        @staticmethod
        def write(_frame):
            return None

        def release(self):
            Path(self.path).write_bytes(b"fake-mp4")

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

    assert clipper.trigger_clip(
        None,
        "rule",
        "Rule",
        time.time(),
        on_done=lambda alert_id, path: (
            completed.append((alert_id, path)),
            done.set(),
        ),
    )
    assert done.wait(1.0)
    assert completed[0][0] is None
    assert Path(completed[0][1]).is_file()
    assert clipper.stop()


def test_nvr_configuration_is_synced_across_runtime_sources() -> None:
    expected = {
        "clip_dir": "data/nvr_clips",
        "pre_sec": 5.0,
        "post_sec": 5.0,
        "fps": 25,
        "max_buffer_frames": 500,
        "worker_join_timeout_sec": 5.0,
        "sample_interval_sec": 0.04,
        "task_queue_maxsize": 128,
        "task_submit_timeout_sec": 0.1,
        "staging_dirname": ".staging",
        "staging_max_age_sec": 86400.0,
        "concurrent_clip_tasks": 4,
    }

    for config_path in CONFIG_PATHS:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert config["nvr"] == expected, config_path


def test_nvr_publishes_completed_clip_atomically(tmp_path, monkeypatch) -> None:
    done = threading.Event()
    exposed_during_write = []
    completed_paths = []

    class FakeWriter:
        def __init__(self, path):
            self.path = Path(path)
            self.path.write_bytes(b"partial")

        @staticmethod
        def isOpened():
            return True

        def write(self, _frame):
            published = [
                path
                for path in tmp_path.rglob("*.mp4")
                if ".staging" not in path.parts
            ]
            exposed_during_write.append(bool(published))

        def release(self):
            self.path.write_bytes(b"complete-mp4")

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

    assert clipper.trigger_clip(
        8,
        "atomic",
        "Atomic",
        time.time(),
        on_done=lambda _alert_id, path: (
            completed_paths.append(Path(path)),
            done.set(),
        ),
    )
    assert done.wait(1.0)
    assert exposed_during_write == [False]
    assert completed_paths[0].read_bytes() == b"complete-mp4"
    assert list((tmp_path / ".staging").glob("*.part.mp4")) == []
    assert clipper.stop()


def test_nvr_start_removes_only_stale_staging_files(tmp_path) -> None:
    staging = tmp_path / ".staging"
    staging.mkdir()
    stale = staging / "stale.part.mp4"
    current = staging / "current.part.mp4"
    unrelated = staging / "keep.txt"
    stale.write_bytes(b"stale")
    current.write_bytes(b"current")
    unrelated.write_bytes(b"keep")
    old = time.time() - 120.0
    os.utime(stale, (old, old))
    clipper = NVRClipper(
        clips_dir=str(tmp_path),
        staging_max_age_sec=60.0,
        worker_join_timeout_sec=1.0,
    )

    clipper.start()

    assert not stale.exists()
    assert current.exists()
    assert unrelated.exists()
    assert clipper.stop()


def test_nvr_singleton_reloads_changed_config_after_stop(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(NVRClipper, "_instance", None)

    class Config:
        def __init__(self, clip_dir, fps):
            self.values = {
                "nvr.pre_sec": 1.0,
                "nvr.post_sec": 1.0,
                "nvr.fps": fps,
                "nvr.clip_dir": str(clip_dir),
                "nvr.max_buffer_frames": 20,
                "nvr.worker_join_timeout_sec": 1.0,
                "nvr.sample_interval_sec": 0.02,
                "nvr.task_queue_maxsize": 4,
                "nvr.task_submit_timeout_sec": 0.01,
                "nvr.staging_dirname": ".staging",
                "nvr.staging_max_age_sec": 60.0,
                "nvr.concurrent_clip_tasks": 2,
            }

        def get(self, key):
            return self.values[key]

    first = NVRClipper.instance_from_config(Config(tmp_path / "one", 5))
    second = NVRClipper.instance_from_config(Config(tmp_path / "two", 10))

    assert second is not first
    assert second.clips_dir == (tmp_path / "two").resolve()


def test_nvr_rejects_invalid_staging_directory_name(tmp_path) -> None:
    with pytest.raises(ValueError, match="staging_dirname"):
        NVRClipper(
            clips_dir=str(tmp_path),
            staging_dirname="nested/staging",
        )


def test_nvr_overlapping_post_capture_tasks_run_concurrently(
    tmp_path,
    monkeypatch,
) -> None:
    both_started = threading.Event()
    release = threading.Event()
    started_ids = []
    started_lock = threading.Lock()

    def probe_processing(_worker, task):
        with started_lock:
            started_ids.append(task.alert_db_id)
            if len(started_ids) == 2:
                both_started.set()
        release.wait(2.0)

    monkeypatch.setattr(_ClipWorker, "_process", probe_processing)
    clipper = NVRClipper(
        clips_dir=str(tmp_path),
        concurrent_clip_tasks=2,
        task_queue_maxsize=2,
        worker_join_timeout_sec=1.0,
    )

    assert clipper.trigger_clip(1, "one", "One", time.time())
    assert clipper.trigger_clip(2, "two", "Two", time.time())
    assert both_started.wait(1.0)
    assert set(started_ids) == {1, 2}

    release.set()
    assert clipper.stop()


def test_nvr_normalizes_numeric_trigger_timestamp(tmp_path, monkeypatch) -> None:
    captured = []

    class WorkerProbe:
        @staticmethod
        def submit(task):
            captured.append(task)

    clipper = NVRClipper(clips_dir=str(tmp_path))
    monkeypatch.setattr(clipper, "start", lambda: None)
    clipper._worker = WorkerProbe()

    assert clipper.trigger_clip(None, "rule", "Rule", "123.5")
    assert captured[0].triggered_at == 123.5


def test_nvr_rejects_non_boolean_enabled_state(tmp_path) -> None:
    clipper = NVRClipper(clips_dir=str(tmp_path))

    with pytest.raises(TypeError, match="enabled"):
        clipper.set_enabled("false")


def test_nvr_singleton_does_not_replace_a_live_stopping_worker(
    tmp_path,
    monkeypatch,
) -> None:
    clipper = NVRClipper(clips_dir=str(tmp_path / "current"))

    class StoppingWorker:
        is_stopping = True

        @staticmethod
        def is_alive():
            return True

    clipper._worker = StoppingWorker()
    monkeypatch.setattr(NVRClipper, "_instance", clipper)

    with pytest.raises(RuntimeError, match="running NVR clipper"):
        NVRClipper.instance(clips_dir=str(tmp_path / "replacement"))

    assert NVRClipper.existing_instance() is clipper
