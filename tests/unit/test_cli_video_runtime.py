from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.commands import video as video_command_module
from yolov8.commands import webcam as webcam_command_module
from yolov8.commands.video import VideoCommand
from yolov8.commands.video_runtime import (
    VideoInferenceRunner,
    VideoRunOptions,
    VideoSourceError,
)
from yolov8.commands.webcam import WebcamCommand


class _Config:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = {
            "prediction.model_path": "weights/fake.pt",
            "inference.rtsp_open_timeout_ms": 1200,
            "inference.rtsp_read_timeout_ms": 1300,
            "inference.rtsp_capture_options": "rtsp_transport;tcp",
            "video.output_dir": "runs/test-video",
            "video.output_suffix": "_detected",
            "video.output_extension": ".mp4",
            "video.output_timestamp_format": "%Y%m%d_%H%M%S_%f",
            "video.screenshot_timestamp_format": "%Y%m%d_%H%M%S_%f",
            "video.camera_output_stem": "webcam",
            "video.stream_output_stem": "stream",
            "video.hit_frames_dirname": "hit_frames",
            "video.hit_frame_prefix": "hit",
            "video.hit_frame_extension": ".jpg",
            "video.preview_wait_ms": 1,
            "video.preview_quit_key": "q",
            "video.annotation_color_bgr": [0, 255, 0],
            "video.annotation_box_thickness": 2,
            "video.annotation_text_thickness": 2,
            "video.annotation_font_scale": 0.5,
            "video.codec": "mp4v",
            "video.fps": 25.0,
            "webcam.device": 0,
        }
        self.values.update(values or {})

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class _Capture:
    def __init__(
        self,
        *,
        opened: bool,
        frames: list[np.ndarray] | None = None,
        fps: float = 20.0,
    ) -> None:
        self.opened = opened
        self.frames = list(frames or [])
        self.fps = fps
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def get(self, _property):
        return self.fps

    def release(self) -> None:
        self.released = True


class _Writer:
    def __init__(self, *, opened: bool = True) -> None:
        self.opened = opened
        self.frames: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def write(self, frame) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


class _CV2:
    CAP_FFMPEG = 1900
    CAP_PROP_OPEN_TIMEOUT_MSEC = 53
    CAP_PROP_READ_TIMEOUT_MSEC = 54
    CAP_PROP_FPS = 5
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self, capture: _Capture, writer: _Writer | None = None) -> None:
        self.capture = capture
        self.writer = writer or _Writer()
        self.capture_calls: list[tuple] = []
        self.writer_calls: list[tuple] = []
        self.saved_images: list[str] = []
        self.rectangles: list[tuple] = []
        self.destroyed = False

    def VideoCapture(self, *args):
        self.capture_calls.append(args)
        return self.capture

    @staticmethod
    def VideoWriter_fourcc(*codec):
        return tuple(codec)

    def VideoWriter(self, *args):
        self.writer_calls.append(args)
        return self.writer

    def rectangle(self, *args) -> None:
        self.rectangles.append(args)

    @staticmethod
    def putText(*_args) -> None:
        return None

    def imwrite(self, path: str, _frame) -> bool:
        self.saved_images.append(path)
        return True

    @staticmethod
    def imshow(*_args) -> None:
        return None

    @staticmethod
    def waitKey(_delay: int) -> int:
        return -1

    def destroyAllWindows(self) -> None:
        self.destroyed = True


class _Engine:
    def __init__(self, results: list[object] | None = None) -> None:
        self.results = list(results or [])
        self.loaded_path: str | None = None
        self.released = False
        self.predict_calls = 0

    def load(self, model_path: str | None = None) -> None:
        self.loaded_path = model_path

    def predict(self, _frame):
        self.predict_calls += 1
        if self.results:
            return self.results.pop(0)
        return SimpleNamespace(detections=[])

    def release(self) -> None:
        self.released = True


def test_missing_local_video_fails_before_capture_or_model(tmp_path):
    capture = _Capture(opened=True)
    cv2 = _CV2(capture)
    engine_calls = []
    runner = VideoInferenceRunner(
        _Config(),
        cv2_module=cv2,
        engine_factory=lambda config: engine_calls.append(config),
    )

    with pytest.raises(FileNotFoundError, match="does not exist"):
        runner.run(VideoRunOptions(source=tmp_path / "missing.mp4"))

    assert cv2.capture_calls == []
    assert engine_calls == []


def test_unavailable_camera_fails_before_model_load():
    capture = _Capture(opened=False)
    cv2 = _CV2(capture)
    engine_calls = []
    runner = VideoInferenceRunner(
        _Config(),
        cv2_module=cv2,
        engine_factory=lambda config: engine_calls.append(config),
    )

    with pytest.raises(VideoSourceError, match="unable to open"):
        runner.run(VideoRunOptions(source=9999))

    assert cv2.capture_calls == [(9999,)]
    assert capture.released is True
    assert engine_calls == []


@pytest.mark.parametrize(
    "source, expected_kind",
    [
        ("rtsp://127.0.0.1:1/live", "rtsp"),
        ("rtmp://127.0.0.1/live", "network"),
        ("srt://127.0.0.1:9999", "network"),
    ],
)
def test_network_streams_use_timeouts_without_loading_model_when_unavailable(
    source,
    expected_kind,
):
    capture = _Capture(opened=False)
    cv2 = _CV2(capture)
    engine_calls = []
    runner = VideoInferenceRunner(
        _Config(),
        cv2_module=cv2,
        engine_factory=lambda config: engine_calls.append(config),
    )

    with pytest.raises(VideoSourceError, match="unable to open"):
        runner.run(VideoRunOptions(source=source))

    assert cv2.capture_calls == [
        (source, cv2.CAP_FFMPEG, [53, 1200, 54, 1300])
    ]
    assert engine_calls == []
    assert capture.released is True
    assert expected_kind in {"rtsp", "network"}


def test_open_source_with_zero_frames_is_failure_and_releases_engine(tmp_path):
    source = tmp_path / "empty.mp4"
    source.touch()
    capture = _Capture(opened=True)
    cv2 = _CV2(capture)
    engine = _Engine()
    runner = VideoInferenceRunner(
        _Config(),
        cv2_module=cv2,
        engine_factory=lambda _config: engine,
    )

    with pytest.raises(VideoSourceError, match="no readable frames"):
        runner.run(VideoRunOptions(source=source))

    assert engine.loaded_path is None
    assert engine.predict_calls == 0
    assert engine.released is True
    assert capture.released is True


def test_video_runtime_preserves_explicit_model_override(tmp_path):
    source = tmp_path / "empty.mp4"
    source.touch()
    capture = _Capture(opened=True)
    engine = _Engine()
    runner = VideoInferenceRunner(
        _Config(),
        cv2_module=_CV2(capture),
        engine_factory=lambda _config: engine,
    )

    with pytest.raises(VideoSourceError, match="no readable frames"):
        runner.run(
            VideoRunOptions(
                source=source,
                model_path="weights/explicit.onnx",
            )
        )

    assert engine.loaded_path == "weights/explicit.onnx"
    assert engine.released is True


def test_successful_run_writes_annotated_video_and_detected_frames(
    tmp_path,
    monkeypatch,
):
    frame_one = np.zeros((24, 32, 3), dtype=np.uint8)
    frame_two = np.zeros((24, 32, 3), dtype=np.uint8)
    detection = SimpleNamespace(
        x1=1,
        y1=2,
        x2=10,
        y2=12,
        confidence=0.91,
        class_name="part",
    )
    engine = _Engine(
        [
            SimpleNamespace(detections=[detection]),
            SimpleNamespace(detections=[]),
        ]
    )
    capture = _Capture(opened=True, frames=[frame_one, frame_two], fps=18.0)
    writer = _Writer()
    cv2 = _CV2(capture, writer)
    config = _Config({"video.output_dir": str(tmp_path / "outputs")})
    source = tmp_path / "input.mp4"
    source.touch()
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)

    report = VideoInferenceRunner(
        config,
        cv2_module=cv2,
        engine_factory=lambda _config: engine,
    ).run(
        VideoRunOptions(
            source=source,
            save_video=True,
            save_hit_frames=True,
        )
    )

    assert report.frames_read == 2
    assert report.detections == 1
    assert report.saved_hit_frames == 1
    assert report.output_path is not None
    assert report.output_path.endswith(".mp4")
    assert len(writer.frames) == 2
    assert len(cv2.saved_images) == 1
    assert "hit_frames" in cv2.saved_images[0]
    assert len(cv2.rectangles) == 1
    assert writer.released is True
    assert capture.released is True
    assert engine.released is True


@pytest.mark.parametrize(
    ("module", "command", "args", "expected"),
    [
        (
            video_command_module,
            VideoCommand,
            argparse.Namespace(
                source="missing.mp4",
                config="config.yaml",
                model="weights/video-explicit.onnx",
                save=False,
                show=False,
                save_frames=False,
            ),
            "视频处理失败",
        ),
        (
            webcam_command_module,
            WebcamCommand,
            argparse.Namespace(
                device=9999,
                config="config.yaml",
                model="weights/webcam-explicit.onnx",
                hide=True,
            ),
            "摄像头处理失败",
        ),
    ],
)
def test_commands_return_failure_when_runtime_rejects_source(
    monkeypatch,
    capsys,
    module,
    command,
    args,
    expected,
):
    seen_options = []

    class _FailingRunner:
        def __init__(self, _config) -> None:
            pass

        def run(self, options):
            seen_options.append(options)
            raise VideoSourceError("source unavailable")

    monkeypatch.setattr(module, "get_config", lambda _path: _Config())
    monkeypatch.setattr(module, "VideoInferenceRunner", _FailingRunner)

    assert command().execute(args) == 1
    assert seen_options[0].model_path == args.model
    assert expected in capsys.readouterr().out
