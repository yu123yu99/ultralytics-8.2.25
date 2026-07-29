#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time

from yolov8.core.twin_websocket_streamer import (
    CameraCalibration,
    Projector3D,
    TwinWebSocketStreamer,
)


class _MockConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_shutdown_instance_does_not_construct_a_streamer():
    original = TwinWebSocketStreamer._instance
    try:
        TwinWebSocketStreamer._instance = None
        TwinWebSocketStreamer.shutdown_instance()
        assert TwinWebSocketStreamer._instance is None
    finally:
        TwinWebSocketStreamer._instance = original


def test_shutdown_instance_stops_and_releases_existing_streamer():
    stopped = []
    fake_streamer = type(
        "FakeStreamer", (), {"stop": lambda self: stopped.append(self)}
    )()
    original = TwinWebSocketStreamer._instance
    try:
        TwinWebSocketStreamer._instance = fake_streamer
        TwinWebSocketStreamer.shutdown_instance()
        assert stopped == [fake_streamer]
        assert TwinWebSocketStreamer._instance is None
    finally:
        TwinWebSocketStreamer._instance = original


def test_camera_calibration_loads_priors_from_cfg():
    cfg = _MockConfig(
        {
            "twin_streamer.height_priors": {"person": 1.75, "forklift": 2.2},
            "twin_streamer.size_priors": {
                "person": [0.55, 1.75, 0.35],
                "forklift": [1.6, 2.2, 2.6],
            },
            "camera_calibration.cam_0.width": 1280,
            "camera_calibration.cam_0.height": 720,
            "camera_calibration.cam_0.height_m": 5.0,
            "camera_calibration.cam_0.ground_w_m": 25.0,
            "camera_calibration.cam_0.ground_d_m": 15.0,
        }
    )

    calib = CameraCalibration.from_config(cfg, cam_id=0)

    # 验证普通参数
    assert calib.img_width == 1280
    assert calib.img_height == 720
    assert calib.cam_height_m == 5.0
    assert calib.ground_w_m == 25.0
    assert calib.ground_d_m == 15.0

    # 验证 priors 是否被正确加载
    assert calib.height_priors == {"person": 1.75, "forklift": 2.2}
    assert calib.size_priors == {
        "person": (0.55, 1.75, 0.35),
        "forklift": (1.6, 2.2, 2.6),
    }


def test_camera_calibration_fallback_to_default_files():
    # 当不传入 cfg 时，验证其是否能自动从物理配置文件中读取到默认 priors
    calib = CameraCalibration.from_config(cfg=None, cam_id=0)

    assert isinstance(calib.height_priors, dict)
    assert "person" in calib.height_priors
    assert float(calib.height_priors["person"]) == 1.7

    assert isinstance(calib.size_priors, dict)
    assert "person" in calib.size_priors
    assert calib.size_priors["person"] == (0.6, 1.7, 0.3)


def test_projector_3d_uses_calib_priors():
    calib = CameraCalibration(
        img_width=1920,
        img_height=1080,
        height_priors={"person": 1.80, "forklift": 2.5},
        size_priors={"person": (0.7, 1.80, 0.4), "forklift": (1.8, 2.5, 3.0)},
    )

    projector = Projector3D(calib)

    # 1. 验证 auto_calibrate_from_detections 中使用了正确的自适应高度
    detections = [{"class": "person", "bbox": [100.0, 100.0, 200.0, 200.0]}]
    # 执行自校准，使用 1.80m 进行比例因子的样本计算
    projector.auto_calibrate_from_detections(detections)

    # 2. 验证 estimate_size_3d 中使用了正确的 size_priors
    size_person = projector.estimate_size_3d(100, 100, cls="person")
    assert size_person == {"w": 0.7, "h": 1.80, "d": 0.4}

    size_forklift = projector.estimate_size_3d(100, 100, cls="forklift")
    assert size_forklift == {"w": 1.8, "h": 2.5, "d": 3.0}


def test_streamer_server_stops_via_async_event_without_aborting_loop(monkeypatch):
    class FakeServerContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    cfg = _MockConfig(
        {
            "twin_streamer.host": "127.0.0.1",
            "twin_streamer.port": 8765,
            "twin_streamer.max_fps": 10.0,
            "twin_streamer.max_clients": 2,
            "twin_streamer.compress": False,
            "twin_streamer.shutdown_timeout_sec": 1.0,
        }
    )
    monkeypatch.setitem(TwinWebSocketStreamer.start.__globals__, "_WS_AVAILABLE", True)
    monkeypatch.setitem(
        TwinWebSocketStreamer._serve.__globals__,
        "ws_serve",
        lambda *_args, **_kwargs: FakeServerContext(),
    )
    streamer = TwinWebSocketStreamer(cfg)

    assert streamer.start() is True
    thread = streamer._server_thread
    deadline = time.monotonic() + 1.0
    while streamer._shutdown_event is None and time.monotonic() < deadline:
        time.sleep(0.001)

    streamer.stop()

    assert thread is not None
    assert not thread.is_alive()
    assert streamer._server_thread is None
    assert streamer._loop is None
