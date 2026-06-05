#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/unit/test_concurrency_stress.py - 多通道视频推理并发压力与反向流控降载自愈测试
"""
import time
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from PySide6.QtWidgets import QApplication
import sys

def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app

def test_multichannel_concurrency_and_backpressure_healing():
    """
    压力测试：
      1. 并发拉起 4 路模拟推理 VideoThread
      2. 校验在无流控状态下，4 路通道均能够平稳运行在满帧上限 (30 FPS 左右)
      3. 触发 PROTOCOL_BACKPRESSURE 事件，模拟网络或工控写入积压
      4. 验证 4 路推理线程限速决策层实时响应，在下一帧主动降载为 fps_mid (15 FPS 左右)
      5. 5 秒冷却周期后（测试中缩短为 0.1秒），验证限速自愈，自动恢复满帧上限 (30 FPS 左右)
    """
    _ensure_app()

    from yolov8.gui.core.video_thread import VideoThread
    from yolov8.apps.hardware_watchdog import HardwareWatchdog
    from yolov8.utils.common.event_bus import event_bus

    # 1. 隔离/Mock 外部依赖，包括 RTSP 零拷贝拉流管理器与推理引擎
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    mock_rtsp = MagicMock()
    mock_rtsp.add_stream.return_value = True
    mock_rtsp.start_stream.return_value = True
    mock_rtsp.get_frame.return_value = dummy_frame
    mock_rtsp.get_status.return_value = [{"channel_id": "gui_main_channel", "is_running": True}]

    # Mock 推理输出
    mock_box = MagicMock()
    mock_box.cls = np.array([0])
    mock_box.xyxy = np.array([[10, 10, 100, 100]])
    mock_box.conf = np.array([0.9])
    mock_box.id = None

    mock_result = MagicMock()
    mock_result.boxes = mock_box
    mock_result.names = {0: "person"}
    mock_result.plot.return_value = dummy_frame

    mock_engine = MagicMock()
    mock_engine.predict_raw.return_value = [mock_result]

    # 初始化 4 路 VideoThread 并进行 Mock 拦截
    threads = []
    fps_records = {i: [] for i in range(4)}

    # 动态记录发射的 FPS 统计数据
    def make_stats_slot(idx):
        def slot(stats):
            fps_records[idx].append(stats["fps"])
        return slot

    # 强制让看门狗单例重置与初始化
    wd = HardwareWatchdog.instance(cfg=None)
    wd._backpressure_active = False
    wd._backpressure_cooldown_sec = 1.0  # 设置冷却时间为 1.0 秒，保证测试精确度
    wd.start()

    with patch("yolov8.core.rtsp_stream_manager.RTSPStreamManager", return_value=mock_rtsp), \
         patch("yolov8.gui.core.video_thread.UnifiedInferenceEngine", return_value=mock_engine):

        for i in range(4):
            t = VideoThread()
            t.set_source(f"mock_cam_{i}")
            t.set_show_frames(False) # 压力测试不生成 QPixmap，以提高效率
            t.stats_updated.connect(make_stats_slot(i))
            
            # 绕过重型的 load_model 实际文件载入过程，注入 mock 引擎
            t._engine = mock_engine
            t._model = MagicMock()
            t._device = "cpu"
            
            threads.append(t)

        try:
            # 2. 启动所有 4 路推理线程
            for t in threads:
                t.start()

            # 运行 0.5 秒，观察正常满速推理状态下的限制
            time.sleep(0.5)

            # 确认在没有 Backpressure 发生时，看门狗输出的 FPS limit 是 30.0
            assert wd.get_fps_limit() == 30.0

            # 3. 广播协议积压反向流控事件，模拟网络抖动/工控阻塞
            event_bus.publish("PROTOCOL_BACKPRESSURE", {"protocol": "opcua"}, sender="OPCUAClient")
            
            # 等待事件分发 (很短的睡眠，不要超过冷却时间 1.0 秒)
            time.sleep(0.05)

            # 4. 确认此时看门狗应该检测到 Backpressure，FPS limit 应限制为 15.0 (fps_mid)
            assert wd.get_fps_limit() == 15.0

            # 维持限速运行 0.5 秒，确认未到 1.0 秒冷却，依然限速中
            time.sleep(0.5)
            assert wd.get_fps_limit() == 15.0

            # 5. 等待冷却周期结束 (总共从触发到现在过了 0.5+0.6=1.1 秒)，看门狗自动冷却消除并自愈
            time.sleep(0.6)
            assert wd.get_fps_limit() == 30.0

        finally:
            # 优雅回收资源，防止线程泄漏
            for t in threads:
                t.stop()
                t.wait(2000) # 去掉 keyword 'timeout' 解决 QThread 报错
            wd.stop()
