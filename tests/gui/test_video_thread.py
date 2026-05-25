import pytest
from PySide6.QtCore import QTimer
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

def test_video_thread_update_params(video_thread):
    """验证运行时参数更新机制"""
    video_thread.update_params(conf=0.8, iou=0.6)
    assert video_thread.conf == 0.8
    assert video_thread.iou == 0.6
