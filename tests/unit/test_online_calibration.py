# -*- coding: utf-8 -*-
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from yolov8.vision.online_calibration import OnlineCameraCalibrator

class MockConfig:
    def __init__(self, data):
        self.data = data
    def get(self, key, default=None):
        keys = key.split('.')
        val = self.data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val
    def set(self, key, value):
        keys = key.split('.')
        obj = self.data
        for k in keys[:-1]:
            obj = obj.setdefault(k, {})
        obj[keys[-1]] = value


def test_online_calibrator_disabled():
    cfg = MockConfig({
        "online_calibration": {"enabled": False}
    })
    calibrator = OnlineCameraCalibrator(cfg)
    assert calibrator.enabled is False
    assert calibrator.update(np.zeros((10, 10))) is None


def test_online_calibrator_interval_and_smoothing():
    cfg_data = {
        "online_calibration": {
            "enabled": True,
            "calibration_interval_frames": 5,
            "smoothing_alpha": 0.2
        },
        "vision": {
            "camera": {
                "pitch_degrees": 10.0,
                "height_m": 1.0
            }
        }
    }
    cfg = MockConfig(cfg_data)
    calibrator = OnlineCameraCalibrator(cfg)
    
    depth_map = np.ones((100, 100), dtype=np.float32)
    
    # 模拟标定返回新外参
    # 在第 5 帧触发时返回 (20.0, 1.5)
    with patch("yolov8.vision.ground_calibration.AutoGroundCalibrator.calibrate_ground", return_value=(20.0, 1.5)):
        # 前 4 帧更新应返回 None
        for _ in range(4):
            assert calibrator.update(depth_map) is None
            
        # 第 5 帧，触发标定并平滑更新
        res = calibrator.update(depth_map)
        assert res is not None
        
        # 计算理论 EMA 值：
        # pitch: (1 - 0.2) * 10.0 + 0.2 * 20.0 = 8.0 + 4.0 = 12.0
        # height: (1 - 0.2) * 1.0 + 0.2 * 1.5 = 0.8 + 0.3 = 1.1
        pitch_smooth, height_smooth = res
        assert pytest.approx(pitch_smooth) == 12.0
        assert pytest.approx(height_smooth) == 1.1
        
        # 验证全局配置已被热更新
        assert pytest.approx(cfg.get("vision.camera.pitch_degrees")) == 12.0
        assert pytest.approx(cfg.get("vision.camera.height_m")) == 1.1
