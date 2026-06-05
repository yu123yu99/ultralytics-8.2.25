import numpy as np
from unittest.mock import MagicMock, patch
from yolov8.utils.position_3d_estimator import Position3DEstimator, CameraIntrinsics

def test_position_3d_estimator_known_heights_default():
    # 测试没有全局配置时的默认值
    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=None):
        estimator = Position3DEstimator()
        # 测试 person 先验高度
        bbox = (100, 100, 200, 300) # height_pixel = 200
        depth_map = np.ones((480, 640), dtype=np.float32) * 5.0
        # 默认 person 高度 1.7
        res = estimator.bbox_to_3d(bbox, depth_map, class_name="person")
        fy = estimator.camera_intrinsics.fy
        expected_depth = (1.7 * fy) / 200.0
        assert np.isclose(res['depth'], expected_depth)

def test_position_3d_estimator_known_heights_config():
    # 测试有配置覆写时的值
    mock_cm = MagicMock()
    # 我们覆写 person 的先验高度为 2.0，并且新增一个自定义类型 custom_device: 3.5
    mock_cm.get.side_effect = lambda key, default=None: {
        "vision.depth.scale_factor": 1.0,
        "vision.depth.scale_alignment_enabled": True,
        "vision.depth.known_heights": {
            "person": 2.0,
            "custom_device": 3.5
        }
    }.get(key, default)

    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=mock_cm):
        estimator = Position3DEstimator()
        bbox = (100, 100, 200, 300)
        depth_map = np.ones((480, 640), dtype=np.float32) * 5.0
        fy = estimator.camera_intrinsics.fy

        # 1. 验证 person 变成 2.0
        res_person = estimator.bbox_to_3d(bbox, depth_map, class_name="person")
        expected_depth_person = (2.0 * fy) / 200.0
        assert np.isclose(res_person['depth'], expected_depth_person)

        # 2. 验证 custom_device 变成 3.5
        res_custom = estimator.bbox_to_3d(bbox, depth_map, class_name="custom_device")
        expected_depth_custom = (3.5 * fy) / 200.0
        assert np.isclose(res_custom['depth'], expected_depth_custom)
