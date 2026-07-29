# -*- coding: utf-8 -*-
"""
无监督异常检测插件 单元测试
覆盖：配置加载、各后端模式（statistical, mock, vlm）、API级联与降级机制
"""

import pytest
import numpy as np
import cv2
from unittest.mock import MagicMock, patch
from yolov8.utils.common.env_config import ConfigManager
from yolov8.plugins.anomaly_detector import AnomalyDetectorPlugin


@pytest.fixture
def mock_config():
    """构造 Mock 配置文件管理器"""
    cfg = MagicMock(spec=ConfigManager)

    # 模拟 anomaly_detector 配置项
    anomaly_cfg = MagicMock()
    anomaly_cfg.enabled = True
    anomaly_cfg.backend = "statistical"
    anomaly_cfg.roi_classes = []
    anomaly_cfg.anomaly_threshold = 0.5
    anomaly_cfg.vlm_prompt = "是否存在缺陷？"
    anomaly_cfg.statistical_method = "contrast"
    anomaly_cfg.model_path = ""

    # 模拟 vlm 配置项
    vlm_cfg = MagicMock()
    vlm_cfg.backend = "mock"

    cfg.plugins = MagicMock()
    cfg.plugins.anomaly_detector = anomaly_cfg
    cfg.vlm = vlm_cfg

    # Stub get 方法，防 get 获取到 MagicMock 导致真值判定失准
    def get_val(key, default=None):
        if key == "api.max_detection_upload_bytes":
            return 52_428_800
        if key == "plugins.ocr.enabled":
            return False
        if key == "plugins.anomaly_detector.enabled":
            return anomaly_cfg.enabled
        if key == "plugins.anomaly_detector.roi_classes":
            return anomaly_cfg.roi_classes
        if key == "vlm.backend":
            return vlm_cfg.backend
        return default

    cfg.get.side_effect = get_val

    return cfg


def test_config_loading_and_fallback(mock_config):
    """测试配置读取与未启用情况下的快速返回"""
    # 1. 正常启用
    plugin = AnomalyDetectorPlugin(mock_config)
    plugin.start()
    assert plugin.is_running is True
    assert plugin.backend == "statistical"

    # 构造假图片
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    res = plugin.detect(img)
    assert "has_anomaly" in res
    assert "anomaly_score" in res

    # 2. 禁用状态
    mock_config.plugins.anomaly_detector.enabled = False
    plugin_disabled = AnomalyDetectorPlugin(mock_config)
    plugin_disabled.start()
    assert plugin_disabled.is_running is False

    res_disabled = plugin_disabled.detect(img)
    assert res_disabled["has_anomaly"] is False
    assert "warnings" in res_disabled


def test_statistical_contrast_method(mock_config):
    """测试 statistical (contrast) 灰度局部对比度方差的特征提取"""
    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "statistical"
    mock_config.plugins.anomaly_detector.statistical_method = "contrast"

    plugin = AnomalyDetectorPlugin(mock_config)
    plugin.start()

    # 1. 均值平滑图像 (低对比度，异常得分应极低)
    img_flat = np.ones((100, 100, 3), dtype=np.uint8) * 128
    res_flat = plugin.detect(img_flat)
    assert res_flat["has_anomaly"] is False
    assert res_flat["anomaly_score"] < 0.2

    # 2. 局部剧烈变化的图像 (大斑块高对比度，异常得分显著提高)
    img_var = np.ones((100, 100, 3), dtype=np.uint8) * 128
    img_var[40:60, 40:60, :] = 255  # 注入强对比度污块
    res_var = plugin.detect(img_var)
    assert res_var["anomaly_score"] > res_flat["anomaly_score"]


def test_statistical_edge_method(mock_config):
    """测试 statistical (edge) 局部拉普拉斯高频突变边缘密度的特征提取"""
    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "statistical"
    mock_config.plugins.anomaly_detector.statistical_method = "edge"

    plugin = AnomalyDetectorPlugin(mock_config)
    plugin.start()

    # 平滑图 vs. 边缘强烈图
    img_flat = np.ones((100, 100, 3), dtype=np.uint8) * 128
    res_flat = plugin.detect(img_flat)

    img_edges = np.zeros((100, 100, 3), dtype=np.uint8)
    # 绘制高频白线
    cv2.line(img_edges, (0, 0), (99, 99), (255, 255, 255), 2)
    cv2.line(img_edges, (0, 99), (99, 0), (255, 255, 255), 2)

    res_edges = plugin.detect(img_edges)
    assert res_edges["anomaly_score"] > res_flat["anomaly_score"]


def test_mock_backend(mock_config):
    """测试 mock 确定的范围生成"""
    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "mock"

    plugin = AnomalyDetectorPlugin(mock_config)
    plugin.start()

    img = np.ones((50, 50, 3), dtype=np.uint8) * 200
    res = plugin.detect(img)
    assert "has_anomaly" in res
    assert 0.0 <= res["anomaly_score"] <= 1.0


def test_mock_backend_is_deterministic(mock_config):
    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "mock"
    plugin = AnomalyDetectorPlugin(mock_config)
    plugin.start()
    image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)

    first = plugin.detect(image)
    second = plugin.detect(image.copy())

    assert first == second


@patch("yolov8.vlm.vlm_manager.VLMManager")
def test_vlm_backend(MockVLMManager, mock_config):
    """测试 VLM 后端与关键字比对判定机制"""
    # 模拟 VLMManager 的实例
    mock_vlm_instance = MagicMock()
    MockVLMManager.return_value = mock_vlm_instance

    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "vlm"
    mock_config.plugins.anomaly_detector.vlm_prompt = "是否有物理缺陷？"

    plugin = AnomalyDetectorPlugin(mock_config)

    # Mock VLM 返回 '是，该表面有裂纹'
    mock_vlm_instance.generate.return_value = "是，该表面有裂纹"
    plugin.start()

    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    res_yes = plugin.detect(img)
    assert res_yes["has_anomaly"] is True
    assert res_yes["anomaly_score"] == 0.95

    # Mock VLM 返回 '正常'
    mock_vlm_instance.generate.return_value = "没有发现任何缺陷，一切正常"
    res_no = plugin.detect(img)
    assert res_no["has_anomaly"] is False
    assert res_no["anomaly_score"] == 0.05


def test_api_detection_cascade_integration(mock_config):
    """测试 API 检测服务的 process_image 级联整合"""
    # 模拟 API 运行时上下文
    runtime = MagicMock()
    runtime.config = mock_config
    runtime.model_cache = {}
    runtime.current_model_path = "demo.pt"
    runtime.model_path_for_engine.return_value = None

    from yolov8.api.detection_service import DetectionService

    class FakeHTTPException(Exception):
        def __init__(self, status_code, detail):
            self.status_code = status_code
            self.detail = detail
            super().__init__(detail)

    service = DetectionService(
        runtime=runtime,
        logger=MagicMock(),
        http_exception_cls=FakeHTTPException,
        inference_deps_available=True,
        cv2_module=cv2,
        np_module=np,
    )

    # 1. 模拟检测返回值：一个芯片框
    fake_results = [
        {
            "class_id": 1,
            "class_name": "chip",
            "confidence": 0.9,
            "bbox": [10, 10, 40, 40],
        }
    ]
    service.run_image_inference = MagicMock(return_value=fake_results)

    # 构造一幅模拟图像字节
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # 写入局部亮区代表缺陷
    img[15:35, 15:35, :] = 200
    _, buffer = cv2.imencode(".jpg", img)
    image_bytes = buffer.tobytes()

    # 启用无监督异常检测，但 roi_classes 为空 (对整图执行全局异常检测)
    mock_config.plugins.anomaly_detector.enabled = True
    mock_config.plugins.anomaly_detector.backend = "mock"
    mock_config.plugins.anomaly_detector.roi_classes = []

    response = service.process_image(image_bytes, "demo.pt", 0.5, 0.5, 640)
    assert response["success"] is True
    assert "anomaly_result" in response
    assert response["anomaly_result"]["backend"] == "mock"

    # 启用无监督异常检测，且设置了 roi_classes = ["chip"] (执行特定目标的级联 ROI 异常检测)
    mock_config.plugins.anomaly_detector.roi_classes = ["chip"]
    response_roi = service.process_image(image_bytes, "demo.pt", 0.5, 0.5, 640)

    assert response_roi["success"] is True
    assert "anomaly_result" not in response_roi  # 根节点不应该有全局结果
    assert "anomaly_result" in response_roi["detections"][0]  # 应该挂载在芯片的检测项中
    assert response_roi["detections"][0]["anomaly_result"]["backend"] == "mock"
