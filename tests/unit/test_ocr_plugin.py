#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR 识别插件单元测试 (tests/unit/test_ocr_plugin.py)
使用 Mock 机制对 PaddleOCR 网络下载进行防护，确保单元测试能在断网或无构建环境下瞬间跑完。
"""

import numpy as np
import threading
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError


# ─── 1. Mock PaddleOCR 底层推理 ──────────────────────────────────────
class MockPaddleOCR:
    """Mock PaddleOCR 类，防止实例化时拉起网络下载"""

    def __init__(self, *args, **kwargs):
        # 故意记录入参以备测试验证
        self.init_kwargs = kwargs

    def ocr(self, img, cls=True):
        # 模拟真实的 PaddleOCR 输出格式: [[ [ [x,y],[x,y]... ], ("text", confidence) ] ...]
        return [[[[[0, 0], [10, 0], [10, 10], [0, 10]], ("REAL-PADDLE-OCR", 0.98)]]]


# 仅导入模块；Mock 通过自动 fixture 按测试安装并由 monkeypatch 回滚。
import yolov8.plugins.ocr_engine  # noqa: E402

from yolov8.utils.common.env_config import ConfigManager  # noqa: E402
from yolov8.utils.common.filesystem_retry import (  # noqa: E402
    FilesystemRetrySettings,
)
from yolov8.plugins.ocr_engine import OCRPlugin  # noqa: E402
from yolov8.utils.system.config_schema import OCRPluginConfig  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OCR_CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_VLM_PROMPT = (
    "Extract and output any characters, codes, numbers or text visible "
    "in this image region directly, without adding any conversational filler."
)


@pytest.fixture(autouse=True)
def _mock_paddle_ocr(monkeypatch):
    monkeypatch.setattr(
        yolov8.plugins.ocr_engine,
        "PaddleOCR",
        MockPaddleOCR,
    )
    monkeypatch.setattr(
        yolov8.plugins.ocr_engine,
        "PADDLE_OCR_AVAILABLE",
        True,
    )


def _vlm_fallback_plugin(analyze) -> OCRPlugin:
    plugin = object.__new__(OCRPlugin)
    plugin.ocr_model = None
    plugin.fallback_mode = "vlm"
    plugin.vlm_manager = SimpleNamespace(analyze=analyze)
    plugin.use_angle_cls = False
    plugin._paddle_api_major = 3
    plugin._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    plugin.vlm_prompt = EXPECTED_VLM_PROMPT
    plugin.vlm_confidence = 0.9
    return plugin


def test_ocr_config_schema_validation():
    """测试 OCR 插件配置项在 Schema 中是否能被正确解析且有默认值"""
    cfg = ConfigManager()
    assert cfg.get("plugins.ocr.enabled") is not None
    assert cfg.get("plugins.ocr.lang") == "ch"
    assert cfg.get("plugins.ocr.fallback_mode") == "vlm"
    assert isinstance(cfg.get("plugins.ocr.roi_classes"), list)
    assert cfg.get("plugins.ocr.vlm_prompt") == EXPECTED_VLM_PROMPT
    assert cfg.get("plugins.ocr.vlm_confidence") == 0.9


def test_ocr_configuration_is_synchronized() -> None:
    expected = OCRPluginConfig().model_dump()
    for path in OCR_CONFIG_PATHS:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert document["plugins"]["ocr"] == expected, path


@pytest.mark.parametrize(
    "overrides",
    [
        {"vlm_prompt": "   "},
        {"vlm_confidence": True},
        {"vlm_confidence": -0.01},
        {"vlm_confidence": 1.01},
        {"fallback_mode": "unsupported"},
    ],
)
def test_ocr_schema_rejects_invalid_fallback_configuration(overrides) -> None:
    with pytest.raises(ValidationError):
        OCRPluginConfig(**overrides)


def test_ocr_plugin_real_activation_mocked():
    """测试在 paddleocr 可用时，OCR 插件是否能成功用匹配的兼容参数初始化并运行"""
    cfg = ConfigManager()
    cfg.set("plugins.ocr.enabled", True)

    plugin = OCRPlugin(cfg)
    plugin.start()

    # 验证使用的是我们的 Mock 类，且加载正常
    assert isinstance(plugin.ocr_model, MockPaddleOCR)
    assert plugin.is_running is True

    # 真实推理分支模拟测试
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    bboxes = [{"box": [10, 10, 40, 40], "class_name": "license_plate"}]

    # 开启所有类别进行识别以防被过滤
    plugin.roi_classes = []
    res = plugin.recognize(img, bboxes)

    assert res[0]["ocr_text"] == "REAL-PADDLE-OCR"
    assert res[0]["ocr_confidence"] == 0.98

    plugin.stop()
    assert plugin.is_running is False


def test_ocr_plugin_fallback_activation(monkeypatch):
    """测试在外部注入失败/依赖失效时，插件是否能正确自愈退避"""
    cfg = ConfigManager()
    cfg.set("plugins.ocr.enabled", True)
    cfg.set("plugins.ocr.fallback_mode", "mock")

    # 模拟未安装环境
    monkeypatch.setattr(yolov8.plugins.ocr_engine, "PADDLE_OCR_AVAILABLE", False)

    plugin = OCRPlugin(cfg)
    plugin.start()

    assert plugin.ocr_model is None
    assert plugin.fallback_mode == "mock"
    assert plugin.is_running is True

    plugin.stop()


def test_ocr_mock_fallback_does_not_inject_fake_high_confidence_text(monkeypatch):
    """Mock 降级不能伪装成高置信真实 OCR 结果。"""
    cfg = ConfigManager()
    cfg.set("plugins.ocr.enabled", True)
    cfg.set("plugins.ocr.fallback_mode", "mock")

    monkeypatch.setattr(yolov8.plugins.ocr_engine, "PADDLE_OCR_AVAILABLE", False)

    plugin = OCRPlugin(cfg)
    plugin.start()

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    text, confidence = plugin._ocr_infer(img)
    results = plugin.recognize(
        img,
        [{"box": [10, 10, 40, 40], "class_name": "license_plate"}],
    )

    assert text is None
    assert confidence == 0.0
    assert "ocr_text" not in results[0]
    assert "ocr_confidence" not in results[0]

    plugin.stop()


def test_vlm_fallback_preserves_result_and_retries_temporary_cleanup(
    monkeypatch,
) -> None:
    analyzed_paths: list[Path] = []

    def analyze(path: str, *, prompt: str):
        assert prompt
        analyzed_paths.append(Path(path))
        return "recognized"

    plugin = _vlm_fallback_plugin(analyze)
    real_unlink = Path.unlink
    attempts = 0

    def transient_unlink(self, *args, **kwargs):
        nonlocal attempts
        if self in analyzed_paths:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated cleanup conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", transient_unlink)

    result = plugin._ocr_infer(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result == ("recognized", 0.90)
    assert attempts == 2
    assert analyzed_paths
    assert all(not path.exists() for path in analyzed_paths)


def test_vlm_fallback_does_not_analyze_when_image_encoding_fails(
    monkeypatch,
) -> None:
    calls = []
    plugin = _vlm_fallback_plugin(
        lambda *_args, **_kwargs: calls.append(True) or "unexpected"
    )
    monkeypatch.setattr(
        yolov8.plugins.ocr_engine.cv2,
        "imwrite",
        lambda *_args, **_kwargs: False,
    )

    result = plugin._ocr_infer(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result == (None, 0.0)
    assert calls == []


def test_vlm_fallback_uses_configured_prompt_and_confidence() -> None:
    captured_prompts = []
    plugin = _vlm_fallback_plugin(
        lambda _path, *, prompt: captured_prompts.append(prompt) or "configured"
    )
    plugin.vlm_prompt = "Read the serial number only."
    plugin.vlm_confidence = 0.73

    result = plugin._ocr_infer(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result == ("configured", 0.73)
    assert captured_prompts == ["Read the serial number only."]


def test_ocr_plugin_recognition_filtering():
    """测试 OCR 识别时的类别过滤功能 (roi_classes)"""
    cfg = ConfigManager()
    cfg.set("plugins.ocr.enabled", True)
    cfg.set("plugins.ocr.roi_classes", ["license_plate"])

    plugin = OCRPlugin(cfg)
    plugin.start()

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    bboxes = [
        {"box": [10, 10, 50, 50], "class_name": "license_plate", "confidence": 0.9},
        {"box": [60, 60, 100, 100], "class_name": "person", "confidence": 0.8},
    ]

    results = plugin.recognize(img, bboxes)

    # 验证过滤
    assert results[0].get("ocr_text") == "REAL-PADDLE-OCR"
    assert "ocr_text" not in results[1]

    plugin.stop()


def test_opcua_client_ocr_push(monkeypatch):
    """测试 OPCUA 客户端对含有 _ocr 后缀的字符节点映射批量推送功能"""
    from yolov8.core.protocols.opcua_client import OPCUAClient

    client = OPCUAClient()

    node_map = {"no_helmet": "ns=2;i=1001", "license_plate_ocr": "ns=2;s=PlateText"}

    detections = [
        {"class_name": "no_helmet", "confidence": 0.8},
        {"class_name": "license_plate", "confidence": 0.9, "ocr_text": "A88888"},
    ]

    captured_pairs = None

    def mock_write_batch(self, pairs, sync=False):
        nonlocal captured_pairs
        captured_pairs = pairs
        return {nid: True for nid in pairs}

    monkeypatch.setattr(OPCUAClient, "write_batch", mock_write_batch)

    client.push_detection_result(detections, node_map, cam_id=0, sync=True)

    assert captured_pairs is not None
    assert captured_pairs["ns=2;i=1001"] == 1
    assert captured_pairs["ns=2;s=PlateText"] == "A88888"


def test_ocr_cascade_in_detection_service(monkeypatch):
    """测试 API 服务层 process_image 级联 OCR 推理逻辑的正确注入和自愈"""
    from yolov8.api.detection_service import DetectionService

    class MockRuntime:
        config = ConfigManager()
        model_cache = {}
        model_lock = threading.Lock()
        current_model_path = "yolov8n.pt"

        def get_detect_semaphore(self):
            return threading.Semaphore(1)

        def model_path_for_engine(self, _engine):
            return None

    MockRuntime.config.set("plugins.ocr.enabled", True)
    MockRuntime.config.set("plugins.ocr.roi_classes", ["license_plate"])

    def mock_run_image_inference(self, model, img, conf, iou, imgsz):
        return [
            {
                "class_id": 0,
                "class_name": "license_plate",
                "confidence": 0.9,
                "bbox": [10, 10, 40, 40],
            },
            {
                "class_id": 1,
                "class_name": "person",
                "confidence": 0.8,
                "bbox": [50, 50, 80, 80],
            },
        ]

    monkeypatch.setattr(
        DetectionService, "run_image_inference", mock_run_image_inference
    )

    import cv2

    service = DetectionService(
        runtime=MockRuntime(),
        logger=logging.getLogger("test"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=cv2,
        np_module=np,
    )

    _, img_encoded = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))
    image_bytes = img_encoded.tobytes()

    res = service.process_image(image_bytes, model=None, conf=0.25, iou=0.45, imgsz=640)

    assert res["success"] is True
    detections = res["detections"]

    assert len(detections) == 2
    assert detections[0]["class_name"] == "license_plate"
    assert detections[0]["ocr_text"] == "REAL-PADDLE-OCR"
    assert detections[0]["ocr_confidence"] == 0.98
    assert "ocr_text" not in detections[1]
