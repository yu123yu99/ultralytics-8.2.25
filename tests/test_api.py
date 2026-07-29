"""tests/test_api.py — 由QA智能体维护"""

import importlib

import pytest
import numpy as np
import cv2
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def mock_cfg():
    cfg = MagicMock()

    def get_side_effect(key, default=None):
        return {
            "api.max_concurrent_requests": 4,
            "api.max_requests": 100,
            "api.time_window": 60.0,
            "api.rate_limit_max_clients": 10000,
            "api.bootstrap_key_id": "default",
            "api.bootstrap_key_env": "YOLOV8_API_KEY",
            "api.bootstrap_key_permissions": ["*"],
            "api.bootstrap_key_min_length": 32,
            "api.allow_ephemeral_bootstrap_key": True,
            "api.oom_memory_threshold_gb": 2.0,
            "api.max_detection_upload_bytes": 52428800,
            "api.detection_upload_chunk_bytes": 1048576,
            "api.max_detection_batch_files": 16,
            "api.host": "0.0.0.0",
            "api.port": 8000,
            "logging.level": "INFO",
            "model.weights_path": "yolov8n.pt",
            "inference.conf_threshold": 0.25,
            "inference.iou_threshold": 0.45,
            "inference.img_size": 640,
            "inference.half_precision": False,
            "inference.device": "cpu",
        }.get(key, default)

    cfg.get.side_effect = get_side_effect
    return cfg


@pytest.fixture
def client(mock_cfg):
    api_server = importlib.import_module("yolov8.api.server")

    with patch.object(api_server, "get_model") as mock_get_model:
        # 伪造 get_model 响应
        mock_engine = MagicMock()
        mock_res = MagicMock()

        # 按照 process_image 函数需要的 detections 格式返回
        # 结果将被包装成 DetectionBox 一样的带 .x1 .y1 .x2 .y2 属性结构（因为服务代码读取 obj.x1 等）
        det = MagicMock()
        det.class_id = 0
        det.class_name = "person"
        det.confidence = 0.95
        det.x1, det.y1, det.x2, det.y2 = 10, 20, 100, 200
        mock_res.detections = [det]

        mock_engine.predict.return_value = mock_res
        mock_get_model.return_value = mock_engine

        # 拉起我们的 Fast API 并获取 Mock 测试终端
        test_app = api_server.create_app(mock_cfg)
        with TestClient(test_app) as test_client:
            api_middleware = test_app.state.api_middleware
            if api_middleware and getattr(api_middleware, "auth_enabled", False):
                api_key = api_middleware.authenticator.create_api_key(
                    key_id="pytest",
                    permissions=["*"],
                    expires_in=None,
                )
                test_client.headers.update({"X-API-Key": api_key})
            yield test_client


def _make_image_bytes() -> bytes:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


class TestDetectEndpoint:
    def test_valid_image_returns_200(self, client):
        resp = client.post(
            "/api/v1/detect/image",
            files={"file": ("test.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert (
            data.get("success") is True or data.get("success") is None
        )  # 视新旧接口约定

    def test_invalid_file_returns_400_or_422(self, client):
        """上传破坏型非图片文件返回非 200 （通常是 422 验证报错或内部 400 不可视处理）"""
        resp = client.post(
            "/api/v1/detect/image",
            files={
                "file": (
                    "test.txt",
                    b"not an image totally fake data bytes string format",
                    "text/plain",
                )
            },
        )
        assert resp.status_code in [400, 422, 500]
        data = resp.json()
        assert data.get("success") is False
        assert "error" in data

    def test_missing_file_returns_standard_validation_error(self, client):
        resp = client.post("/api/v1/detect/image")
        assert resp.status_code == 422
        data = resp.json()
        assert data.get("success") is False
        assert data.get("error", {}).get("code") == "validation_error"
        assert "details" in data.get("error", {})

    def test_health_endpoint_returns_200(self, client):
        # 检查是否正常探针健康状况
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "healthy" or data.get("status") == "ok"
        assert "cached_models" in data

    def test_healthz_endpoint_returns_200(self, client):
        resp = client.get("/healthz", headers={"X-API-Key": ""})
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "healthy" or data.get("status") == "ok"

    def test_concurrency_queue_limit_503(self, client, mock_cfg):
        original_get = mock_cfg.get.side_effect

        def get_side_effect(key, default=None):
            if key == "api.max_queue_requests":
                return 1
            return original_get(key, default)

        mock_cfg.get.side_effect = get_side_effect

        runtime = client.app.state.runtime
        try:
            runtime.detect_queue_count = 1
            resp = client.post(
                "/api/v1/detect/image",
                files={"file": ("test.jpg", _make_image_bytes(), "image/jpeg")},
            )
            assert resp.status_code == 503
            data = resp.json()
            assert data.get("success") is False
            assert data.get("error", {}).get("code") == "service_unavailable"

            runtime.detect_queue_count = 0
            resp2 = client.post(
                "/api/v1/detect/image",
                files={"file": ("test.jpg", _make_image_bytes(), "image/jpeg")},
            )
            assert resp2.status_code == 200
        finally:
            mock_cfg.get.side_effect = original_get
            runtime.detect_queue_count = 0
