import builtins
import base64
import json
import threading

import pytest

from yolov8.api import grpc_config, grpc_server


_GRPC_RESOURCE_CONFIG = {
    "api.grpc.max_receive_message_bytes": 16 * 1024 * 1024,
    "api.grpc.max_send_message_bytes": 16 * 1024 * 1024,
    "api.grpc.max_image_pixels": 40_000_000,
    "api.grpc.shutdown_grace_sec": 1.0,
}


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _FakeGrpcServer:
    def __init__(self):
        self.addresses = []
        self.generic_handlers = []
        self.started = False
        self.waited = False
        self.stopped_with = None

    def add_generic_rpc_handlers(self, handlers):
        self.generic_handlers.extend(handlers)

    def add_insecure_port(self, address):
        self.addresses.append(address)
        return int(address.rsplit(":", 1)[-1])

    def start(self):
        self.started = True

    def wait_for_termination(self):
        self.waited = True

    def stop(self, grace):
        self.stopped_with = grace


def _fail_print(*args, **kwargs):
    raise AssertionError("runtime status must use logger instead of print")


def test_resolve_grpc_server_config_uses_unified_config(monkeypatch):
    monkeypatch.setattr(grpc_config.torch.cuda, "is_available", lambda: False)
    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "prediction.model_path": "weights/custom.pt",
            "api.grpc.bind_host": "127.0.0.1",
            "api.grpc.port": "5051",
            "api.grpc.max_workers": "3",
            "api.grpc.max_batch_size": "4",
            "api.grpc.device": "cpu",
        }
    )

    resolved = grpc_server.resolve_grpc_server_config(config_manager=cfg)

    assert resolved.model_path == "weights/custom.pt"
    assert resolved.bind_host == "127.0.0.1"
    assert resolved.port == 5051
    assert resolved.max_workers == 3
    assert resolved.max_batch_size == 4
    assert resolved.max_receive_message_bytes == 16 * 1024 * 1024
    assert resolved.max_send_message_bytes == 16 * 1024 * 1024
    assert resolved.max_image_pixels == 40_000_000
    assert resolved.shutdown_grace_sec == pytest.approx(1.0)
    assert resolved.device == "cpu"


def test_resolve_grpc_server_config_explicit_args_override_config(monkeypatch):
    monkeypatch.setattr(grpc_config.torch.cuda, "is_available", lambda: True)
    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "model.path": "weights/config.pt",
            "api.host": "0.0.0.0",
            "cluster.port": 50051,
            "api.grpc.max_workers": 2,
            "api.grpc.max_batch_size": 8,
            "api.grpc.device": "auto",
        }
    )

    resolved = grpc_server.resolve_grpc_server_config(
        config_manager=cfg,
        model_path="weights/override.pt",
        bind_host="localhost",
        port=60001,
        max_workers=5,
        max_batch_size=6,
        device="cpu",
    )

    assert resolved.model_path == "weights/override.pt"
    assert resolved.bind_host == "localhost"
    assert resolved.port == 60001
    assert resolved.max_workers == 5
    assert resolved.max_batch_size == 6
    assert resolved.device == "cpu"


def test_resolve_grpc_server_config_auto_device_uses_cuda_when_available(monkeypatch):
    monkeypatch.setattr(grpc_config.torch.cuda, "is_available", lambda: True)
    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "model.path": "weights/model.pt",
            "api.grpc.bind_host": "[::]",
            "api.grpc.port": 50051,
            "api.grpc.max_workers": 10,
            "api.grpc.max_batch_size": 8,
            "api.grpc.device": "auto",
        }
    )

    resolved = grpc_server.resolve_grpc_server_config(config_manager=cfg)

    assert resolved.device == "cuda"


def test_serve_uses_config_without_printing(monkeypatch):
    monkeypatch.setattr(builtins, "print", _fail_print)
    fake_server = _FakeGrpcServer()
    constructed = {}

    def fake_grpc_server(executor, *, options):
        constructed["executor"] = executor
        constructed["options"] = options
        return fake_server

    class FakeServicer:
        def __init__(
            self,
            model_path,
            *,
            device,
            max_batch_size,
            max_image_bytes,
            max_image_pixels,
            config_manager,
        ):
            constructed["servicer"] = {
                "model_path": model_path,
                "device": device,
                "max_batch_size": max_batch_size,
                "max_image_bytes": max_image_bytes,
                "max_image_pixels": max_image_pixels,
                "config_manager": config_manager,
            }

        def Predict(self, request, context):
            return {}

        def PredictBatch(self, request, context):
            return {}

        def StreamPredict(self, request_iterator, context):
            yield from ()

        def close(self):
            constructed["servicer_closed"] = True

    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "prediction.model_path": "weights/grpc.pt",
            "api.grpc.bind_host": "127.0.0.1",
            "api.grpc.port": 61000,
            "api.grpc.max_workers": 2,
            "api.grpc.max_batch_size": 5,
            "api.grpc.device": "cpu",
        }
    )

    monkeypatch.setattr(grpc_server.grpc, "server", fake_grpc_server)
    monkeypatch.setattr(grpc_server, "ModelServicer", FakeServicer)

    grpc_server.serve(config_manager=cfg)

    assert fake_server.addresses == ["127.0.0.1:61000"]
    assert fake_server.generic_handlers
    assert fake_server.started is True
    assert fake_server.waited is True
    assert constructed["servicer"] == {
        "model_path": "weights/grpc.pt",
        "device": "cpu",
        "max_batch_size": 5,
        "max_image_bytes": 16 * 1024 * 1024,
        "max_image_pixels": 40_000_000,
        "config_manager": cfg,
    }
    assert constructed["options"] == (
        ("grpc.max_receive_message_length", 16 * 1024 * 1024),
        ("grpc.max_send_message_length", 16 * 1024 * 1024),
    )
    assert constructed["servicer_closed"] is True
    assert fake_server.stopped_with == pytest.approx(1.0)


def test_serve_accepts_gui_stop_event_and_stops_server(monkeypatch):
    fake_server = _FakeGrpcServer()
    fake_server.wait_calls = 0
    stop_event = threading.Event()
    constructed = {}

    def fake_grpc_server(executor, *, options):
        constructed["executor"] = executor
        constructed["options"] = options
        return fake_server

    def fake_wait_for_termination(timeout=None):
        fake_server.waited = True
        fake_server.wait_calls += 1
        fake_server.wait_timeout = timeout
        stop_event.set()
        return False

    class FakeServicer:
        def __init__(
            self,
            model_path,
            *,
            device,
            max_batch_size,
            max_image_bytes,
            max_image_pixels,
            config_manager,
        ):
            constructed["servicer"] = {
                "model_path": model_path,
                "device": device,
                "max_batch_size": max_batch_size,
                "max_image_bytes": max_image_bytes,
                "max_image_pixels": max_image_pixels,
                "config_manager": config_manager,
            }

        def Predict(self, request, context):
            return {}

        def PredictBatch(self, request, context):
            return {}

        def StreamPredict(self, request_iterator, context):
            yield from ()

        def close(self):
            constructed["servicer_closed"] = True

    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "prediction.model_path": "weights/grpc.pt",
            "api.grpc.bind_host": "127.0.0.1",
            "api.grpc.port": 61000,
            "api.grpc.max_workers": 2,
            "api.grpc.max_batch_size": 5,
            "api.grpc.device": "cpu",
            "api.grpc.stop_poll_interval_sec": 0.05,
        }
    )

    fake_server.wait_for_termination = fake_wait_for_termination
    monkeypatch.setattr(grpc_server.grpc, "server", fake_grpc_server)
    monkeypatch.setattr(grpc_server, "ModelServicer", FakeServicer)

    grpc_server.serve(config_manager=cfg, stop_event=stop_event)

    assert fake_server.started is True
    assert fake_server.generic_handlers
    assert fake_server.waited is True
    assert fake_server.wait_calls == 1
    assert fake_server.wait_timeout == pytest.approx(0.05)
    assert fake_server.stopped_with == pytest.approx(1.0)
    assert constructed["servicer_closed"] is True


def test_model_servicer_only_requires_model_service_config(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.target_device = None

        def eval(self):
            return None

        def to(self, device):
            self.target_device = device

    class FakeServicer(grpc_server.ModelServicer):
        def _load_model(self):
            self.loaded_path = self.model_path
            return FakeModel()

    cfg = _Config(
        {
            **_GRPC_RESOURCE_CONFIG,
            "api.grpc.max_batch_size": 7,
            "api.grpc.device": "cpu",
        }
    )

    servicer = FakeServicer("weights/service-only.pt", config_manager=cfg)

    assert servicer.loaded_path.name == "service-only.pt"
    assert servicer.max_batch_size == 7
    assert servicer.max_image_bytes == 16 * 1024 * 1024
    assert servicer.max_image_pixels == 40_000_000
    assert servicer.device == "cpu"


def test_resolve_grpc_server_config_requires_complete_config():
    cfg = _Config({})

    with pytest.raises(ValueError, match="Missing gRPC server configuration"):
        grpc_server.resolve_grpc_server_config(config_manager=cfg)


def test_register_model_service_adds_callable_handlers():
    fake_server = _FakeGrpcServer()

    class FakeServicer:
        def Predict(self, request, context):
            return {"success": True}

        def PredictBatch(self, request, context):
            return {"success": True, "results": []}

        def StreamPredict(self, request_iterator, context):
            yield from ()

    grpc_server.register_model_service(fake_server, FakeServicer())

    assert len(fake_server.generic_handlers) == 1


def test_json_predict_request_supports_base64_payload():
    payload = json.dumps(
        {
            "image_data": base64.b64encode(b"image-bytes").decode("ascii"),
            "frame_id": "frame-001",
        }
    ).encode("utf-8")

    request = grpc_server._deserialize_predict_request(payload)

    assert request.image_data == b"image-bytes"
    assert request.frame_id == "frame-001"


def test_json_response_serializer_keeps_chinese_text():
    encoded = grpc_server._serialize_json_response({"success": False, "error": "推理失败"})

    assert json.loads(encoded.decode("utf-8")) == {"success": False, "error": "推理失败"}
