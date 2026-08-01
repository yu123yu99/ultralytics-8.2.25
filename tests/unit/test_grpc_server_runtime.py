import base64
import io
import json
import threading
import time
from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest
from PIL import Image

from yolov8.api import grpc_server


class _Config:
    def __init__(self, values=None):
        self._values = {
            "prediction.model_path": "weights/test.pt",
            "api.grpc.bind_host": "127.0.0.1",
            "api.grpc.port": 50051,
            "api.grpc.max_workers": 2,
            "api.grpc.max_batch_size": 2,
            "api.grpc.max_receive_message_bytes": 1024 * 1024,
            "api.grpc.max_send_message_bytes": 1024 * 1024,
            "api.grpc.max_image_pixels": 1_000_000,
            "api.grpc.shutdown_grace_sec": 0.0,
            "api.grpc.stop_poll_interval_sec": 0.01,
            "api.grpc.device": "cpu",
        }
        self._values.update(values or {})

    def get(self, key, default=None):
        return self._values.get(key, default)


class _Context:
    def __init__(self, *, active=True):
        self.code = None
        self.details = None
        self.active = active

    def set_code(self, code):
        self.code = code

    def set_details(self, details):
        self.details = details

    def is_active(self):
        return self.active


class _FakeModel:
    def __init__(self):
        self.predict_calls = 0
        self.batch_calls = 0
        self.closed = 0
        self.target_device = None
        self.predict_result = {}
        self.batch_result = None
        self.predict_error = None

    def eval(self):
        return self

    def to(self, device):
        self.target_device = device
        return self

    def predict(self, image):
        self.predict_calls += 1
        if self.predict_error is not None:
            raise self.predict_error
        return self.predict_result

    def predict_batch(self, images, batch_size):
        self.batch_calls += 1
        if self.batch_result is not None:
            return self.batch_result
        return [{} for _ in images]

    def close(self):
        self.closed += 1


@pytest.fixture
def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _make_servicer(monkeypatch, model=None, **config_overrides):
    model = model or _FakeModel()
    monkeypatch.setattr(grpc_server.ModelServicer, "_load_model", lambda self: model)
    servicer = grpc_server.ModelServicer(config_manager=_Config(config_overrides))
    return servicer, model


def test_deserializers_reject_invalid_json_base64_and_frame_id():
    with pytest.raises(ValueError, match="valid base64"):
        grpc_server._decode_image_field("%%%")

    with pytest.raises(ValueError, match="JSON payload is invalid"):
        grpc_server._deserialize_predict_request(b'{"image_data":')

    payload = json.dumps({"image_data": "", "frame_id": 123}).encode()
    with pytest.raises(ValueError, match="frame_id must be a string"):
        grpc_server._deserialize_predict_request(payload)


def test_predict_formats_detections_and_defaults_missing_metadata(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.predict_result = {
        "boxes": [[1, 2, 3, 4], [5, 6, 7, 8]],
        "scores": [0.75],
        "class_ids": [2],
        "class_names": ["part"],
        "inference_time": 0.01,
    }

    response = servicer.Predict(SimpleNamespace(image_data=image_bytes), _Context())

    assert response == {
        "success": True,
        "detections": [
            {"bbox": [1, 2, 3, 4], "confidence": 0.75, "class_id": 2, "class_name": "part"},
            {"bbox": [5, 6, 7, 8], "confidence": 0.0, "class_id": 0, "class_name": "unknown"},
        ],
        "inference_time": 0.01,
    }


def test_predict_exposes_degraded_backend_status(monkeypatch, image_bytes):
    model = _FakeModel()
    model.backend_status = {
        "backend": "openvino",
        "admission": "emergency",
        "acceptance": "failed",
        "degraded": True,
    }
    servicer, _ = _make_servicer(monkeypatch, model=model)

    response = servicer.Predict(
        SimpleNamespace(image_data=image_bytes),
        _Context(),
    )

    assert response["backend_status"] == model.backend_status

    batch_response = servicer.PredictBatch(
        SimpleNamespace(images=[image_bytes]),
        _Context(),
    )
    stream_response = list(
        servicer.StreamPredict(
            iter(
                [
                    SimpleNamespace(
                        image_data=image_bytes,
                        frame_id="frame-1",
                    )
                ]
            ),
            _Context(),
        )
    )[0]

    assert batch_response["backend_status"] == model.backend_status
    assert stream_response["backend_status"] == model.backend_status

    model.backend_status = {
        "backend": "pytorch",
        "admission": "production",
        "acceptance": "passed",
        "degraded": False,
        "recovery": {"state": "recovered", "attempt_count": 2},
    }
    recovered_response = servicer.Predict(
        SimpleNamespace(image_data=image_bytes),
        _Context(),
    )

    assert recovered_response["backend_status"] == model.backend_status


@pytest.mark.parametrize(
    ("payload", "overrides"),
    [
        (b"", {}),
        (b"not-an-image", {}),
        (b"12345", {"api.grpc.max_receive_message_bytes": 4}),
    ],
)
def test_predict_rejects_invalid_or_oversized_images(monkeypatch, payload, overrides):
    servicer, model = _make_servicer(monkeypatch, **overrides)
    context = _Context()

    response = servicer.Predict(SimpleNamespace(image_data=payload), context)

    assert response == {"success": False, "error": "invalid image request"}
    assert context.code is grpc.StatusCode.INVALID_ARGUMENT
    assert context.details == "invalid image request"
    assert model.predict_calls == 0


def test_predict_enforces_pixel_limit(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch, **{"api.grpc.max_image_pixels": 4})
    context = _Context()

    response = servicer.Predict(SimpleNamespace(image_data=image_bytes), context)

    assert response["success"] is False
    assert context.code is grpc.StatusCode.INVALID_ARGUMENT
    assert model.predict_calls == 0


def test_predict_hides_internal_model_error(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.predict_error = RuntimeError("secret model path and state")
    context = _Context()

    response = servicer.Predict(SimpleNamespace(image_data=image_bytes), context)

    assert response == {"success": False, "error": "inference failed"}
    assert context.code is grpc.StatusCode.INTERNAL
    assert "secret" not in context.details


@pytest.mark.parametrize("images", [[], [b"x", b"y", b"z"]])
def test_batch_rejects_empty_and_oversized_requests_before_decoding(monkeypatch, images):
    servicer, model = _make_servicer(monkeypatch)
    context = _Context()

    response = servicer.PredictBatch(SimpleNamespace(images=images), context)

    assert response == {"success": False, "error": "invalid batch request"}
    assert context.code is grpc.StatusCode.INVALID_ARGUMENT
    assert model.batch_calls == 0


def test_batch_rejects_mismatched_model_result(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.batch_result = []
    context = _Context()

    response = servicer.PredictBatch(SimpleNamespace(images=[image_bytes]), context)

    assert response == {"success": False, "error": "batch inference failed"}
    assert context.code is grpc.StatusCode.INTERNAL


def test_batch_success_and_non_list_validation(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.batch_result = [{"boxes": []}]

    success = servicer.PredictBatch(SimpleNamespace(images=[image_bytes]), _Context())
    invalid_context = _Context()
    invalid = servicer.PredictBatch(SimpleNamespace(images="not-a-list"), invalid_context)

    assert success == {"success": True, "results": [[]]}
    assert invalid == {"success": False, "error": "invalid batch request"}
    assert invalid_context.code is grpc.StatusCode.INVALID_ARGUMENT


def test_predict_rejects_non_binary_input_and_invalid_model_result(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    invalid_input_context = _Context()

    invalid_input = servicer.Predict(SimpleNamespace(image_data=object()), invalid_input_context)
    model.predict_result = []
    invalid_result_context = _Context()
    invalid_result = servicer.Predict(SimpleNamespace(image_data=image_bytes), invalid_result_context)

    assert invalid_input == {"success": False, "error": "invalid image request"}
    assert invalid_input_context.code is grpc.StatusCode.INVALID_ARGUMENT
    assert invalid_result == {"success": False, "error": "inference failed"}
    assert invalid_result_context.code is grpc.StatusCode.INTERNAL


def test_shared_model_inference_is_serialized(monkeypatch, image_bytes):
    class ConcurrentModel(_FakeModel):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.state_lock = threading.Lock()

        def predict(self, image):
            with self.state_lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.02)
            with self.state_lock:
                self.active -= 1
            return {}

    model = ConcurrentModel()
    servicer, _ = _make_servicer(monkeypatch, model=model)
    request = SimpleNamespace(image_data=image_bytes)
    threads = [threading.Thread(target=servicer.Predict, args=(request, _Context())) for _ in range(4)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=1.0)

    assert all(not thread.is_alive() for thread in threads)
    assert model.max_active == 1


def test_close_waits_for_inflight_inference_and_is_idempotent(monkeypatch, image_bytes):
    class BlockingModel(_FakeModel):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def predict(self, image):
            self.started.set()
            assert self.release.wait(timeout=1.0)
            return {}

    model = BlockingModel()
    servicer, _ = _make_servicer(monkeypatch, model=model)
    inference_thread = threading.Thread(
        target=servicer.Predict,
        args=(SimpleNamespace(image_data=image_bytes), _Context()),
    )
    close_thread = threading.Thread(target=servicer.close)

    inference_thread.start()
    assert model.started.wait(timeout=1.0)
    close_thread.start()
    time.sleep(0.02)
    assert close_thread.is_alive()

    model.release.set()
    inference_thread.join(timeout=1.0)
    close_thread.join(timeout=1.0)
    servicer.close()

    assert not inference_thread.is_alive()
    assert not close_thread.is_alive()
    assert model.closed == 1
    context = _Context()
    response = servicer.Predict(SimpleNamespace(image_data=image_bytes), context)
    assert response == {"success": False, "error": "inference failed"}
    assert context.code is grpc.StatusCode.INTERNAL


def test_close_continues_when_nested_model_cleanup_fails(monkeypatch):
    class FailingInner:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            raise RuntimeError("cleanup failed")

    model = _FakeModel()
    model.model = FailingInner()
    servicer, _ = _make_servicer(monkeypatch, model=model)

    servicer.close()

    assert model.closed == 1
    assert model.model.close_calls == 1
    assert servicer.model is None


def test_rpc_error_supports_context_without_mutator_methods():
    response = grpc_server.ModelServicer._rpc_error(object(), grpc.StatusCode.INTERNAL, "failed")

    assert response == {"success": False, "error": "failed"}


def test_stream_stops_before_consuming_requests_when_context_is_inactive(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    requests = [SimpleNamespace(image_data=image_bytes, frame_id="frame-1")]

    responses = list(servicer.StreamPredict(iter(requests), _Context(active=False)))

    assert responses == []
    assert model.predict_calls == 0


def test_stream_returns_sanitized_per_frame_errors(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.predict_error = RuntimeError("private failure")
    requests = [
        SimpleNamespace(image_data=b"bad", frame_id="bad-image"),
        SimpleNamespace(image_data=image_bytes, frame_id="bad-model"),
    ]

    responses = list(servicer.StreamPredict(iter(requests), _Context()))

    assert responses == [
        {"success": False, "frame_id": "bad-image", "error": "invalid image request"},
        {"success": False, "frame_id": "bad-model", "error": "inference failed"},
    ]
    assert all("private" not in response["error"] for response in responses)


def test_serve_bind_failure_closes_servicer_and_executor(monkeypatch):
    state = {}

    class FakeExecutor:
        def __init__(self, max_workers):
            state["max_workers"] = max_workers
            state["executor"] = self
            self.shutdown_called = False

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_called = wait and cancel_futures

    class FakeServer:
        def add_generic_rpc_handlers(self, handlers):
            state["handlers"] = handlers

        def add_insecure_port(self, address):
            state["address"] = address
            return 0

    class FakeServicer:
        def __init__(self, *args, **kwargs):
            state["servicer"] = self
            self.closed = False

        def Predict(self, request, context):
            return {}

        def PredictBatch(self, request, context):
            return {}

        def StreamPredict(self, request_iterator, context):
            yield from ()

        def close(self):
            self.closed = True

    monkeypatch.setattr(grpc_server.futures, "ThreadPoolExecutor", FakeExecutor)
    monkeypatch.setattr(grpc_server.grpc, "server", lambda executor, *, options: FakeServer())
    monkeypatch.setattr(grpc_server, "ModelServicer", FakeServicer)

    with pytest.raises(OSError, match="Unable to bind"):
        grpc_server.serve(config_manager=_Config())

    assert state["servicer"].closed is True
    assert state["executor"].shutdown_called is True


def test_serve_cleans_up_when_server_terminates_itself(monkeypatch):
    state = {}

    class FakeExecutor:
        def __init__(self, max_workers):
            state["executor"] = self
            self.shutdown_called = False

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_called = wait and cancel_futures

    class StopResult:
        def wait(self):
            state["stop_waited"] = True

    class FakeServer:
        def add_generic_rpc_handlers(self, handlers):
            pass

        def add_insecure_port(self, address):
            return 50051

        def start(self):
            state["started"] = True

        def wait_for_termination(self, timeout=None):
            state["wait_timeout"] = timeout
            return True

        def stop(self, grace):
            state["stop_grace"] = grace
            return StopResult()

    class FakeServicer:
        def __init__(self, *args, **kwargs):
            pass

        def Predict(self, request, context):
            return {}

        def PredictBatch(self, request, context):
            return {}

        def StreamPredict(self, request_iterator, context):
            yield from ()

    monkeypatch.setattr(grpc_server.futures, "ThreadPoolExecutor", FakeExecutor)
    monkeypatch.setattr(grpc_server.grpc, "server", lambda executor, *, options: FakeServer())
    monkeypatch.setattr(grpc_server, "ModelServicer", FakeServicer)

    grpc_server.serve(config_manager=_Config(), stop_event=threading.Event())

    assert state["started"] is True
    assert state["wait_timeout"] == pytest.approx(0.01)
    assert state["stop_grace"] == pytest.approx(0.0)
    assert state["stop_waited"] is True
    assert state["executor"].shutdown_called is True


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("api.grpc.port", 65536),
        ("api.grpc.max_workers", 0),
        ("api.grpc.max_batch_size", 0),
        ("api.grpc.max_receive_message_bytes", 0),
        ("api.grpc.max_send_message_bytes", 0),
        ("api.grpc.max_image_pixels", 0),
        ("api.grpc.shutdown_grace_sec", -0.1),
    ],
)
def test_resolve_config_rejects_invalid_runtime_limits(key, value):
    with pytest.raises(ValueError):
        grpc_server.resolve_grpc_server_config(config_manager=_Config({key: value}))


def test_real_grpc_unary_and_stream_round_trip(monkeypatch, image_bytes):
    servicer, model = _make_servicer(monkeypatch)
    model.predict_result = {
        "boxes": [[1, 2, 3, 4]],
        "scores": [0.9],
        "class_ids": [1],
        "class_names": ["ok"],
    }
    executor = futures.ThreadPoolExecutor(max_workers=2)
    server = grpc.server(executor)
    grpc_server.register_model_service(server, servicer)
    port = server.add_insecure_port("127.0.0.1:0")
    assert port > 0
    server.start()

    payload = json.dumps(
        {
            "image_data": base64.b64encode(image_bytes).decode("ascii"),
            "frame_id": "frame-1",
        }
    ).encode()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=3.0)
            predict = channel.unary_unary(
                f"/{grpc_server.GRPC_MODEL_SERVICE_NAME}/{grpc_server.GRPC_PREDICT_METHOD}",
                request_serializer=lambda value: value,
                response_deserializer=lambda value: json.loads(value.decode()),
            )
            stream = channel.stream_stream(
                f"/{grpc_server.GRPC_MODEL_SERVICE_NAME}/{grpc_server.GRPC_STREAM_PREDICT_METHOD}",
                request_serializer=lambda value: value,
                response_deserializer=lambda value: json.loads(value.decode()),
            )

            unary_response = predict(payload, timeout=3.0)
            stream_responses = list(stream(iter([payload]), timeout=3.0))
    finally:
        server.stop(0).wait()
        servicer.close()
        executor.shutdown(wait=True, cancel_futures=True)

    assert unary_response["success"] is True
    assert unary_response["detections"][0]["class_name"] == "ok"
    assert stream_responses[0]["success"] is True
    assert stream_responses[0]["frame_id"] == "frame-1"
