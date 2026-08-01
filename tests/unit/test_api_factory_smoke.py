import importlib.util
import asyncio
import logging
import sys
import threading
import types
from pathlib import Path

import pytest

from yolov8.version import __version__ as APPLICATION_VERSION


SERVER_PATH = Path(__file__).resolve().parents[2] / "yolov8" / "api" / "server.py"
API_MODULE_PREFIX = "yolov8.api"


@pytest.fixture(autouse=True)
def clear_api_module_cache():
    api_module_names = [
        name
        for name in list(sys.modules)
        if name == API_MODULE_PREFIX or name.startswith(f"{API_MODULE_PREFIX}.")
    ]
    for name in api_module_names:
        sys.modules.pop(name, None)

    yield

    for name in list(sys.modules):
        if name == API_MODULE_PREFIX or name.startswith(f"{API_MODULE_PREFIX}."):
            sys.modules.pop(name, None)


class DummyConfig:
    def __init__(self, values=None):
        self._values = {
            "api.auxiliary_shutdown_timeout_sec": 0.1,
            "api.bootstrap_key_id": "default",
            "api.bootstrap_key_env": "YOLOV8_API_KEY",
            "api.bootstrap_key_permissions": ["*"],
            "api.bootstrap_key_min_length": 32,
            "api.allow_ephemeral_bootstrap_key": True,
        }
        self._values.update(values or {})

    def get(self, key, default=None):
        return self._values.get(key, default)


class FakeFastAPI:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.routes = []
        self.route_handlers = {}
        self.middlewares = []
        self.exception_handlers = {}
        self.event_handlers = {"startup": [], "shutdown": []}
        self.state = types.SimpleNamespace()

    def add_middleware(self, *args, **kwargs):
        self.middlewares.append((args, kwargs))

    def middleware(self, *args, **kwargs):
        def decorator(func):
            return func

        return decorator

    def exception_handler(self, exc_class):
        def decorator(func):
            self.exception_handlers[exc_class] = func
            return func

        return decorator

    def on_event(self, event_type):
        def decorator(func):
            self.event_handlers[event_type].append(func)
            return func

        return decorator

    def _route(self, method, path, *args, **kwargs):
        def decorator(func):
            self.routes.append((method, path, func.__name__, kwargs))
            self.route_handlers[(method, path)] = func
            return func

        return decorator

    def get(self, path, *args, **kwargs):
        return self._route("GET", path, *args, **kwargs)

    def post(self, path, *args, **kwargs):
        return self._route("POST", path, *args, **kwargs)

    def delete(self, path, *args, **kwargs):
        return self._route("DELETE", path, *args, **kwargs)

    def websocket(self, path, *args, **kwargs):
        return self._route("WEBSOCKET", path, *args, **kwargs)


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class FakeJSONResponse:
    def __init__(self, content):
        self.content = content


class FakeUploadFile:
    content_type = "image/jpeg"

    async def read(self):
        return b""


class FakeBaseModel:
    pass


def _load_server_module(monkeypatch, config_values=None):
    monkeypatch.delenv("YOLOV8_API_KEY", raising=False)
    cfg = DummyConfig(config_values)

    fastapi_module = types.ModuleType("fastapi")
    fastapi_module.FastAPI = FakeFastAPI
    fastapi_module.UploadFile = FakeUploadFile
    fastapi_module.File = lambda *args, **kwargs: None
    fastapi_module.HTTPException = FakeHTTPException
    fastapi_module.BackgroundTasks = object
    fastapi_module.WebSocket = object
    fastapi_module.WebSocketDisconnect = type(
        "FakeWebSocketDisconnect", (Exception,), {}
    )
    fastapi_module.Request = object
    fastapi_module.status = types.SimpleNamespace(HTTP_403_FORBIDDEN=403)

    fastapi_responses_module = types.ModuleType("fastapi.responses")
    fastapi_responses_module.JSONResponse = FakeJSONResponse
    fastapi_responses_module.StreamingResponse = object

    cors_module = types.ModuleType("starlette.middleware.cors")
    cors_module.CORSMiddleware = object

    pydantic_module = types.ModuleType("pydantic")
    pydantic_module.BaseModel = FakeBaseModel
    pydantic_module.Field = lambda *args, **kwargs: kwargs.get("default")

    middleware_module = types.ModuleType("yolov8.utils.api.api_middleware")

    class FakeAuthenticator:
        def create_api_key(self, key_id, permissions, expires_in=None):
            return f"{key_id}-key"

    class FakeApiMiddleware:
        def __init__(self, auth_enabled=False, rate_limit_enabled=True):
            self.auth_enabled = auth_enabled
            self.rate_limit_enabled = rate_limit_enabled
            self.authenticator = FakeAuthenticator()

        async def auth_middleware(self, request, call_next):
            return await call_next(request)

        def check_permission(self, auth_info, permission):
            return True

    middleware_module.create_api_middleware = lambda **kwargs: FakeApiMiddleware(
        auth_enabled=kwargs.get("auth_enabled", False),
        rate_limit_enabled=kwargs.get("rate_limit_enabled", True),
    )

    auth_module = types.ModuleType("yolov8.utils.api_auth")
    auth_module.AuthMethod = types.SimpleNamespace(
        API_KEY="api_key",
        JWT="jwt",
        SESSION="session",
        NONE="none",
    )

    fastapi_exceptions_module = types.ModuleType("fastapi.exceptions")
    fastapi_exceptions_module.RequestValidationError = type(
        "FakeRequestValidationError",
        (Exception,),
        {"errors": lambda self: []},
    )

    common_init_module = types.ModuleType("yolov8.utils.common_init")
    common_init_module.init_common_modules = lambda: (
        cfg,
        logging.getLogger("test-api"),
        types.SimpleNamespace(),
    )

    error_module = types.ModuleType("yolov8.utils.common.error_management")
    error_module.ErrorHandler = object

    inference_config_module = types.ModuleType("yolov8.utils.inference_config")
    inference_config_module.build_inference_params = lambda *_args, **_kwargs: {
        "conf": 0.25,
        "iou": 0.45,
        "device": "cpu",
        "imgsz": 640,
        "half": False,
    }
    inference_config_module.get_inference_model_path = lambda *_args, **_kwargs: (
        "weights.pt"
    )

    model_loader_module = types.ModuleType("yolov8.utils.model_loader")
    model_loader_module.ModelLoader = object

    uvicorn_module = types.ModuleType("uvicorn")
    uvicorn_module.run = lambda *args, **kwargs: None

    patched_modules = {
        "fastapi": fastapi_module,
        "fastapi.responses": fastapi_responses_module,
        "fastapi.exceptions": fastapi_exceptions_module,
        "starlette.middleware.cors": cors_module,
        "pydantic": pydantic_module,
        "yolov8.utils.api.api_middleware": middleware_module,
        "yolov8.utils.api_auth": auth_module,
        "yolov8.utils.common_init": common_init_module,
        "yolov8.utils.common.error_management": error_module,
        "yolov8.utils.inference_config": inference_config_module,
        "yolov8.utils.model_loader": model_loader_module,
        "uvicorn": uvicorn_module,
    }

    for name, module in patched_modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("test_api_server_module", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, cfg


def test_create_app_isolation_and_backward_compatibility(monkeypatch):
    module, cfg = _load_server_module(
        monkeypatch,
        {
            "api.max_concurrent_requests": 7,
            "api.auth_enabled": False,
            "api.rate_limit_enabled": True,
        },
    )

    # 1. 验证向后兼容性（当不传 cfg 时返回模块级全局默认单例 app）
    created_app_default = module.create_app()
    assert created_app_default is module.app

    # 2. 验证隔离性（当传入非空 cfg 时返回隔离的新 FastAPI 实例）
    created_app = module.create_app(cfg)
    assert created_app is not module.app
    assert created_app.state.config is cfg
    assert created_app.state.api_middleware is not module.api_middleware
    assert created_app.kwargs["version"] == APPLICATION_VERSION

    route_paths = {path for _, path, _, _ in created_app.routes}
    route_kwargs = {path: kwargs for _, path, _, kwargs in created_app.routes}
    assert "/detect" in route_paths
    assert "/health" in route_paths
    assert "/healthz" in route_paths
    assert "/api/v1/inference/backend/metrics" in route_paths
    assert "/api/v1/detect/image" in route_paths
    assert "/api/v1/models" in route_paths
    assert "/api/v1/models/{model_path:path}/info" in route_paths
    assert "/api/v1/models/upload" in route_paths
    assert "/api/v1/training/status" in route_paths
    assert "/api/v1/system/status" in route_paths
    assert "/api/v1/export/results" in route_paths
    assert "/api/v1/auth/statistics" in route_paths
    assert "/api/v1/auth/create_key" in route_paths
    assert "/ws/detect/stream" in route_paths
    assert "/api/v1/alerts/history" in route_paths
    assert "/api/v1/alerts/{alert_id}/clip" in route_paths
    assert "/api/v1/streams/status" in route_paths
    assert created_app.exception_handlers
    assert route_kwargs["/api/v1/models"]["response_model"] is not None
    assert 500 in route_kwargs["/api/v1/models"]["responses"]
    assert route_kwargs["/api/v1/system/status"]["response_model"] is not None
    assert 500 in route_kwargs["/api/v1/system/status"]["responses"]
    assert route_kwargs["/api/v1/auth/create_key"]["response_model"] is not None
    assert 400 in route_kwargs["/api/v1/auth/create_key"]["responses"]
    assert route_kwargs["/api/v1/alerts/history"]["response_model"] is not None
    assert 500 in route_kwargs["/api/v1/alerts/history"]["responses"]

    # 验证新实例的隔离信号量也被正确应用
    semaphore = created_app.state.runtime.get_detect_semaphore()
    assert getattr(semaphore, "_value", None) == 7


def test_explicit_config_does_not_register_global_app(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})

    isolated_app = module.create_app(cfg)

    assert isolated_app is not None
    assert isolated_app.state.config is cfg
    assert module.app is None
    assert module.api_middleware is None
    assert module._api_runtime is None
    assert module._detection_service is None


def test_importing_api_server_does_not_create_app(monkeypatch):
    module, _cfg = _load_server_module(monkeypatch, {})

    assert module.app is None
    assert module._api_runtime is None
    assert module._detection_service is None


def test_create_app_defaults_to_authenticated_local_cors(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})

    created_app = module.create_app(cfg)

    assert created_app.state.api_middleware.auth_enabled is True
    cors_kwargs = created_app.middlewares[0][1]
    assert cors_kwargs["allow_origins"] == ["http://127.0.0.1", "http://localhost"]
    assert cors_kwargs["allow_credentials"] is False
    assert cors_kwargs["allow_methods"] == ["GET", "POST", "DELETE", "OPTIONS"]
    assert cors_kwargs["allow_headers"] == [
        "Authorization",
        "Content-Type",
        "X-API-Key",
        "X-Session-ID",
    ]


def test_isolated_app_routes_use_isolated_config(monkeypatch):
    module, _cfg = _load_server_module(monkeypatch, {})

    module.create_app()
    isolated_cfg = DummyConfig({"api.max_concurrent_requests": 11})
    isolated_app = module.create_app(isolated_cfg)
    detect_handler = isolated_app.route_handlers[("POST", "/api/v1/detect/image")]
    deps = next(
        cell.cell_contents
        for cell in detect_handler.__closure__ or ()
        if isinstance(cell.cell_contents, types.SimpleNamespace)
        and hasattr(cell.cell_contents, "get_config")
    )

    assert deps.get_config() is isolated_cfg


def test_start_server_refreshes_runtime_and_forwards_host_port(monkeypatch):
    module, cfg = _load_server_module(
        monkeypatch,
        {
            "api.host": "0.0.0.0",
            "api.port": 9001,
            "api.reload": True,
        },
    )

    calls = []
    monkeypatch.setattr(
        module,
        "run_api_server",
        lambda host, port, reload: calls.append((host, port, reload)),
    )

    module.start_server(cfg)

    assert calls == [("0.0.0.0", 9001, True)]
    assert module.config is cfg
    assert module.app.state.config is cfg


def test_start_server_refreshes_route_dependency_config(monkeypatch):
    module, _cfg = _load_server_module(monkeypatch, {})
    created_app = module.create_app()
    refreshed_cfg = DummyConfig(
        {
            "api.host": "127.0.0.1",
            "api.port": 8123,
            "api.auth_enabled": False,
        }
    )
    monkeypatch.setattr(module, "run_api_server", lambda **_kwargs: None)

    module.start_server(refreshed_cfg)

    detect_handler = created_app.route_handlers[("POST", "/api/v1/detect/image")]
    deps = next(
        cell.cell_contents
        for cell in detect_handler.__closure__ or ()
        if isinstance(cell.cell_contents, types.SimpleNamespace)
        and hasattr(cell.cell_contents, "get_config")
    )
    assert deps.get_config() is refreshed_cfg


def test_shutdown_event_releases_cached_models(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})
    created_app = module.create_app(cfg)

    class FakeEngine:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    engine = FakeEngine()
    created_app.state.runtime.model_cache["weights.pt"] = engine
    created_app.state.runtime.current_model_path = "weights.pt"

    controller = types.SimpleNamespace(start=lambda: None, stop=lambda: True)
    cluster_module = types.ModuleType("yolov8.core.cluster_ha_manager")
    cluster_module.ClusterHAController = types.SimpleNamespace(
        instance=lambda: controller
    )
    healing_module = types.ModuleType(
        "yolov8.core.experimental.self_healing.self_healing"
    )
    healing_module.self_healing_manager = types.SimpleNamespace(
        start_monitoring=lambda: None,
        stop_monitoring=lambda: True,
    )
    notification_shutdowns = []
    notification_module = types.ModuleType("yolov8.apps.notification_hub")
    notification_module.NotificationHub = types.SimpleNamespace(
        shutdown_instance=lambda: notification_shutdowns.append(True) or True
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_ha_manager",
        cluster_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.experimental.self_healing.self_healing",
        healing_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.apps.notification_hub",
        notification_module,
    )

    asyncio.run(created_app.event_handlers["startup"][0]())
    asyncio.run(created_app.event_handlers["shutdown"][0]())

    assert engine.closed is True
    assert created_app.state.runtime.model_cache == {}
    assert created_app.state.runtime.current_model_path is None
    assert notification_shutdowns == [True]


def test_background_services_remain_running_until_last_app_shutdown(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})
    first_app = module.create_app(cfg)
    second_app = module.create_app(cfg)
    calls = []

    controller = types.SimpleNamespace(
        start=lambda: calls.append("cluster-start"),
        stop=lambda: calls.append("cluster-stop") or True,
    )
    cluster_module = types.ModuleType("yolov8.core.cluster_ha_manager")
    cluster_module.ClusterHAController = types.SimpleNamespace(
        instance=lambda: controller
    )
    healing_module = types.ModuleType(
        "yolov8.core.experimental.self_healing.self_healing"
    )
    healing_module.self_healing_manager = types.SimpleNamespace(
        start_monitoring=lambda: calls.append("healing-start"),
        stop_monitoring=lambda: calls.append("healing-stop") or True,
    )
    notification_module = types.ModuleType("yolov8.apps.notification_hub")
    notification_module.NotificationHub = types.SimpleNamespace(
        shutdown_instance=lambda: calls.append("notification-stop") or True
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_ha_manager",
        cluster_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.experimental.self_healing.self_healing",
        healing_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.apps.notification_hub",
        notification_module,
    )

    asyncio.run(first_app.event_handlers["startup"][0]())
    asyncio.run(second_app.event_handlers["startup"][0]())

    assert calls == ["cluster-start", "healing-start"]
    assert module._background_services.owner_count == 2

    asyncio.run(first_app.event_handlers["shutdown"][0]())

    assert calls == ["cluster-start", "healing-start"]
    assert module._background_services.owner_count == 1

    asyncio.run(second_app.event_handlers["shutdown"][0]())

    assert calls == [
        "cluster-start",
        "healing-start",
        "cluster-stop",
        "healing-stop",
        "notification-stop",
    ]
    assert module._background_services.owner_count == 0


def test_background_lifecycle_call_finishes_after_task_cancellation(monkeypatch):
    module, _cfg = _load_server_module(monkeypatch, {})
    entered = threading.Event()
    finish = threading.Event()
    calls = []

    def lifecycle_mutation():
        entered.set()
        assert finish.wait(2.0)
        calls.append("finished")
        return 1

    async def exercise():
        task = asyncio.create_task(
            module._run_background_service_call(lifecycle_mutation)
        )
        assert await asyncio.to_thread(entered.wait, 2.0)
        task.cancel()
        await asyncio.sleep(0.02)
        assert task.done() is False
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert calls == ["finished"]


def test_shutdown_notification_hub_does_not_cold_import_subsystem(monkeypatch):
    module, _cfg = _load_server_module(monkeypatch, {})
    monkeypatch.delitem(
        sys.modules,
        "yolov8.apps.notification_hub",
        raising=False,
    )

    assert module._shutdown_notification_hub_if_loaded() is True
    assert "yolov8.apps.notification_hub" not in sys.modules


def test_reload_model_weights_releases_cached_engine(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})
    module.create_app(cfg, register_global=True)

    class FakeEngine:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    engine = FakeEngine()
    module._api_runtime.model_cache["weights.pt"] = engine
    module._api_runtime.current_model_path = "weights.pt"

    assert module.reload_model_weights() is True
    assert engine.closed is True
    assert module._api_runtime.model_cache == {}


def test_run_api_server_uses_import_string_for_reload(monkeypatch):
    module, cfg = _load_server_module(monkeypatch, {})
    module.create_app(cfg)
    calls = []
    monkeypatch.setattr(
        sys.modules["uvicorn"],
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    module.run_api_server(
        host="127.0.0.1",
        port=8123,
        reload=True,
    )

    args, kwargs = calls[0]
    assert args == ("yolov8.api.server:create_app",)
    assert kwargs["factory"] is True
    assert kwargs["reload"] is True


def test_start_server_stops_auxiliary_service_when_runner_fails(
    monkeypatch,
):
    module, _cfg = _load_server_module(monkeypatch, {})
    cfg = DummyConfig(
        {
            "api.host": "127.0.0.1",
            "api.port": 8123,
            "opcua.handshake.enabled": True,
        }
    )
    manager_state = types.SimpleNamespace(started=False, stopped=False)

    class FakeHandshakeManager:
        def __init__(self, _cfg, _callback):
            return None

        def start(self):
            manager_state.started = True

        def stop(self):
            manager_state.stopped = True

    handshake_module = types.ModuleType("yolov8.core.protocols.handshake_manager")
    handshake_module.OPCUAHandshakeManager = FakeHandshakeManager
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.protocols.handshake_manager",
        handshake_module,
    )
    monkeypatch.setattr(
        module,
        "run_api_server",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("runner failed")),
    )

    with pytest.raises(RuntimeError, match="runner failed"):
        module.start_server(cfg)

    assert manager_state.started is True
    assert manager_state.stopped is True
