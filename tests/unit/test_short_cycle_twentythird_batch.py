from __future__ import annotations

import argparse
import asyncio
import sys
from types import ModuleType, SimpleNamespace

from yolov8.version import __version__ as APPLICATION_VERSION


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.debug_messages.append(text)


class FakeRouteApp:
    def __init__(self) -> None:
        self.routes = {}

    def get(self, path, **_kwargs):
        def decorator(func):
            self.routes[path] = func
            return func

        return decorator


def test_api_health_route_degrades_runtime_and_middleware_failures(
    monkeypatch,
) -> None:
    from yolov8.api.health_routes import register_health_routes

    class BrokenRuntime:
        def cached_model_paths(self):
            raise RuntimeError("cache unavailable")

    class BrokenDeps:
        logger = TestLogger()
        runtime = BrokenRuntime()

        def get_api_middleware(self):
            raise RuntimeError("middleware unavailable")

    app = FakeRouteApp()
    deps = BrokenDeps()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    register_health_routes(app, deps)

    response = asyncio.run(app.routes["/health"]())
    root_response = asyncio.run(app.routes["/"]())

    assert response["status"] == "healthy"
    assert root_response["version"] == APPLICATION_VERSION
    assert response["cached_models"] == []
    assert response["auth_enabled"] is False
    assert response["rate_limit_enabled"] is False
    assert response["gpu_available"] is False
    assert any("cache unavailable" in item for item in deps.logger.debug_messages)
    assert any("middleware unavailable" in item for item in deps.logger.debug_messages)
    assert asyncio.run(app.routes["/healthz"]())["cached_models"] == []


def test_api_health_route_rejects_bad_cached_model_payload() -> None:
    from yolov8.api.health_routes import register_health_routes

    deps = SimpleNamespace(
        logger=TestLogger(),
        runtime=SimpleNamespace(cached_model_paths=lambda: "not-a-list"),
        get_api_middleware=lambda: SimpleNamespace(
            auth_enabled=1,
            rate_limit_enabled="yes",
        ),
    )
    app = FakeRouteApp()
    register_health_routes(app, deps)

    response = asyncio.run(app.routes["/health"]())

    assert response["cached_models"] == []
    assert response["auth_enabled"] is True
    assert response["rate_limit_enabled"] is True


def test_api_health_route_reports_emergency_backend_as_degraded() -> None:
    from yolov8.api.health_routes import register_health_routes

    backend_status = {
        "backend": "openvino",
        "admission": "emergency",
        "acceptance": "failed",
        "degraded": True,
    }
    deps = SimpleNamespace(
        logger=TestLogger(),
        runtime=SimpleNamespace(
            cached_model_paths=lambda: ["assets/model_openvino"],
            cached_backend_statuses=lambda: [backend_status],
        ),
        get_api_middleware=lambda: None,
    )
    app = FakeRouteApp()
    register_health_routes(app, deps)

    response = asyncio.run(app.routes["/health"]())

    assert response["status"] == "degraded"
    assert response["inference_degraded"] is True
    assert response["backend_statuses"] == [backend_status]

    backend_status["backend"] = "pytorch"
    backend_status["admission"] = "production"
    backend_status["acceptance"] = "passed"
    backend_status["degraded"] = False
    backend_status["recovery"] = {"state": "recovered"}
    recovered_response = asyncio.run(app.routes["/health"]())

    assert recovered_response["status"] == "healthy"
    assert recovered_response["inference_degraded"] is False


def test_health_inspector_handles_bad_memory_and_model_service(
    monkeypatch,
) -> None:
    from yolov8.deployment.healthcheck import HealthInspector

    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: (_ for _ in ()).throw(RuntimeError("psutil bad"))
    )
    model_service_module = ModuleType("yolov8.utils.model.model_service")

    class FakeModelService:
        @staticmethod
        def get_instance():
            return SimpleNamespace(
                status=lambda: {"registered_slots": "bad", "slots": []}
            )

    model_service_module.ModelService = FakeModelService
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.model.model_service",
        model_service_module,
    )

    inspector = HealthInspector()
    memory = inspector._check_memory()
    model = inspector._check_model_service()
    metrics = inspector.metrics()

    assert memory["ok"] is False
    assert "psutil bad" in memory["note"]
    assert model == {"total_slots": 0, "ready_slots": 0}
    assert "yolov8_model_slots_ready 0" in metrics


def test_deploy_command_reports_config_failure_without_traceback(
    monkeypatch,
    capsys,
) -> None:
    from yolov8.commands.deploy import DeployCommand
    from yolov8.utils import config as config_module

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda _config: (_ for _ in ()).throw(RuntimeError("config bad")),
    )
    args = argparse.Namespace(
        config="bad.yaml",
        format="onnx",
        half=False,
        dynamic=False,
    )

    assert DeployCommand().execute(args) == 1
    output = capsys.readouterr().out
    assert "config bad" in output
    assert "Traceback" not in output


def test_deploy_command_reports_packaging_failure_without_traceback(
    monkeypatch,
    capsys,
) -> None:
    from yolov8.commands.deploy import DeployCommand
    from yolov8.utils import config as config_module

    class FakeConfig:
        def get(self, key, default=None):
            return {"model.weights_path": "weights/best.pt"}.get(key, default)

    class BrokenDeployer:
        def __init__(self, config_path):
            self.config_path = config_path

        def create_deployment_package(self, **_kwargs):
            raise RuntimeError("package failed")

    deployer_module = ModuleType("yolov8.deployment.deployer")
    deployer_module.UnifiedEdgeDeployer = BrokenDeployer
    monkeypatch.setitem(
        sys.modules,
        "yolov8.deployment.deployer",
        deployer_module,
    )
    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda _config: FakeConfig(),
    )

    args = argparse.Namespace(
        config="config.yaml",
        format="engine",
        half=True,
        dynamic=True,
    )

    assert DeployCommand().execute(args) == 1
    output = capsys.readouterr().out
    assert "package failed" in output
    assert "Traceback" not in output
