from __future__ import annotations

from types import SimpleNamespace

import pytest


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.info_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(
            str(message) % args if args else str(message)
        )

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(
            str(message) % args if args else str(message)
        )


def test_compute_router_cuda_detection_fallback_and_load_sanitizing(
    monkeypatch,
) -> None:
    from yolov8.core.experimental import compute_router

    logger = TestLogger()
    monkeypatch.setattr(compute_router, "logger", logger)

    class BrokenCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("cuda probe down")

    assert (
        compute_router._detect_cuda_devices(SimpleNamespace(cuda=BrokenCuda()))
        == []
    )
    assert any("cuda probe down" in item for item in logger.debug_messages)

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return "2.9"

    monkeypatch.setattr(
        compute_router,
        "torch",
        SimpleNamespace(cuda=FakeCuda()),
    )
    router = compute_router.ComputeRouter()
    router._device_loads["cuda:0"] = 3
    router._device_loads["cuda:1"] = "bad"

    assert router.available_devices == ["cuda:0", "cuda:1", "cpu"]
    assert router.route_task() == "cuda:1"
    assert router._device_loads["cuda:1"] == 1
    router._device_loads["cuda:1"] = "nan"
    router.release_task("cuda:1")
    router.release_task("missing")

    assert router._device_loads["cuda:1"] == 0


def test_scene_graph_handles_bad_inputs_and_tracking_snapshot() -> None:
    from yolov8.core.experimental.graph_extractor import SceneGraphExtractor

    extractor = SceneGraphExtractor()

    assert extractor.extract_triplets(None, (100, 100)) == []
    assert extractor.extract_triplets([], ("bad", 100)) == []

    triplets = extractor.extract_triplets(
        [
            {"name": "person", "box": [10, 10, 0, 0], "attributes": "helmet"},
            {"name": "machine", "box": [7, 7, 15, 15]},
            {"name": None, "box": [1, 1, 1, 2], "attributes": [None, "hot"]},
            "not-a-detection",
        ],
        frame_size=(100, 100),
    )

    assert ("person", "has_status", "helmet") in triplets
    assert ("person", "is_near", "machine") in triplets
    assert ("unknown", "has_status", "hot") in triplets
    assert all(
        "not-a-detection" not in item
        for triplet in triplets
        for item in triplet
    )

    tracked = extractor.update_entity_tracking(
        [
            {"track_id": "7", "name": "crate", "box": [5, 5, 1, 1]},
            {"id": "bad", "name": "skip", "box": [0, 0, 0, 0]},
        ]
    )

    assert tracked == {
        7: {
            "name": "crate",
            "box": (1.0, 1.0, 5.0, 5.0),
            "attributes": [],
        }
    }
    assert extractor.update_entity_tracking("bad") == {}


def test_workflow_steps_proxy_and_missing_method(monkeypatch) -> None:
    from yolov8.core.experimental import workflow_steps

    class FakeWorkflow:
        def __init__(self) -> None:
            self.calls: list[object] = []

        def run_data_preparation(self):
            self.calls.append("data")
            return "ok"

        def run_training(self):
            self.calls.append("train")
            return 0

        def run_optimization(self):
            self.calls.append("opt")
            return True

        def run_deployment(self):
            self.calls.append("deploy")
            return 1

        def run_full_workflow(self, resume: bool = False):
            self.calls.append(("full", resume))
            return resume

    workflow = FakeWorkflow()

    assert workflow_steps.run_data_preparation(workflow) is True
    assert workflow_steps.run_training(workflow) is False
    assert workflow_steps.run_optimization(workflow) is True
    assert workflow_steps.run_deployment(workflow) is True
    assert (
        workflow_steps.run_full_workflow(resume=True, workflow=workflow)
        is True
    )
    assert workflow.calls == ["data", "train", "opt", "deploy", ("full", True)]

    factory_workflow = FakeWorkflow()
    monkeypatch.setattr(
        workflow_steps,
        "AutoWorkflow",
        lambda: factory_workflow,
    )

    assert workflow_steps.run_data_preparation() is True
    assert factory_workflow.calls == ["data"]

    with pytest.raises(AttributeError, match="run_training"):
        workflow_steps.run_training(SimpleNamespace())


def test_resource_arbiter_rejects_nonfinite_priority() -> None:
    from yolov8.core.experimental.resource_arbiter import ResourceArbiter

    arbiter = ResourceArbiter()

    with pytest.raises(ValueError, match="priority"):
        arbiter.register_task("camera-inf", priority="inf", target_fps=10)

    arbiter.register_task("camera-float", priority="2.9", target_fps="12")

    assert arbiter.tasks["camera-float"]["priority"] == 2
    assert arbiter.tasks["camera-float"]["target_fps"] == 12.0
