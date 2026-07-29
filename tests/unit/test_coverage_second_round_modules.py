from __future__ import annotations

import json
import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np


class DictConfig:
    def __init__(self, values: dict | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_vlm_manager_caches_results_and_persists_semantic_cache(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    class DummyBuffer:
        buffer = None
        lock = nullcontext()

        def __init__(self, *args, **kwargs) -> None:
            self.attached = False

        def attach(self) -> None:
            self.attached = True

    class CountingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls += 1
            return f"analysis:{image_path}:{prompt}:{self.calls}"

        def analyze_batch(self, images, prompts):
            return [
                f"{image}:{prompt}"
                for image, prompt in zip(images, prompts, strict=True)
            ]

        def generate_report(self, images, context):
            return f"report:{len(images)}:{context.get('site', '')}"

    upserts: list[tuple[str, str]] = []
    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda key: None,
        upsert_semantic_cache=lambda key, value: upserts.append((key, value)),
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)
    monkeypatch.setattr(module, "SharedImageBuffer", DummyBuffer)
    monkeypatch.setattr(module.VLMManager, "start_warmup", lambda self: None)
    backend = CountingBackend()
    monkeypatch.setattr(
        module.VLMManager, "_create_backend", lambda *args, **kwargs: backend
    )

    manager = module.VLMManager(backend="mock")
    first = manager.analyze("frame-a.jpg", "inspect")
    second = manager.analyze("frame-a.jpg", "inspect")

    assert first == "analysis:frame-a.jpg:inspect:1"
    assert second.startswith("[L1-Memory-Cached]")
    assert backend.calls == 1
    assert upserts and upserts[-1][1] == first
    assert manager.analyze_batch(["a", "b"], ["pa", "pb"]) == ["a:pa", "b:pb"]
    assert manager.generate_report(["a", "b"], {"site": "line-1"}) == "report:2:line-1"


def test_vlm_manager_structured_analysis_falls_back_to_valid_backend(
    monkeypatch,
) -> None:
    from yolov8.vlm import vlm_manager as module
    from yolov8.vlm.vlm_schema import AlertAnalysis

    class DummyBuffer:
        buffer = None
        lock = nullcontext()

        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs

        def attach(self) -> None:
            self.attached = True

    class ErrorBackend:
        def analyze_image(self, image_path: str, prompt: str) -> str:
            return "Error: unavailable"

    class JsonBackend:
        def analyze_image(self, image_path: str, prompt: str) -> str:
            return json.dumps(
                {
                    "scene_description": "factory line",
                    "objects": [
                        {"label": "person", "action": "standing", "location": "center"}
                    ],
                    "risk": {
                        "level": "high",
                        "reason": "missing helmet",
                        "threat_type": "ppe",
                    },
                    "suggestion": "notify supervisor",
                }
            )

    monkeypatch.setattr(module, "SharedImageBuffer", DummyBuffer)
    monkeypatch.setattr(module.VLMManager, "start_warmup", lambda self: None)
    monkeypatch.setattr(
        module.VLMManager, "_create_backend", lambda *args, **kwargs: ErrorBackend()
    )
    manager = module.VLMManager(backend="mock")
    monkeypatch.setattr(
        manager, "_get_backend_instance", lambda backend_type: JsonBackend()
    )

    result = manager.analyze_structured("frame.jpg", "assess safety", AlertAnalysis)

    assert result.scene_description == "factory line"
    assert result.objects[0].label == "person"
    assert result.risk.level == "high"


def test_depth_and_3d_helpers_handle_geometry_and_invalid_inputs() -> None:
    from yolov8.utils.position_3d_estimator import CameraIntrinsics, Position3DEstimator
    from yolov8.vision import depth_utils
    from yolov8.vision.stereo_depth import StereoDepthEstimator

    intrinsics = CameraIntrinsics.from_fov(60.0, width=640, height=480)
    estimator = Position3DEstimator(intrinsics)
    depth_map = np.full((20, 30), 2.0, dtype=np.float32)
    depth_map[5:15, 10:21] = 4.0

    info = estimator.bbox_to_3d((10, 6, 20, 14), depth_map)
    detections = estimator.batch_bbox_to_3d([{"bbox": (10, 6, 20, 14)}], depth_map)

    assert info["center_pixel"] == (15, 10)
    assert float(info["depth"]) == 4.0
    assert detections[0]["position_3d"].shape == (3,)

    stereo = StereoDepthEstimator(
        {"algorithm": "bm", "num_disparities": 16, "block_size": 9}
    )
    disparity = np.array([[0.0, 2.0], [5.0, -1.0]], dtype=np.float32)
    depth = stereo.compute_depth(disparity)
    color = np.full((2, 2, 3), 255, dtype=np.uint8)
    cloud = stereo.generate_point_cloud(depth, color)

    assert depth[0, 0] == 0.0
    assert depth[0, 1] == 25.0
    assert cloud.shape[1] == 6
    assert stereo.measure_distance(1, 0, depth) == 25.0
    assert stereo.measure_distance(99, 99, depth) == 0.0

    cfg = DictConfig(
        {
            "vision.camera.fx": 100.0,
            "vision.camera.fy": 100.0,
            "vision.camera.cx": 10.0,
            "vision.camera.cy": 10.0,
            "vision.camera.height_m": 1.0,
            "vision.camera.pitch_degrees": 0.0,
            "vision.camera.yaw_degrees": 0.0,
        }
    )
    position = depth_utils.pixel_to_3d(20, 10, 2.0, cfg)
    assert position == {"x_m": 0.2, "y_m": 1.0, "z_m": 2.0}
    assert depth_utils.pixel_to_3d("bad", 10, 2.0, cfg) == {
        "x_m": 0.0,
        "y_m": 0.0,
        "z_m": 2.0,
    }


def test_stereo_3d_ranger_enriches_detections_with_depth(monkeypatch) -> None:
    from yolov8.utils.vision.stereo_3d_ranger import Stereo3DRanger

    ranger = Stereo3DRanger(
        DictConfig(
            {
                "vision.stereo.enable": True,
                "vision.stereo.baseline_mm": 100.0,
                "vision.camera.fx": 50.0,
                "vision.camera.cx": 5.0,
                "vision.camera.cy": 5.0,
            }
        )
    )
    monkeypatch.setattr(
        ranger,
        "compute_disparity",
        lambda left, right: np.full((12, 12), 10.0, dtype=np.float32),
    )

    detections = ranger.calc_3d_positions(
        np.zeros((12, 12, 3), dtype=np.uint8),
        np.zeros((12, 12, 3), dtype=np.uint8),
        [{"bbox": [4, 4, 8, 8], "label": "box"}, {"label": "no-box"}],
    )

    assert detections[0]["depth"]["mean_depth"] == 0.5
    assert detections[0]["position_3d"]["z_m"] == 0.5
    assert "position_3d" not in detections[1]


def test_deployment_packager_fallback_dependencies_and_proxy(
    monkeypatch, tmp_path
) -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    logger = SimpleNamespace(
        info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None
    )
    packager = DeploymentPackager(
        DictConfig(
            {
                "deployment.package_dir": str(tmp_path / "packages"),
                "project_health.expected_ultralytics_version": "9.9.9",
            }
        ),
        logger,
    )
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    packager._write_dependencies(str(package_dir))

    requirements = (package_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "ultralytics==9.9.9" in requirements

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"ok": True}

    captured = {}

    def fake_post(
        url,
        data,
        files,
        timeout,
        allow_redirects,
        stream,
    ):
        captured.update(
            {
                "url": url,
                "data": data,
                "files": files,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
                "stream": stream,
            }
        )
        return Response()

    monkeypatch.setattr("yolov8.deployment.inference_proxy.requests.post", fake_post)
    proxy = InferenceProxy(
        config_manager=DictConfig(
            {
                "api.inference_proxy.url": "http://edge/infer",
                "api.inference_proxy.timeout_sec": 2.5,
                "api.inference_proxy.redirect_levels": ["critical", "high"],
            }
        )
    )
    result = proxy.forward_request(
        np.zeros((8, 8, 3), dtype=np.uint8), {"risk": "high"}
    )

    assert proxy.should_redirect("critical") is True
    assert proxy.should_redirect("low") is False
    assert result == {"ok": True}
    assert captured["url"] == "http://edge/infer"
    assert captured["timeout"] == 2.5
    assert captured["allow_redirects"] is False
    assert captured["stream"] is True
    assert captured["files"]["image"]


def test_canary_deployer_records_promote_and_rollback_decisions(tmp_path) -> None:
    from yolov8.deployment.canary_deployer import CanaryDecision, CanaryDeployer

    stable = tmp_path / "stable.pt"
    canary = tmp_path / "canary.pt"
    stable.write_bytes(b"stable")
    canary.write_bytes(b"canary")
    reports = []
    deployer = CanaryDeployer(
        DictConfig(
            {
                "canary.traffic_pct": 50.0,
                "canary.eval_window_frames": 2,
                "canary.eval_window_sec": 60.0,
                "canary.min_conf_delta": -1.0,
                "canary.auto_promote": False,
                "canary.auto_rollback": False,
            }
        )
    )
    deployer.on_decision(reports.append)

    assert deployer.start_canary(str(stable), str(canary), session_id="s1") is True
    assert deployer.should_use_canary() is True
    deployer.record_frame(stable_conf=0.8, canary_conf=0.82)
    deployer.record_frame(stable_conf=0.9, canary_conf=0.91)

    decision, reason = deployer._judge()
    report = deployer.force_conclude(decision, reason)

    assert decision is CanaryDecision.PROMOTE
    assert report is not None
    assert report.session_id == "s1"
    assert reports == [report]
    assert deployer.start_canary(str(stable), str(tmp_path / "missing.pt")) is False


def test_asset_hub_inventory_update_and_hot_sync(monkeypatch, tmp_path) -> None:
    from yolov8.deployment import asset_hub

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "yolov8n.pt").write_bytes(b"weights")
    calls = []

    class FakeYOLO:
        def __init__(self, model_name: str) -> None:
            destination = Path(model_name)
            destination.write_bytes(b"downloaded")
            calls.append((destination, Path.cwd()))

    monkeypatch.setattr(asset_hub, "YOLO", FakeYOLO)
    hub = asset_hub.AssetHub(str(weights))
    inventory = hub.get_local_inventory()

    assert "yolov8n.pt" in inventory
    assert hub.check_for_updates() == ["yolov8s.pt"]
    cwd_before = Path.cwd()
    assert hub.hot_sync(["yolov8s.pt"]) == {"yolov8s.pt": True}
    assert calls == [((weights / "yolov8s.pt").resolve(), cwd_before)]
    assert Path.cwd() == cwd_before


def test_asset_hub_uses_configured_manifest_and_hashes(monkeypatch, tmp_path) -> None:
    from yolov8.deployment import asset_hub

    weights = tmp_path / "weights"
    weights.mkdir()
    current = weights / "current.pt"
    stale = weights / "stale.pt"
    current.write_bytes(b"current")
    stale.write_bytes(b"old")

    current_hash = hashlib.sha256(b"current").hexdigest()
    stale_hash = hashlib.sha256(b"new-stale").hexdigest()
    missing_hash = hashlib.sha256(b"new-missing").hexdigest()
    captured = {}

    class Response:
        def raise_for_status(self) -> None:
            captured["raised"] = True

        @staticmethod
        def json():
            return {
                "models": [
                    {"name": "current.pt", "sha256": current_hash},
                    {"name": "stale.pt", "sha256": stale_hash},
                    {"name": "missing.pt", "sha256": missing_hash},
                ]
            }

    def fake_get(url, timeout, stream):
        captured["url"] = url
        captured["timeout"] = timeout
        captured["stream"] = stream
        return Response()

    monkeypatch.setattr(asset_hub.requests, "get", fake_get)
    hub = asset_hub.AssetHub(
        str(weights),
        config_manager=DictConfig(
            {
                "asset_hub.cloud_manifest_url": "https://example.test/manifest.json",
                "asset_hub.request_timeout_sec": 2.5,
            }
        ),
    )

    assert hub.check_for_updates() == ["stale.pt", "missing.pt"]
    assert captured == {
        "url": "https://example.test/manifest.json",
        "timeout": 2.5,
        "stream": True,
        "raised": True,
    }


def test_data_governance_dedup_drift_and_dataset_versions(tmp_path) -> None:
    from yolov8.data.deduplicator import Deduplicator
    from yolov8.data.drift_tracker import DriftTracker
    from yolov8.data.dataset_versioning import DatasetVersionManager

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = np.full((16, 16, 3), 64, dtype=np.uint8)
    cv2.imwrite(str(images / "a.jpg"), image)
    cv2.imwrite(str(images / "b.jpg"), image)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    dedup = Deduplicator(str(images), cfg=DictConfig())
    duplicates = dedup.find_duplicates(phash_threshold=64, cosine_threshold=0.99)
    assert duplicates["total_duplicates"] == 1
    assert (
        dedup.remove_duplicates(
            duplicates["suggested_remove"], labels_dir=str(labels), dry_run=True
        )
        == 1
    )

    tracker = DriftTracker(bins=8)
    distribution = tracker.analyze_distribution(str(images))
    comparison = tracker.compare_directories(str(images), str(images))
    assert np.isclose(distribution.sum(), 1.0)
    assert comparison["kl_divergence"] >= 0.0

    classes = tmp_path / "classes.txt"
    classes.write_text("object\n", encoding="utf-8")
    manager = DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )
    version = manager.create_version(
        "baseline",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
        create_snapshot=True,
    )
    same_version = manager.create_version(
        "unchanged",
        images_dir=str(images),
        labels_dir=str(labels),
        classes_file=str(classes),
        create_snapshot=True,
    )

    assert same_version.version_id == version.version_id
    assert Path(version.snapshot_path).exists()
    rollback_images = tmp_path / "rollback_images"
    rollback_labels = tmp_path / "rollback_labels"
    assert (
        manager.rollback_to_version(
            version.version_id,
            target_images_dir=str(rollback_images),
            target_labels_dir=str(rollback_labels),
            backup_current=False,
        )
        is True
    )
    assert (rollback_images / "a.jpg").exists()
    assert manager.compare_versions(version.version_id, "missing")["error"]
    assert manager.delete_version(version.version_id, delete_snapshot=True) is True
    assert manager.get_statistics()["total_versions"] == 0


def test_experimental_resource_sampler_cluster_and_workflow_wrappers(
    monkeypatch,
) -> None:
    from yolov8.core.experimental import (
        cluster_manager,
        data_sampler,
        resource_arbiter,
        workflow_steps,
    )

    events = []
    fake_bus = SimpleNamespace(
        publish=lambda topic, payload, sender=None: events.append(
            (topic, payload, sender)
        )
    )
    monkeypatch.setattr(resource_arbiter, "event_bus", fake_bus)
    monkeypatch.setattr(data_sampler, "event_bus", fake_bus)
    monkeypatch.setattr(cluster_manager, "event_bus", fake_bus)

    arbiter = resource_arbiter.ResourceArbiter(mem_threshold=0.5, compute_threshold=0.5)
    arbiter.register_task("low", priority=1, target_fps=20.0)
    arbiter.register_task("high", priority=5, target_fps=30.0)
    arbiter._apply_throttling()
    assert arbiter.tasks["low"]["current_fps"] == 10.0
    arbiter._apply_recovery()
    assert arbiter.tasks["high"]["current_fps"] == 30.0
    assert any(topic == "RESOURCE_FPS_ADJUST" for topic, _payload, _sender in events)

    sampler = data_sampler.DynamicDataSampler(upload_threshold=0.8)
    assert sampler.evaluate_sample("img-1", [0.2, 0.3], logic_conflict_prob=0.2) is True
    sampler.is_active = False
    assert sampler.evaluate_sample("img-2", [0.1]) is False
    assert sampler.get_stats()["total_mined_samples"] == 1

    manager = cluster_manager.ClusterManager(port=55000, node_name="local")
    manager.nodes["10.0.0.2"] = {
        "name": "edge",
        "load": {"vram": 0.2},
        "last_seen": cluster_manager.time.time(),
    }
    assert manager.get_best_offload_node() == "10.0.0.2"
    assert manager.request_offload("task-1", "rtsp://camera") is True

    class FakeWorkflow:
        def __init__(self) -> None:
            self.calls = []

        def run_data_preparation(self) -> bool:
            self.calls.append("data")
            return True

        def run_training(self) -> bool:
            self.calls.append("train")
            return True

        def run_optimization(self) -> bool:
            self.calls.append("opt")
            return True

        def run_deployment(self) -> bool:
            self.calls.append("deploy")
            return True

        def run_full_workflow(self, resume: bool = False) -> bool:
            self.calls.append(("full", resume))
            return resume

    workflow = FakeWorkflow()
    assert workflow_steps.run_data_preparation(workflow) is True
    assert workflow_steps.run_training(workflow) is True
    assert workflow_steps.run_optimization(workflow) is True
    assert workflow_steps.run_deployment(workflow) is True
    assert workflow_steps.run_full_workflow(resume=True, workflow=workflow) is True
    assert workflow.calls == ["data", "train", "opt", "deploy", ("full", True)]
