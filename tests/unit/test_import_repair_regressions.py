from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import numpy as np


def test_split_page_dynamic_dependency_contracts_are_complete():
    page_modules = (
        "yolov8.gui.widgets.validate_page",
        "yolov8.gui.widgets.ops_closed_loop_page",
        "yolov8.gui.widgets.multi_site_batch_tasks_page",
        "yolov8.gui.widgets.model_release_linkage_page",
    )
    missing: dict[str, list[str]] = {}

    for module_name in page_modules:
        page_module = importlib.import_module(module_name)
        page_path = Path(page_module.__file__).resolve()
        required_names: set[str] = set()
        for split_path in page_path.parent.glob(f"{page_path.stem}*.py"):
            tree = ast.parse(
                split_path.read_text(encoding="utf-8-sig"), filename=str(split_path)
            )
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                if not isinstance(node.func, ast.Name) or node.func.id != "_page_attr":
                    continue
                name_arg = node.args[0]
                if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                    required_names.add(name_arg.value)

        absent = sorted(name for name in required_names if not hasattr(page_module, name))
        if absent:
            missing[module_name] = absent

    assert missing == {}


def test_dataset_augment_split_dependencies_are_exposed_by_facade():
    facade = importlib.import_module("yolov8.gui.widgets.dataset_page_augment_tabs")
    required_names = {
        "_AugmentThread",
        "_augment_task_type_items",
        "_flip_labels",
        "_make_mosaic",
        "_rotate_img_labels",
        "compare_dataset_augmentation_preset",
        "list_dataset_augmentation_presets",
        "save_dataset_augmentation_preset",
    }

    assert all(hasattr(facade, name) for name in required_names)


def test_repaired_compatibility_imports_are_available():
    module_names = [
        "yolov8.cli.cli_parser",
        "yolov8.utils.intelligent_cache",
        "yolov8.utils.common.system_monitor",
        "yolov8.utils.common.enhanced_model_version_manager",
        "yolov8.utils.system.backup_recovery",
        "yolov8.data.dataset_augmenter",
        "yolov8.utils.monitoring.diagnostic",
        "yolov8.vision.rendering.particle_effects_extended",
    ]

    for module_name in module_names:
        assert importlib.import_module(module_name)


def test_deprecated_model_and_diagnostic_shims_export_real_implementations():
    model_utils = importlib.import_module("yolov8.utils.model.model_utils")
    model_loader = importlib.import_module("yolov8.utils.model.model_loader")
    model_preloader = importlib.import_module("yolov8.utils.model.model_preloader")
    unified_manager = importlib.import_module(
        "yolov8.utils.model.unified_model_manager"
    )
    diagnostic = importlib.import_module("yolov8.utils.monitoring.diagnostic")

    assert model_loader.ModelLoader is model_utils.ModelLoader
    assert model_loader.load_model is model_utils.load_model
    assert model_preloader.ModelPreloader is model_utils.ModelPreloader
    assert model_preloader.get_preloader is model_utils.get_model_preloader
    assert unified_manager.UnifiedModelManager is model_utils.UnifiedModelManager
    assert unified_manager.get_model_manager is model_utils.get_model_manager
    assert set(diagnostic.__all__) == {"DiagnosticTool", "DiagnosticIssue"}


def test_gesture_engine_uses_pyside6_and_remains_base_plugin_compatible():
    from yolov8.plugins import BasePlugin
    from yolov8.plugins.gesture_engine import GestureEngine

    class Config:
        values = {
            "plugins.gesture.enabled": False,
            "plugins.gesture.camera_index": 0,
            "plugins.gesture.model_path": "yolov8/weights/hand_landmarker.task",
            "plugins.gesture.model_url": "https://example.test/hand_landmarker.task",
            "plugins.gesture.model_sha256": "test-sha256",
            "plugins.gesture.auto_download_model": False,
            "plugins.gesture.download_timeout_sec": 10.0,
            "plugins.gesture.download_chunk_bytes": 1024,
            "plugins.gesture.max_num_hands": 1,
            "plugins.gesture.sensitivity": 0.7,
            "plugins.gesture.tracking_sensitivity": 0.5,
            "plugins.gesture.debounce_frames": 5,
            "plugins.gesture.thread_sleep_ms": 30,
            "plugins.gesture.gesture_map": {},
            "plugins.gesture.stop_timeout_ms": 3000,
        }

        def get(self, key, default=None):
            return self.values.get(key, default)

    engine = GestureEngine(Config())

    assert isinstance(engine, BasePlugin)
    assert engine.is_running is False


def test_lighting_system_imports_and_avoids_degenerate_vector_nan():
    from yolov8.vision.rendering.lighting_system import DirectionalLight, LightingSystem, SpotLight

    light = DirectionalLight(direction=np.zeros(3))
    assert np.isfinite(light.direction).all()

    system = LightingSystem()
    system.remove_all_lights()
    system.add_spot_light(
        SpotLight(
            position=np.array([0.0, 0.0, 1.0]),
            direction=np.array([0.0, 0.0, -1.0]),
            color=np.array([1.0, 1.0, 1.0]),
            intensity=1.0,
        )
    )

    color = system.calculate_lighting(
        position=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        view_dir=np.array([0.0, 0.0, 1.0]),
    )

    assert np.isfinite(color).all()
    assert color.max() > 0.0


def test_spotlight_intensity_attenuates_with_distance():
    from yolov8.vision.rendering.lighting_system import LightingSystem, SpotLight

    system = LightingSystem()
    light = SpotLight(
        position=np.zeros(3),
        direction=np.array([0.0, 0.0, -1.0]),
        color=np.ones(3),
        intensity=0.5,
    )
    normal = np.array([0.0, 0.0, 1.0])
    view_dir = np.array([0.0, 0.0, 1.0])

    near = system._calculate_spot_light(light, np.array([0.0, 0.0, -1.0]), normal, view_dir)
    far = system._calculate_spot_light(light, np.array([0.0, 0.0, -10.0]), normal, view_dir)

    assert np.all(far < near)


def test_extended_particle_effects_use_real_particle_types():
    from yolov8.vision.rendering.particle_effects_extended import _TempMixin
    from yolov8.vision.rendering.particle_system import Particle, ParticleType

    class Collector(_TempMixin):
        def __init__(self):
            self.particles = []

        def _add_particle(self, particle):
            self.particles.append(particle)

    collector = Collector()
    collector.emit_smoke(np.zeros(3), num_particles=1)

    assert len(collector.particles) == 1
    assert isinstance(collector.particles[0], Particle)
    assert collector.particles[0].particle_type is ParticleType.SMOKE


def test_importing_scripts_and_lazy_singletons_has_no_runtime_output(capsys):
    for module_name in [
        "yolov8.download_midas",
        "yolov8.core.train",
        "yolov8.core.experimental.system_orchestrator",
        "yolov8.core.experimental.compute_orchestrator",
        "yolov8.core.experimental.delivery_orchestrator",
        "yolov8.utils.security",
        "yolov8.utils.cluster_security_manager",
        "yolov8.core.cluster_task_engine",
        "yolov8.utils.database",
        "yolov8.core.protocols.opcua_client",
    ]:
        sys.modules.pop(module_name, None)
        module = importlib.import_module(module_name)
        if module_name == "yolov8.utils.database":
            assert module._db_manager is None

    import yolov8.utils.database as database_module

    assert database_module._db_manager is None
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_public_star_imports_do_not_reference_missing_names():
    namespace: dict[str, object] = {}
    exec("from yolov8.core.reid_tracker import *", namespace)
    assert "CrossCameraReID" in namespace
    assert "extract_appearance_feature" in namespace

    namespace = {}
    exec("from yolov8.utils.yolo_ecosystem_runtime import *", namespace)
    assert "list_ecosystem_runtimes" in namespace

    namespace = {}
    exec("from yolov8.attention_modules import *", namespace)
    assert "manager" in namespace

    namespace = {}
    exec("from yolov8.models.yolov7 import *", namespace)
    assert {"MP", "SP", "DWConv"}.issubset(namespace)

    namespace = {}
    exec("from yolov8.models.yolov8 import *", namespace)
    assert {
        "OBBModel",
        "RTDETRDetectionModel",
        "WorldModel",
        "YOLOv10DetectionModel",
    }.issubset(namespace)

    import yolov8.utils.yolo_family_adapter  # noqa: F401

    namespace = {}
    exec("from yolov8.utils.yolo_family_adapter_extensions import *", namespace)
    assert "install_yolo_family_adapter_extensions" in namespace
    assert "load_yolo_family_model" not in namespace
