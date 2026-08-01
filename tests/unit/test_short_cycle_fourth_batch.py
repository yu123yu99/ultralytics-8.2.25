from __future__ import annotations

import py_compile
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def save(self, path) -> None:
        Path(path).write_text("version: test\n", encoding="utf-8")


class TestLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.error_messages: list[str] = []

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(str(message) % args if args else str(message))

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(str(message) % args if args else str(message))


def test_remote_sync_mock_fallback_uses_configured_progress(monkeypatch, tmp_path) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    monkeypatch.setitem(sys.modules, "paramiko", None)
    monkeypatch.setattr("yolov8.data.remote_sync.time.sleep", lambda _seconds: None)
    progress: list[tuple[int, int]] = []

    engine = RemoteSyncEngine(
        host="edge-a",
        port=22,
        username="operator",
        password_or_key="secret",
        cfg=DictConfig(
            {
                "remote_sync.mock_total_size_bytes": 5,
                "remote_sync.mock_chunk_size_bytes": 2,
                "remote_sync.mock_sleep_sec": 0,
            }
        ),
    )
    result = engine.pull_dataset(
        "/remote/dataset.zip",
        str(tmp_path / "downloads"),
        lambda transferred, total: progress.append((transferred, total)),
    )

    assert result["protocol"] == "mock"
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert (tmp_path / "downloads").is_dir()


def test_remote_sync_sftp_success_and_failure_close_channels(monkeypatch, tmp_path) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    created_clients = []

    class FakeSFTP:
        def __init__(self, fail_get: bool = False) -> None:
            self.fail_get = fail_get
            self.closed = False

        @staticmethod
        def stat(_remote_path):
            return SimpleNamespace(st_size=4)

        def get(self, remote_path, local_path, callback=None):
            if self.fail_get:
                raise RuntimeError("network down")
            Path(local_path).write_text(f"from:{remote_path}", encoding="utf-8")
            if callback:
                callback(4, 4)

        def close(self) -> None:
            self.closed = True

    class FakeSSHClient:
        fail_get = False

        def __init__(self) -> None:
            self.closed = False
            self.connect_kwargs = {}
            self.sftp = FakeSFTP(fail_get=self.fail_get)
            created_clients.append(self)

        def set_missing_host_key_policy(self, policy) -> None:
            self.policy = policy

        def connect(self, *args, **kwargs) -> None:
            self.connect_args = args
            self.connect_kwargs = kwargs

        def open_sftp(self):
            return self.sftp

        def close(self) -> None:
            self.closed = True

    fake_paramiko = ModuleType("paramiko")
    fake_paramiko.SSHClient = FakeSSHClient
    fake_paramiko.AutoAddPolicy = lambda: "policy"
    monkeypatch.setitem(sys.modules, "paramiko", fake_paramiko)

    progress: list[tuple[int, int]] = []
    engine = RemoteSyncEngine(
        "edge-a",
        2200,
        "operator",
        "secret",
        cfg=DictConfig({"remote_sync.timeout_sec": 3}),
    )
    result = engine.pull_dataset(
        "/remote/dataset.zip",
        str(tmp_path),
        lambda transferred, total: progress.append((transferred, total)),
    )

    assert result["protocol"] == "sftp"
    assert (tmp_path / "dataset.zip").read_text(encoding="utf-8") == "from:/remote/dataset.zip"
    assert progress == [(4, 4)]
    assert created_clients[-1].connect_kwargs["timeout"] == 3
    assert created_clients[-1].sftp.closed is True
    assert created_clients[-1].closed is True

    FakeSSHClient.fail_get = True
    with pytest.raises(RuntimeError, match="network down"):
        engine.pull_dataset("/remote/broken.zip", str(tmp_path))
    assert created_clients[-1].sftp.closed is True
    assert created_clients[-1].closed is True


def test_data_flywheel_runs_full_stubbed_cycle_and_writes_reports(monkeypatch, tmp_path) -> None:
    from yolov8.data.data_flywheel import DataFlywheel

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    image_a = candidates / "a.jpg"
    image_b = candidates / "b.jpg"
    image_a.write_bytes(b"image-a")
    image_b.write_bytes(b"image-b")

    active_module = ModuleType("yolov8.data.active_sampler")

    class FakeActiveSampler:
        def __init__(self, images_dir, cfg=None) -> None:
            self.images_dir = images_dir
            self.cfg = cfg

        def uncertainty_sampling(self, **_kwargs):
            return {"sampled_paths": [str(image_a), str(image_b)]}

        def diversity_sampling(self, **_kwargs):
            return {"sampled_paths": [str(image_a)]}

    active_module.ActiveSampler = FakeActiveSampler
    monkeypatch.setitem(sys.modules, "yolov8.data.active_sampler", active_module)

    pseudo_module = ModuleType("yolov8.data.pseudo_labeler")

    class FakePseudoLabeler:
        def __init__(self, model_path, device="auto", cfg=None) -> None:
            self.model_path = model_path
            self.device = device
            self.cfg = cfg

        def generate_yolo_labels(self, unlabeled_dir, output_labels_dir, **_kwargs) -> None:
            out = Path(output_labels_dir)
            for image_path in sorted(Path(unlabeled_dir).glob("*.jpg")):
                content = "0 0.5 0.5 0.2 0.2\n" if image_path.name == "a.jpg" else ""
                (out / f"{image_path.stem}.txt").write_text(content, encoding="utf-8")

    pseudo_module.PseudoLabeler = FakePseudoLabeler
    monkeypatch.setitem(sys.modules, "yolov8.data.pseudo_labeler", pseudo_module)

    validator_module = ModuleType("yolov8.data.dataset_validator")

    class FakeDatasetPurityValidator:
        def __init__(self, cfg=None) -> None:
            self.cfg = cfg

        def validate_label_file(self, _label_path):
            return []

    validator_module.DatasetPurityValidator = FakeDatasetPurityValidator
    monkeypatch.setitem(sys.modules, "yolov8.data.dataset_validator", validator_module)

    cfg = DictConfig(
        {
            "active_learning.budget": 2,
            "active_learning.conf_low": 0.2,
            "active_learning.conf_high": 0.7,
            "active_learning.pseudo_conf_threshold": 0.5,
            "active_learning.min_box_area": 1,
            "active_learning.finetune_threshold": 1,
            "active_learning.enable_vlm_verify": False,
            "model.path": "teacher.pt",
            "paths.runs_dir": str(tmp_path / "runs"),
        }
    )
    output_dataset = tmp_path / "curated"

    report = DataFlywheel(cfg=cfg).run_cycle(str(candidates), str(output_dataset))
    report_files = list((tmp_path / "runs" / "flywheel").glob("report_*.json"))

    assert report.total_candidates == 2
    assert report.sampled_hard == 2
    assert report.pseudo_labeled == 2
    assert report.vlm_validated == 2
    assert report.passed_validation == 1
    assert report.failed_validation == 1
    assert report.finetune_triggered is True
    assert report.finetune_job_id
    assert (output_dataset / "images" / "a.jpg").exists()
    assert (output_dataset / "labels" / "a.txt").exists()
    assert (tmp_path / "runs" / "flywheel" / "pending_finetune.json").exists()
    assert report_files


def test_deployment_packager_validates_model_artifacts_and_generated_scripts(monkeypatch, tmp_path) -> None:
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"onnx")
    packager = DeploymentPackager(
        DictConfig(
            {
                "deployment.package_dir": str(tmp_path / "packages"),
                "project_health.expected_ultralytics_version": "8.4.19",
            }
        ),
        TestLogger(),
    )

    package_path = Path(packager.create_package(str(model_path), package_name="onnx_pkg", include_dependencies=True))
    run_script = package_path / "scripts" / "run_deployment.py"

    assert (package_path / "models" / "model.onnx").read_bytes() == b"onnx"
    assert "ultralytics==8.4.19" in (package_path / "requirements.txt").read_text(encoding="utf-8")
    assert packager.validate_package(str(package_path))["valid"] is True
    py_compile.compile(str(run_script), doraise=True)

    openvino_dir = tmp_path / "openvino_model"
    openvino_dir.mkdir()
    (openvino_dir / "model.xml").write_text("<xml />", encoding="utf-8")
    ov_package = Path(packager.create_package(str(openvino_dir), package_name="openvino_pkg", include_dependencies=False))
    assert (
        ov_package
        / "models"
        / "model_openvino_model"
        / "model.xml"
    ).exists()
    assert packager.validate_package(str(ov_package))["valid"] is True

    empty_package = tmp_path / "empty_pkg"
    for subdir in ("models", "scripts", "configs"):
        (empty_package / subdir).mkdir(parents=True)
    (empty_package / "scripts" / "run_deployment.py").write_text("pass\n", encoding="utf-8")
    (empty_package / "scripts" / "verify_deployment.py").write_text("pass\n", encoding="utf-8")
    validation = packager.validate_package(str(empty_package))
    assert validation["valid"] is False
    assert "No model artifacts found" in validation["critical_issues"]
