from __future__ import annotations

import py_compile
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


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


def _install_active_sampler(monkeypatch, sampled_paths: list[str]) -> None:
    active_module = ModuleType("yolov8.data.active_sampler")

    class FakeActiveSampler:
        def __init__(self, images_dir, cfg=None) -> None:
            self.images_dir = images_dir
            self.cfg = cfg

        def uncertainty_sampling(self, **_kwargs):
            return {"sampled_paths": sampled_paths}

        def diversity_sampling(self, **_kwargs):
            return {"sampled_paths": sampled_paths}

    active_module.ActiveSampler = FakeActiveSampler
    monkeypatch.setitem(sys.modules, "yolov8.data.active_sampler", active_module)


def _install_validator(monkeypatch, issues=None) -> None:
    validator_module = ModuleType("yolov8.data.dataset_validator")

    class FakeDatasetPurityValidator:
        def __init__(self, cfg=None) -> None:
            self.cfg = cfg

        def validate_label_file(self, _label_path):
            return issues or []

    validator_module.DatasetPurityValidator = FakeDatasetPurityValidator
    monkeypatch.setitem(sys.modules, "yolov8.data.dataset_validator", validator_module)


def test_remote_sync_progress_callback_failures_do_not_abort(monkeypatch, tmp_path) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    monkeypatch.setitem(sys.modules, "paramiko", None)
    monkeypatch.setattr("yolov8.data.remote_sync.time.sleep", lambda _seconds: None)

    def broken_callback(_transferred, _total):
        raise RuntimeError("ui gone")

    engine = RemoteSyncEngine(
        "edge-a",
        22,
        "operator",
        "secret",
        cfg=DictConfig(
            {
                "remote_sync.mock_total_size_bytes": 3,
                "remote_sync.mock_chunk_size_bytes": 1,
                "remote_sync.mock_sleep_sec": 0,
            }
        ),
    )
    result = engine.pull_dataset("/remote/dataset.zip", str(tmp_path), broken_callback)

    assert result["protocol"] == "mock"


def test_remote_sync_key_file_branch_and_sftp_progress_isolation(monkeypatch, tmp_path) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    key_file = tmp_path / "id_rsa"
    key_file.write_text("key", encoding="utf-8")
    created_clients = []

    class FakeSFTP:
        def __init__(self) -> None:
            self.closed = False

        @staticmethod
        def stat(_remote_path):
            return SimpleNamespace(st_size=8)

        def get(self, remote_path, local_path, callback=None):
            if callback:
                callback(4, 8)
            Path(local_path).write_text(f"fetched:{remote_path}", encoding="utf-8")

        def close(self) -> None:
            self.closed = True

    class FakeSSHClient:
        def __init__(self) -> None:
            self.sftp = FakeSFTP()
            self.closed = False
            self.connect_kwargs = {}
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

    def broken_callback(_transferred, _total):
        raise RuntimeError("ui gone")

    result = RemoteSyncEngine(
        "edge-a",
        2222,
        "operator",
        str(key_file),
        cfg=DictConfig({"remote_sync.timeout_sec": 7}),
    ).pull_dataset("/remote/model.zip", str(tmp_path / "downloads"), broken_callback)

    assert result["protocol"] == "sftp"
    assert (tmp_path / "downloads" / "model.zip").read_text(encoding="utf-8") == "fetched:/remote/model.zip"
    assert created_clients[-1].connect_kwargs["key_filename"] == str(key_file)
    assert "password" not in created_clients[-1].connect_kwargs
    assert created_clients[-1].connect_kwargs["timeout"] == 7
    assert created_clients[-1].sftp.closed is True
    assert created_clients[-1].closed is True


def test_deployment_packager_compresses_unknown_model_and_validates_missing_config(monkeypatch, tmp_path) -> None:
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    unknown_model = tmp_path / "custom.bin"
    unknown_model.write_bytes(b"weights")
    logger = TestLogger()
    packager = DeploymentPackager(
        DictConfig(
            {
                "deployment.package_dir": str(tmp_path / "packages"),
                "project_health.expected_ultralytics_version": "8.4.19",
            }
        ),
        logger,
    )

    archive_path = Path(
        packager.create_package(
            str(unknown_model),
            package_name="unknown_pkg",
            include_dependencies=False,
            compress=True,
        )
    )
    package_dir = tmp_path / "packages" / "unknown_pkg"
    run_script = package_dir / "scripts" / "run_deployment.py"

    assert archive_path.suffix == ".zip"
    assert archive_path.exists()
    assert (package_dir / "models" / "model.bin").read_bytes() == b"weights"
    assert any("Unknown model format" in message for message in logger.warning_messages)
    assert packager.validate_package(str(package_dir))["valid"] is True
    py_compile.compile(str(run_script), doraise=True)

    (package_dir / "configs" / "config.yaml").unlink()
    validation = packager.validate_package(str(package_dir))
    assert validation["valid"] is False
    assert "Missing config: config.yaml" in validation["critical_issues"]


def test_data_flywheel_no_hard_samples_still_saves_audit_report(monkeypatch, tmp_path) -> None:
    from yolov8.data.data_flywheel import DataFlywheel

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    (candidates / "frame.jpg").write_bytes(b"image")
    _install_active_sampler(monkeypatch, [])

    report = DataFlywheel(
        cfg=DictConfig(
            {
                "active_learning.budget": 2,
                "paths.runs_dir": str(tmp_path / "runs"),
            }
        )
    ).run_cycle(str(candidates), str(tmp_path / "curated"))

    assert report.total_candidates == 1
    assert report.sampled_hard == 0
    assert report.finished_at is not None
    assert list((tmp_path / "runs" / "flywheel").glob("report_*.json"))


def test_data_flywheel_counts_only_configured_images_and_matches_labels(monkeypatch, tmp_path) -> None:
    from yolov8.data.data_flywheel import DataFlywheel

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    image_path = candidates / "frame.RAWIMG"
    image_path.write_bytes(b"image")
    (candidates / "notes.txt").write_text("not an image", encoding="utf-8")
    (candidates / "nested").mkdir()

    _install_active_sampler(monkeypatch, [str(image_path)])
    _install_validator(monkeypatch)

    pseudo_module = ModuleType("yolov8.data.pseudo_labeler")

    class FakePseudoLabeler:
        def __init__(self, *_args, **_kwargs) -> None:
            return None

        def generate_yolo_labels(self, unlabeled_dir, output_labels_dir, **_kwargs) -> None:
            for copied_image in Path(unlabeled_dir).iterdir():
                if copied_image.is_file():
                    Path(output_labels_dir, f"{copied_image.stem}.txt").write_text(
                        "0 0.5 0.5 0.2 0.2\n",
                        encoding="utf-8",
                    )

    pseudo_module.PseudoLabeler = FakePseudoLabeler
    monkeypatch.setitem(sys.modules, "yolov8.data.pseudo_labeler", pseudo_module)

    output_dataset = tmp_path / "curated"
    report = DataFlywheel(
        cfg=DictConfig(
            {
                "active_learning.budget": 1,
                "active_learning.finetune_threshold": 99,
                "paths.runs_dir": str(tmp_path / "runs"),
            }
        )
    ).run_cycle(str(candidates), str(output_dataset))

    assert report.total_candidates == 1
    assert report.pseudo_labeled == 1
    assert report.passed_validation == 1
    assert (output_dataset / "images" / image_path.name).exists()
    assert (output_dataset / "labels" / "frame.txt").exists()


def test_data_flywheel_records_pseudo_label_failure(monkeypatch, tmp_path) -> None:
    from yolov8.data.data_flywheel import DataFlywheel

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    image_path = candidates / "frame.jpg"
    image_path.write_bytes(b"image")
    _install_active_sampler(monkeypatch, [str(image_path)])

    pseudo_module = ModuleType("yolov8.data.pseudo_labeler")

    class FailingPseudoLabeler:
        def __init__(self, *_args, **_kwargs) -> None:
            return None

        def generate_yolo_labels(self, *_args, **_kwargs) -> None:
            raise RuntimeError("teacher offline")

    pseudo_module.PseudoLabeler = FailingPseudoLabeler
    monkeypatch.setitem(sys.modules, "yolov8.data.pseudo_labeler", pseudo_module)

    report = DataFlywheel(
        cfg=DictConfig(
            {
                "active_learning.budget": 1,
                "active_learning.finetune_threshold": 99,
                "paths.runs_dir": str(tmp_path / "runs"),
            }
        )
    ).run_cycle(str(candidates), str(tmp_path / "curated"))

    assert report.sampled_hard == 1
    assert report.pseudo_labeled == 0
    assert report.passed_validation == 0
    assert any("teacher offline" in error for error in report.errors)
    assert list((tmp_path / "runs" / "flywheel").glob("report_*.json"))


def test_data_flywheel_vlm_rejection_prevents_commit(monkeypatch, tmp_path) -> None:
    from yolov8.data.data_flywheel import DataFlywheel

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    image_path = candidates / "frame.jpg"
    image_path.write_bytes(b"image")
    _install_active_sampler(monkeypatch, [str(image_path)])
    _install_validator(monkeypatch)

    pseudo_module = ModuleType("yolov8.data.pseudo_labeler")

    class FakePseudoLabeler:
        def __init__(self, *_args, **_kwargs) -> None:
            return None

        def generate_yolo_labels(self, unlabeled_dir, output_labels_dir, **_kwargs) -> None:
            image = next(Path(unlabeled_dir).glob("*.jpg"))
            Path(output_labels_dir, f"{image.stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )

    pseudo_module.PseudoLabeler = FakePseudoLabeler
    monkeypatch.setitem(sys.modules, "yolov8.data.pseudo_labeler", pseudo_module)

    router_module = ModuleType("yolov8.vlm.vlm_router")

    class FakeVLMRouter:
        def __init__(self, cfg=None) -> None:
            self.cfg = cfg

        def query(self, _request):
            return SimpleNamespace(success=True, raw_text="NO")

    router_module.VLMRouter = FakeVLMRouter
    schema_module = ModuleType("yolov8.vlm.vlm_schema")

    class FakeVLMRequest:
        def __init__(self, prompt: str) -> None:
            self.prompt = prompt

    schema_module.VLMRequest = FakeVLMRequest
    monkeypatch.setitem(sys.modules, "yolov8.vlm.vlm_router", router_module)
    monkeypatch.setitem(sys.modules, "yolov8.vlm.vlm_schema", schema_module)

    output_dataset = tmp_path / "curated"
    report = DataFlywheel(
        cfg=DictConfig(
            {
                "active_learning.budget": 1,
                "active_learning.enable_vlm_verify": True,
                "active_learning.finetune_threshold": 99,
                "paths.runs_dir": str(tmp_path / "runs"),
            }
        )
    ).run_cycle(str(candidates), str(output_dataset))

    assert report.pseudo_labeled == 1
    assert report.vlm_validated == 0
    assert report.vlm_rejected == 1
    assert report.passed_validation == 0
    assert not list((output_dataset / "labels").glob("*.txt"))
