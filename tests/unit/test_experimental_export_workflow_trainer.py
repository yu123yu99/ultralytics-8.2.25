from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace


class TestLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.error_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.debug_messages: list[str] = []

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(str(message) % args if args else str(message))

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(str(message) % args if args else str(message))

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(str(message) % args if args else str(message))


class ArrayValue:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Box:
    def __init__(self, cls_id, xyxy):
        self.cls = [cls_id]
        self.conf = [0.9]
        self.xyxy = [ArrayValue(xyxy)]


class Boxes:
    def __init__(self, boxes):
        self._boxes = boxes

    def __len__(self):
        return len(self._boxes)

    def __getitem__(self, index):
        return self._boxes[index]


def test_predict_export_yolo_validates_shape_and_reports_zero_exports(tmp_path) -> None:
    from yolov8.core.experimental.predict_export import export_to_yolo

    logger = TestLogger()
    result = SimpleNamespace(
        path=str(tmp_path / "image.jpg"),
        orig_shape=(100, 200),
        boxes=Boxes([Box(1, [50.0, 20.0, 150.0, 80.0])]),
    )

    output_dir = tmp_path / "labels"
    assert export_to_yolo([result], output_dir, "model.pt", "source", logger) is True
    assert (output_dir / "image.txt").read_text(encoding="utf-8") == "1 0.500000 0.500000 0.500000 0.600000\n"

    assert export_to_yolo([SimpleNamespace(path="missing.jpg", boxes=Boxes([]))], tmp_path / "missing", "", "", logger) is False
    assert export_to_yolo(
        [SimpleNamespace(path="zero.jpg", orig_shape=(0, 100), boxes=Boxes([]))],
        tmp_path / "zero",
        "",
        "",
        logger,
    ) is False
    assert logger.warning_messages


def test_predict_export_csv_json_xml_and_dispatch(tmp_path) -> None:
    from yolov8.core.experimental import predict_export

    logger = TestLogger()
    result = SimpleNamespace(
        path=str(tmp_path / "frame.jpg"),
        names={0: "person"},
        boxes=Boxes([Box(0, [1.0, 2.0, 11.0, 22.0])]),
    )
    empty_result = SimpleNamespace(path=str(tmp_path / "empty.jpg"), boxes=None)

    csv_path = tmp_path / "exports" / "detections.csv"
    json_path = tmp_path / "exports" / "detections.json"
    xml_path = tmp_path / "exports" / "detections.xml"

    assert predict_export.export_to_csv([result, empty_result], csv_path, logger) is True
    assert "person" in csv_path.read_text(encoding="utf-8-sig")

    assert predict_export.export_to_json([result, empty_result], json_path, "model.pt", "source", logger) is True
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["model_path"] == "model.pt"
    assert data["detections"][0]["boxes"][0]["class_name"] == "person"
    assert data["detections"][1]["boxes"] == []

    assert predict_export.export_to_xml([result], xml_path, "model.pt", "source", logger) is True
    assert "<name>person</name>" in xml_path.read_text(encoding="utf-8")

    assert predict_export.export_to_csv([None], tmp_path / "empty.csv", logger) is False

    class PathHelper:
        def get_predict_output_dir(self):
            return str(tmp_path / "dispatch")

    source = tmp_path / "frame.jpg"
    source.write_bytes(b"image")
    assert predict_export.export_results(result, "model.pt", str(source), "json", {}, logger, PathHelper()) is True
    assert list((tmp_path / "dispatch").glob("detections_frame_*.json"))
    assert predict_export.export_results(result, "model.pt", str(source), "bad", {}, logger, PathHelper()) is False
    assert predict_export.export_results(result, "model.pt", str(source), "json", {}, logger, None) is False


def test_workflow_utils_run_command_branches(monkeypatch, tmp_path) -> None:
    from yolov8.core.experimental import workflow_utils
    from yolov8.utils.common import process_utils

    logger = TestLogger()
    workflow_utils._CTX = (None, logger, None)
    captured = {}

    def fake_run(command, **kwargs):
        captured.update({"command": command, **kwargs})
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(
        process_utils,
        "resolve_executable",
        lambda command: f"/trusted/{command}",
    )
    monkeypatch.setattr(workflow_utils.subprocess, "run", fake_run)
    assert workflow_utils.run_command(["cmd", "arg"], shell=False, timeout=1) is True
    assert captured["command"] == ["/trusted/cmd", "arg"]
    assert captured["shell"] is False
    assert captured["errors"] == "replace"

    assert workflow_utils.run_command(["cmd"], shell=True) is False
    assert "shell" in logger.error_messages[-1]

    assert workflow_utils.run_command("") is False
    assert logger.error_messages[-1]

    monkeypatch.setattr(workflow_utils.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(returncode=2, stderr="bad"))
    assert workflow_utils.run_command("bad") is False

    monkeypatch.setattr(
        workflow_utils.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="slow", timeout=1)),
    )
    assert workflow_utils.run_command("slow", timeout=1) is False

    monkeypatch.setattr(
        workflow_utils.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert workflow_utils.run_command("boom") is False

    created_dir = tmp_path / "created"
    assert workflow_utils.create_directory(str(created_dir)) is True
    assert created_dir.exists()
    file_path = tmp_path / "file.txt"
    file_path.write_text("ok", encoding="utf-8")
    assert workflow_utils.check_file_exists(file_path) is True
    assert workflow_utils.check_file_exists(tmp_path / "missing.txt") is False


def test_private_trainer_thread_lifecycle_threshold_and_worker(monkeypatch, tmp_path) -> None:
    from yolov8.core.experimental import private_trainer

    created_threads = []

    class FakeThread:
        def __init__(self, target, args, daemon=False):
            self.target = target
            self.args = args
            self.daemon = daemon
            self.started = False
            created_threads.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(private_trainer.threading, "Thread", FakeThread)
    trainer = private_trainer.PrivateTrainer(
        "base.pt",
        "data.yaml",
        mined_samples_dir=str(tmp_path / "samples"),
        train_project=str(tmp_path / "runs"),
        device="cpu",
        workers=1,
    )

    assert trainer.start_finetune(epochs=2, imgsz=128) is True
    assert trainer.is_training is True
    assert created_threads[0].args == (2, 128)
    assert created_threads[0].daemon is True
    assert trainer.start_finetune() is False

    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "a.jpg").write_bytes(b"x")
    (samples / "b.PNG").write_bytes(b"x")
    (samples / "notes.txt").write_text("ignore", encoding="utf-8")
    assert trainer.check_mined_samples_threshold(threshold=2) is True
    assert trainer.check_mined_samples_threshold(threshold=3) is False

    events = []
    monkeypatch.setattr(
        private_trainer,
        "event_bus",
        SimpleNamespace(publish=lambda topic, payload, sender="": events.append((topic, payload, sender))),
    )

    train_kwargs = {}

    class FakeYOLO:
        def __init__(self, model_path):
            self.model_path = model_path

        def train(self, **kwargs):
            train_kwargs.update(kwargs)
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.42})

    monkeypatch.setattr(private_trainer, "YOLO", FakeYOLO)
    trainer.is_training = True
    trainer._train_worker(epochs=3, imgsz=256)

    assert trainer.is_training is False
    assert [event[1]["action"] for event in events] == ["finetune_start", "finetune_success"]
    assert train_kwargs["device"] == "cpu"
    assert train_kwargs["workers"] == 1
    assert train_kwargs["project"] == str(tmp_path / "runs")


def test_private_trainer_publish_failures_are_isolated(monkeypatch) -> None:
    from yolov8.core.experimental import private_trainer

    logger = TestLogger()
    monkeypatch.setattr(private_trainer, "logger", logger)
    monkeypatch.setattr(
        private_trainer,
        "event_bus",
        SimpleNamespace(publish=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bus down"))),
    )
    monkeypatch.setattr(
        private_trainer,
        "YOLO",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("train down")),
    )

    trainer = private_trainer.PrivateTrainer("base.pt", "data.yaml")
    trainer.is_training = True
    trainer._train_worker(epochs=1, imgsz=64)

    assert trainer.is_training is False
    assert logger.debug_messages
