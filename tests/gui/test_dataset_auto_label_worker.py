from __future__ import annotations

from threading import Event
from types import SimpleNamespace

from yolov8.gui.widgets.dataset_page_workers import _AutoLabelThread
from yolov8.utils.data import auto_labeler as auto_labeler_module


class _Model:
    names = {0: "defect"}

    def predict(self, _path: str, **_kwargs):
        return [SimpleNamespace(boxes=None)]


class _BlockingModel(_Model):
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def predict(self, _path: str, **_kwargs):
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test model was not released")
        return [SimpleNamespace(boxes=None)]


def test_auto_label_worker_runs_transactional_service(monkeypatch, tmp_path) -> None:
    images = tmp_path / "images"
    nested = images / "line-a" / "sample.jpg"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"image")
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    original = auto_labeler_module.AutoLabeler
    model = _Model()
    monkeypatch.setattr(
        auto_labeler_module,
        "AutoLabeler",
        lambda path, cfg=None: original(path, cfg=cfg, model=model),
    )
    cfg = {"data_auto_label": {"output_dirname": "generated_labels"}}
    completed: list[int] = []
    progress: list[int] = []
    errors: list[str] = []
    worker = _AutoLabelThread(str(images), str(model_path), 0.4, cfg=cfg)
    worker.finished_ok.connect(completed.append)
    worker.progress.connect(progress.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    output = tmp_path / "generated_labels"
    assert completed == [1]
    assert progress[-1] == 100
    assert errors == []
    assert (output / "line-a" / "sample.txt").read_bytes() == b""
    assert (output / "classes.txt").read_text(encoding="utf-8") == "defect\n"
    assert (output / "auto_label_manifest.json").is_file()


def test_auto_label_worker_emits_cancelled_without_output(
    qtbot, monkeypatch, tmp_path
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "sample.jpg").write_bytes(b"image")
    original = auto_labeler_module.AutoLabeler
    model = _BlockingModel()
    monkeypatch.setattr(
        auto_labeler_module,
        "AutoLabeler",
        lambda path, cfg=None: original(path, cfg=cfg, model=model),
    )
    cancelled: list[str] = []
    errors: list[str] = []
    worker = _AutoLabelThread(str(images), str(tmp_path / "model.pt"))
    worker.cancelled.connect(cancelled.append)
    worker.error_occurred.connect(errors.append)
    worker.start()
    assert model.started.wait(timeout=5)
    worker.requestInterruption()
    model.release.set()

    assert worker.wait(5000)
    qtbot.waitUntil(lambda: bool(cancelled), timeout=1000)

    assert cancelled == ["自动标注已取消"]
    assert errors == []
    assert not (tmp_path / "auto_labels").exists()


def test_auto_label_worker_propagates_policy_default_and_closes(
    monkeypatch,
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    state = SimpleNamespace(model_path="unset", closed=False)

    class FakeLabeler:
        def __init__(self, model_path, cfg=None) -> None:
            state.model_path = model_path

        def run_on_folder(self, *_args, **_kwargs):
            return {
                "success": True,
                "status": "ok",
                "processed_images": 0,
                "labels_written": 0,
                "detections_written": 0,
                "output_dir": str(tmp_path / "auto_labels"),
                "manifest_file": str(tmp_path / "auto_labels" / "manifest.json"),
            }

        def close(self) -> None:
            state.closed = True

    monkeypatch.setattr(auto_labeler_module, "AutoLabeler", FakeLabeler)
    worker = _AutoLabelThread(str(images), None)

    worker.run()

    assert state.model_path is None
    assert state.closed is True
