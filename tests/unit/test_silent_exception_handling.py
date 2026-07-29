from pathlib import Path

import pytest

from yolov8.utils import ops_diagnostics, ops_runtime_inspection


def test_diagnostic_redaction_fails_closed_on_unreadable_file(tmp_path, monkeypatch):
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    blocked = package_dir / "config.yaml"
    blocked.write_text("password: secret", encoding="utf-8")
    original_read_text = Path.read_text

    def guarded_read_text(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("blocked")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)

    with pytest.raises(RuntimeError, match="Failed to redact diagnostic file"):
        ops_diagnostics._redact_package_text_files(package_dir, tmp_path)


def test_log_classifier_reports_unreadable_sources(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked.log"
    blocked.write_text("ERROR should not be silently ignored", encoding="utf-8")
    original_read_text = Path.read_text

    def guarded_read_text(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("blocked")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    report = ops_runtime_inspection.classify_log_anomalies(
        [blocked], project_root=tmp_path
    )

    assert report.source_count == 0
    assert report.categories["其他异常"]["count"] == 1
    assert "log read failed" in report.categories["其他异常"]["examples"][0]


def test_poisson_worker_does_not_report_success_when_all_sources_fail(tmp_path):
    qt_core = pytest.importorskip("PySide6.QtCore")
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from yolov8.gui.widgets.dataset_page_workers_synthesis import _PoissonThread

    app = qt_core.QCoreApplication.instance() or qt_core.QCoreApplication([])
    source_dir = tmp_path / "source"
    background_dir = tmp_path / "background"
    source_dir.mkdir()
    background_dir.mkdir()
    (source_dir / "broken.jpg").write_bytes(b"not an image")
    assert cv2.imwrite(
        str(background_dir / "background.jpg"),
        np.zeros((16, 16, 3), dtype=np.uint8),
    )

    errors = []
    successes = []
    worker = _PoissonThread(str(source_dir), str(background_dir))
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(successes.append)
    worker.run()

    assert app is not None
    assert successes == []
    assert errors and "produced no images" in errors[0]
