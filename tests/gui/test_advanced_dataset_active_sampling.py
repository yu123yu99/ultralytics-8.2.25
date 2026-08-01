from __future__ import annotations

import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from PySide6.QtCore import QThread

from yolov8.gui.dialogs.advanced_dataset_dialog import (
    AdvancedDatasetDialog,
    _ActiveThread,
    _AdvValidThread,
    _EmbedThread,
    _HeatmapThread,
    format_active_sampling_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_active_sampling_tab_exposes_all_canonical_strategies(qtbot) -> None:
    dialog = AdvancedDatasetDialog()
    qtbot.addWidget(dialog)

    combo = dialog._active_strat_combo

    assert [combo.itemText(index) for index in range(combo.count())] == [
        "uncertainty",
        "diversity",
        "hybrid",
    ]
    assert dialog._active_budget_spn.value() == 100
    assert dialog._active_budget_spn.maximum() == 2000


def test_active_thread_routes_hybrid_to_native_sampler(
    monkeypatch,
    qtbot,
) -> None:
    calls: list[dict[str, object]] = []
    closed: list[bool] = []
    module = ModuleType("yolov8.data.active_sampler")

    class FakeSampler:
        def __init__(self, images_dir) -> None:
            assert images_dir == "candidates"

        def hybrid_sampling(self, **kwargs):
            calls.append(kwargs)
            return {
                "sampled_paths": ["candidates/a.jpg"],
                "strategy": "hybrid",
                "status": "ok",
            }

        def close(self) -> None:
            closed.append(True)

    module.ActiveSampler = FakeSampler
    monkeypatch.setitem(sys.modules, "yolov8.data.active_sampler", module)
    thread = _ActiveThread(
        "candidates",
        "hybrid",
        3,
        "labeled",
    )
    results: list[dict] = []
    thread.result_ready.connect(results.append)

    thread.run()
    qtbot.wait(1)

    assert len(calls) == 1
    assert calls[0]["labeled_images_dir"] == "labeled"
    assert calls[0]["budget"] == 3
    assert callable(calls[0]["should_cancel"])
    assert closed == [True]
    assert results == [
        {
            "sampled_paths": ["candidates/a.jpg"],
            "strategy": "hybrid",
            "status": "ok",
        }
    ]


def test_active_sampling_result_formatter_never_reports_failure_as_success() -> None:
    failed = format_active_sampling_result(
        {
            "sampled_paths": [],
            "strategy": "uncertainty",
            "status": "failed",
            "failures": [
                {"stage": "model_load", "error": "missing model"}
            ],
        },
        "candidates",
        max_paths=10,
    )
    partial = format_active_sampling_result(
        {
            "sampled_paths": ["candidates/nested/a.jpg"],
            "scores": [0.75],
            "strategy": "hybrid",
            "status": "partial",
            "evaluated_count": 1,
            "failed_count": 1,
            "coverage": 0.5,
        },
        "candidates",
        max_paths=10,
    )

    assert failed == [
        "采样失败（策略: uncertainty）",
        "  model_load: missing model",
    ]
    assert "完成" not in failed[0]
    assert partial[0].startswith("采样部分完成")
    assert partial[1].endswith("覆盖率 50.0%")
    assert partial[-1] == "  nested\\a.jpg  分数 0.7500"


@pytest.mark.parametrize(
    ("task", "num_keypoints", "row", "count_key"),
    [
        ("segment", 1, "0 0 0 1 0 1 1\n", "total_polygons"),
        (
            "pose",
            1,
            "0 0.5 0.5 0.2 0.2 0.5 0.5 2\n",
            "total_instances",
        ),
    ],
)
def test_advanced_validation_worker_uses_real_annotation_validators(
    qtbot,
    tmp_path,
    task,
    num_keypoints,
    row,
    count_key,
) -> None:
    (tmp_path / "sample.txt").write_text(row, encoding="utf-8")
    thread = _AdvValidThread(
        str(tmp_path),
        task,
        num_keypoints,
        auto_fix=False,
    )
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()
    qtbot.wait(1)

    assert errors == []
    assert results[0]["is_valid"] is True
    assert results[0][count_key] == 1


def test_heatmap_worker_uses_real_analyzer_and_emits_png(qtbot, tmp_path) -> None:
    (tmp_path / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    thread = _HeatmapThread(str(tmp_path), 128, 4.0)
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()
    qtbot.wait(1)

    assert errors == []
    assert results[0]["total_annotations"] == 1
    assert results[0]["heatmap_png"].startswith(b"\x89PNG")
    assert "heatmap_bgr" not in results[0]


def test_heatmap_worker_reports_png_encoding_failure(
    monkeypatch,
    qtbot,
    tmp_path,
) -> None:
    (tmp_path / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("cv2.imencode", lambda *_args: (False, None))
    thread = _HeatmapThread(str(tmp_path), 128, 4.0)
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()
    qtbot.wait(1)

    assert results == []
    assert errors == ["热力图 PNG 编码失败"]


def test_embedding_worker_uses_real_visualizer(qtbot, tmp_path) -> None:
    import cv2
    import numpy as np

    image = np.full((24, 24, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / "sample.jpg"), image)
    thread = _EmbedThread(str(tmp_path), "pca")
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()
    qtbot.wait(1)

    assert errors == []
    assert results[0]["processed_images"] == 1
    assert len(results[0]["embeddings_2d"]) == 1
    assert len(results[0]["outlier_mask"]) == 1


def test_advanced_dataset_dialog_real_thread_cancels_and_cleans_reference(
    qtbot,
) -> None:
    dialog = AdvancedDatasetDialog()
    qtbot.addWidget(dialog)

    class BlockingThread(QThread):
        def run(self) -> None:
            while not self.isInterruptionRequested():
                time.sleep(0.005)

    thread = BlockingThread(dialog)
    dialog._bind_worker("_embed_thread", thread)

    try:
        thread.start()
        qtbot.waitUntil(thread.isRunning, timeout=2_000)
        assert dialog._cancel_btn.isEnabled() is True

        dialog._cancel_background_tasks()
        qtbot.waitUntil(
            lambda: dialog._embed_thread is None,
            timeout=2_000,
        )

        assert dialog._cancel_btn.isEnabled() is False
        assert dialog._lifecycle_status.text() == ""
    finally:
        assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True


def test_advanced_dataset_dialog_shutdown_retains_running_thread_after_timeout(
    qtbot,
) -> None:
    dialog = AdvancedDatasetDialog()
    qtbot.addWidget(dialog)

    class ThreadStub:
        interruption_requested = False

        @staticmethod
        def isRunning() -> bool:
            return True

        def requestInterruption(self) -> None:
            self.interruption_requested = True

        @staticmethod
        def wait(_timeout_ms: int) -> bool:
            return False

    thread = ThreadStub()
    dialog._heatmap_thread = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.interruption_requested is True
    assert dialog._heatmap_thread is thread


def test_advanced_dataset_dialog_shutdown_config_is_synchronized() -> None:
    values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        values.append(
            document["gui"]["defaults"]["advanced_dataset_dialog"][
                "background_thread_shutdown_timeout_ms"
            ]
        )

    assert values == [3000] * len(CONFIG_FILES)
