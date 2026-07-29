from pathlib import Path
import unicodedata

from PySide6.QtWidgets import QLabel, QPushButton

from yolov8.core.hard_example_reviewer import ReviewStatus
from yolov8.gui.widgets import hard_example_review_page as hard_example_review_page_module


class _Sample:
    def __init__(self, image_path: Path, status: ReviewStatus = ReviewStatus.PENDING):
        self.image_path = image_path
        self.label_path = image_path.with_suffix(".txt")
        self.boxes = []
        self.status = status
        self.conf_score = 0.12
        self.filename = image_path.name


class _Reviewer:
    def __init__(self, samples):
        self._samples = samples

    def get_samples(self):
        return self._samples

    def modify_boxes(self, idx, boxes):
        self._samples[idx].boxes = boxes

    def approve(self, idx):
        self._samples[idx].status = ReviewStatus.APPROVED

    def reject(self, idx):
        self._samples[idx].status = ReviewStatus.REJECTED

    def set_status(self, idx, status):
        self._samples[idx].status = status

    @property
    def stats(self):
        total = len(self._samples)
        approved = sum(1 for sample in self._samples if sample.status == ReviewStatus.APPROVED)
        rejected = sum(1 for sample in self._samples if sample.status == ReviewStatus.REJECTED)
        return {
            "total": total,
            "approved": approved,
            "rejected": rejected,
            "pending": total - approved - rejected,
        }


def test_hard_example_review_page_uses_extracted_helpers(qtbot):
    page = hard_example_review_page_module.HardExampleReviewPage()
    qtbot.addWidget(page)

    assert page is not None
    assert hard_example_review_page_module._ScanWorker.__module__.endswith(
        "hard_example_review_helpers"
    )
    assert hard_example_review_page_module._CommitWorker.__module__.endswith(
        "hard_example_review_helpers"
    )
    assert hard_example_review_page_module._AnnotatedImageView.__module__.endswith(
        "hard_example_review_helpers"
    )
    assert hard_example_review_page_module._WeatherAugWorker.__module__.endswith(
        "hard_example_review_helpers"
    )
    assert page._img_view.__class__.__module__.endswith("hard_example_review_helpers")
    assert page._setup_ui.__module__.endswith("hard_example_review_page_sections")
    assert page._make_header.__module__.endswith("hard_example_review_page_sections")
    assert page._make_action_bar.__module__.endswith(
        "hard_example_review_page_sections"
    )
    assert page._dir_lbl.text()


def test_hard_example_review_page_uses_qt_icons_without_emoji_text(qtbot, tmp_path):
    page = hard_example_review_page_module.HardExampleReviewPage()
    qtbot.addWidget(page)

    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"fake-image")
    page._reviewer = _Reviewer(
        [
            _Sample(image_path, ReviewStatus.PENDING),
            _Sample(image_path, ReviewStatus.APPROVED),
            _Sample(image_path, ReviewStatus.REJECTED),
        ]
    )
    page._samples = page._reviewer.get_samples()
    page._refresh_list()

    text_widgets = page.findChildren(QLabel) + page.findChildren(QPushButton)
    visible_texts = [widget.text() for widget in text_widgets]
    visible_texts.extend(
        page._list_widget.item(index).text()
        for index in range(page._list_widget.count())
    )
    emoji_symbols = [
        char
        for text in visible_texts
        for char in text
        if unicodedata.category(char) in {"So", "Sk"}
    ]

    assert emoji_symbols == []
    assert not page._btn_weather_output.icon().isNull()
    assert not page._btn_weather_run.icon().isNull()
    assert not page._btn_prev.icon().isNull()
    assert not page._btn_reject.icon().isNull()
    assert not page._btn_approve.icon().isNull()
    assert not page._btn_next.icon().isNull()
    assert not page._btn_restore.icon().isNull()
    assert not page._btn_commit.icon().isNull()


def test_hard_example_review_page_can_sync_active_pool_status_flow(qtbot, monkeypatch, tmp_path):
    image_path = tmp_path / "sample_a.jpg"
    image_path.write_bytes(b"fake-image")
    (tmp_path / "sample_a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    store = {
        "sample-a": {
            "sample_id": "sample-a",
            "stored_image": str(image_path.resolve()),
            "status": "待复核",
        }
    }
    status_calls = []

    def _list_samples():
        return [type("Record", (), payload.copy())() for payload in store.values()]

    def _summarize(records):
        summary = {
            "待复核": 0,
            "已采纳": 0,
            "已忽略": 0,
            "已送训练": 0,
        }
        for record in records:
            summary[record.status] += 1
        return summary

    def _update_status(sample_id, status, note="", metadata=None):
        payload = dict(store[sample_id])
        payload["status"] = status
        store[sample_id] = payload
        status_calls.append((sample_id, status, note))
        return type("Record", (), payload.copy())()

    monkeypatch.setattr(
        hard_example_review_page_module,
        "list_active_learning_samples",
        lambda: _list_samples(),
    )
    monkeypatch.setattr(
        hard_example_review_page_module,
        "summarize_active_learning_status",
        lambda records: _summarize(records),
    )
    monkeypatch.setattr(
        hard_example_review_page_module,
        "update_active_learning_sample_status",
        _update_status,
    )
    monkeypatch.setattr(
        hard_example_review_page_module.QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: None),
    )

    page = hard_example_review_page_module.HardExampleReviewPage()
    qtbot.addWidget(page)

    page._reviewer = _Reviewer([_Sample(image_path)])
    page._samples = page._reviewer.get_samples()
    page._active_pool_mode = True
    page._img_view.get_boxes = lambda: []
    shown = []
    page._show_sample = lambda idx: shown.append(idx)
    page._refresh_active_learning_context()
    page._refresh_list()
    page._update_stats()
    page._cur_idx = 0

    page._on_approve()
    assert status_calls[-1] == ("sample-a", "已采纳", "人工复核通过")
    assert page._stat_approved.text() == "1"

    page._on_commit_done(1, True)
    assert status_calls[-1] == ("sample-a", "已送训练", "已送入增量训练")
    assert "已送训练" in page._pool_summary_lbl.text()

    page._pool_filter_combo.setCurrentIndex(4)
    assert page._visible_indices == [0]

    page._on_restore_pending()
    assert status_calls[-1] == ("sample-a", "待复核", "恢复为待复核")
    assert shown


def test_hard_example_review_page_can_batch_update_selected_samples(
    qtbot, monkeypatch, tmp_path
):
    image_a = tmp_path / "sample_a.jpg"
    image_b = tmp_path / "sample_b.jpg"
    image_a.write_bytes(b"fake-image-a")
    image_b.write_bytes(b"fake-image-b")
    (tmp_path / "sample_a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (tmp_path / "sample_b.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    store = {
        "sample-a": {
            "sample_id": "sample-a",
            "stored_image": str(image_a.resolve()),
            "status": hard_example_review_page_module.ACTIVE_LEARNING_STATUS_PENDING,
        },
        "sample-b": {
            "sample_id": "sample-b",
            "stored_image": str(image_b.resolve()),
            "status": hard_example_review_page_module.ACTIVE_LEARNING_STATUS_PENDING,
        },
    }
    status_calls = []

    def _list_samples():
        return [type("Record", (), payload.copy())() for payload in store.values()]

    def _summarize(records):
        summary = {
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_PENDING: 0,
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_ACCEPTED: 0,
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_REJECTED: 0,
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_TRAINING: 0,
        }
        for record in records:
            summary[record.status] += 1
        return summary

    def _update_status(sample_id, status, note="", metadata=None):
        payload = dict(store[sample_id])
        payload["status"] = status
        store[sample_id] = payload
        status_calls.append((sample_id, status, note))
        return type("Record", (), payload.copy())()

    monkeypatch.setattr(
        hard_example_review_page_module,
        "list_active_learning_samples",
        lambda: _list_samples(),
    )
    monkeypatch.setattr(
        hard_example_review_page_module,
        "summarize_active_learning_status",
        lambda records: _summarize(records),
    )
    monkeypatch.setattr(
        hard_example_review_page_module,
        "update_active_learning_sample_status",
        _update_status,
    )
    monkeypatch.setattr(
        hard_example_review_page_module.QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: None),
    )

    page = hard_example_review_page_module.HardExampleReviewPage()
    qtbot.addWidget(page)

    page._reviewer = _Reviewer([_Sample(image_a), _Sample(image_b)])
    page._samples = page._reviewer.get_samples()
    page._active_pool_mode = True
    page._refresh_active_learning_context()
    page._refresh_list()
    page._update_stats()

    page._list_widget.item(0).setSelected(True)
    page._list_widget.item(1).setSelected(True)
    page._on_sample_selection_changed()
    assert "2 / 2" in page._selection_summary_lbl.text()

    page._on_batch_approve()
    assert page._stat_approved.text() == "2"
    assert status_calls[-2:] == [
        (
            "sample-a",
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_ACCEPTED,
            "批量采纳",
        ),
        (
            "sample-b",
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_ACCEPTED,
            "批量采纳",
        ),
    ]

    page._list_widget.item(0).setSelected(True)
    page._list_widget.item(1).setSelected(True)
    page._on_sample_selection_changed()
    page._on_batch_restore_pending()
    assert page._stat_pending.text() == "2"
    assert status_calls[-2:] == [
        (
            "sample-a",
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_PENDING,
            "批量恢复待复核",
        ),
        (
            "sample-b",
            hard_example_review_page_module.ACTIVE_LEARNING_STATUS_PENDING,
            "批量恢复待复核",
        ),
    ]
