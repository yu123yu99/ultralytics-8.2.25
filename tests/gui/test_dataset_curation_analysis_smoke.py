from types import SimpleNamespace

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel

from yolov8.gui.widgets import dataset_page_curation_tabs as curation


def test_analysis_completion_clears_every_chart_without_result(qtbot, monkeypatch):
    labels = [QLabel("生成中"), QLabel("旧图表")]
    for label in labels:
        qtbot.addWidget(label)
        label.setPixmap(QPixmap(2, 2))
    summary = QLabel()
    qtbot.addWidget(summary)
    page = SimpleNamespace(_an_summary=summary, _an_chart_lbls=labels)
    monkeypatch.setattr(curation, "_show_dataset_curation_toast", lambda *args, **kwargs: None)

    curation._on_an_done(page, {"summary": "分析完成", "charts": []})

    assert summary.text() == "分析完成"
    assert [label.text() for label in labels] == ["无数据", "无数据"]
    assert all(label.pixmap().isNull() for label in labels)
