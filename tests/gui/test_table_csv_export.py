from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

from yolov8.gui.widgets.table_csv_export import export_table_csv


def _table() -> QTableWidget:
    table = QTableWidget(2, 3)
    table.setHorizontalHeaderLabels(["模型", "指标", "备注"])
    table.setItem(0, 0, QTableWidgetItem("a.pt"))
    table.setItem(0, 1, QTableWidgetItem("0.9123"))
    table.setItem(1, 0, QTableWidgetItem("b.pt"))
    table.setItem(1, 1, QTableWidgetItem("0.9000"))
    return table


def test_export_table_csv_atomically_replaces_target_and_handles_empty_cells(qtbot, tmp_path):
    table = _table()
    qtbot.addWidget(table)
    target = tmp_path / "comparison"

    exported = export_table_csv(table, target)

    assert exported == tmp_path / "comparison.csv"
    with exported.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert rows == [
        ["模型", "指标", "备注"],
        ["a.pt", "0.9123", ""],
        ["b.pt", "0.9000", ""],
    ]
    assert not list(tmp_path.glob("*.tmp"))


def test_export_table_csv_cleans_temp_file_when_publish_fails(qtbot, tmp_path, monkeypatch):
    table = _table()
    qtbot.addWidget(table)
    target = tmp_path / "failed.csv"
    target.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        Path,
        "replace",
        lambda _self, _target: (_ for _ in ()).throw(OSError("publish failed")),
    )

    with pytest.raises(OSError, match="publish failed"):
        export_table_csv(table, target)

    assert not [path for path in tmp_path.iterdir() if path.suffix == ".tmp"]
    assert target.read_text(encoding="utf-8") == "existing"
