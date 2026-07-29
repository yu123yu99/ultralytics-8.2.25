"""Reliable CSV export for Qt table widgets."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile


def _item_text(item) -> str:
    return "" if item is None else str(item.text())


def export_table_csv(table, save_path: str | Path) -> Path:
    """Atomically export table headers and cells as UTF-8 CSV."""
    target = Path(save_path).expanduser()
    if target.suffix.lower() != ".csv":
        target = target.with_suffix(".csv")
    target = target.resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError(f"导出目录不存在: {target.parent}")

    column_count = int(table.columnCount())
    row_count = int(table.rowCount())
    if column_count <= 0 or row_count <= 0:
        raise ValueError("表格中没有可导出的数据")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(
                [_item_text(table.horizontalHeaderItem(column)) for column in range(column_count)]
            )
            for row in range(row_count):
                writer.writerow(
                    [_item_text(table.item(row, column)) for column in range(column_count)]
                )
            file.flush()
            os.fsync(file.fileno())
        temp_path.replace(target)
        return target
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


__all__ = ["export_table_csv"]
