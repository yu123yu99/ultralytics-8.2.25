from __future__ import annotations

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QTextEdit


def append_plain_text(text_edit: QTextEdit, text: object) -> None:
    cursor = text_edit.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.End)
    if not text_edit.document().isEmpty():
        cursor.insertBlock()
    cursor.insertText(str(text))
    text_edit.setTextCursor(cursor)

    scrollbar = text_edit.verticalScrollBar()
    scrollbar.setValue(scrollbar.maximum())


__all__ = ["append_plain_text"]
