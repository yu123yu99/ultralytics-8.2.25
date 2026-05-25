from yolov8.gui.widgets.log_card import LogCard


def test_log_card_empty_state_is_actionable(qtbot):
    card = LogCard()
    qtbot.addWidget(card)

    assert card._stack.currentIndex() == 0
    assert card._empty_badge.text() == "待命"
    assert card._empty_title.text() == "等待运行日志"
    assert "启动推理" in card._empty_hint.text()
    assert [chip.text() for chip in card._empty_level_chips] == ["INFO", "WARN", "ERROR"]


def test_log_card_flushes_buffered_entries(qtbot):
    card = LogCard()
    qtbot.addWidget(card)

    for idx in range(50):
        card.append(f"line-{idx}", "INFO")
    card.write_stream("progress 10%")
    card.write_stream("\rprogress 100%")

    qtbot.waitUntil(lambda: "line-49" in card._log_edit.toPlainText(), timeout=2000)
    qtbot.waitUntil(lambda: "progress 100%" in card._log_edit.toPlainText(), timeout=2000)

    plain_text = card._log_edit.toPlainText()
    assert "line-0" in plain_text
    assert "line-49" in plain_text
    assert "progress 100%" in plain_text
