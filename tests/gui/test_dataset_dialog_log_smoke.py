import pytest

from yolov8.gui.dialogs.dataset_dialog import DatasetDialog
from yolov8.gui.dialogs.dataset_factory_dialog import DatasetFactoryDialog


@pytest.mark.parametrize("dialog_cls", [DatasetDialog, DatasetFactoryDialog])
def test_dataset_dialog_log_lines_preserve_text_and_inherit_theme(
    qtbot, dialog_cls
):
    dialog = dialog_cls()
    qtbot.addWidget(dialog)

    dialog._log_line("<b>literal</b>", "#FF4444")

    assert "<b>literal</b>" in dialog._log.toPlainText()
    assert "#ff4444" not in dialog._log.toHtml().lower()
