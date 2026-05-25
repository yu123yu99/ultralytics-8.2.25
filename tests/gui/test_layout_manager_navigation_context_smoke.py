from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager


class _ContextPage(QWidget):
    def __init__(self):
        super().__init__()
        self.received = None

    def apply_navigation_context(self, context):
        self.received = dict(context)


def test_layout_manager_switch_page_with_context_delivers_payload(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    page = _ContextPage()
    manager._lazy_registry["ctx_page"] = lambda: page

    manager.switch_page_with_context("ctx_page", {"site_id": "site_a", "site_name": "一号站点"})

    assert page.received == {"site_id": "site_a", "site_name": "一号站点"}
