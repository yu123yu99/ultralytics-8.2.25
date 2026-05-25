from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.main_window.window import MainWindow
from yolov8.gui.widgets.model_library_page import ModelLibraryPage
from yolov8.gui.widgets.model_delivery_page import ModelDeliveryCenterPage
from yolov8.gui.widgets.nav_bar import NavBar


HIDDEN_DELIVERY_ENTRIES = {"export", "prune", "quantize", "compress", "deploy"}


def _nav_ids() -> list[str]:
    return [page_id for _title, _expanded, items in NavBar._SECTIONS for page_id, _label, _icon in items]


def test_nav_groups_model_delivery_entries():
    nav_ids = _nav_ids()

    assert "model_delivery" in nav_ids
    assert HIDDEN_DELIVERY_ENTRIES.isdisjoint(nav_ids)


def test_layout_manager_registers_delivery_center(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "model_delivery" in manager._lazy_registry
    assert HIDDEN_DELIVERY_ENTRIES.isdisjoint(manager._lazy_registry)
    assert manager._lazy_registry["model_delivery"]().__class__ is ModelDeliveryCenterPage
    for entry in HIDDEN_DELIVERY_ENTRIES:
        assert manager._resolve_page_alias(entry) == (
            "model_delivery",
            {"delivery_tab": entry},
        )


def test_layout_manager_delivery_alias_opens_center_tab(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    manager.switch_page_with_context("deploy", {})

    page = manager._pages["model_delivery"]
    assert isinstance(page, ModelDeliveryCenterPage)
    assert page._tab_id_for_index(page._tabs.currentIndex()) == "deploy"


def test_market_page_no_longer_opens_model_marketplace(monkeypatch, qtbot):
    opened = []
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window, "open_dialog_by_name", lambda name: opened.append(name))

    window._on_page_changed("market")

    assert opened == []


def test_model_library_opens_model_marketplace(monkeypatch, qtbot):
    opened = []

    class DummyDialog:
        def exec(self):
            opened.append("exec")

    def fake_create_dialog(name, parent=None, **_kwargs):
        opened.append((name, parent.__class__.__name__))
        return DummyDialog()

    monkeypatch.setattr(
        "yolov8.gui.widgets.model_library_page.DialogFactory.create_dialog",
        fake_create_dialog,
    )
    page = ModelLibraryPage()
    qtbot.addWidget(page)

    page._on_open_model_marketplace()

    assert opened == [("model_marketplace", "ModelLibraryPage"), "exec"]
