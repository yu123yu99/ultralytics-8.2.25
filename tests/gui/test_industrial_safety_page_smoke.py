from PySide6.QtWidgets import QTabWidget

from yolov8.gui.widgets import industrial_safety_page as industrial_safety_page_module


def test_industrial_safety_page_uses_extracted_tabs(qtbot):
    page = industrial_safety_page_module.IndustrialSafetyPage()
    qtbot.addWidget(page)

    tabs = page.findChild(QTabWidget, "IndustrialSafetyTabs")
    assert tabs is not None
    assert tabs.count() == 5

    assert industrial_safety_page_module._SystemWatchdogTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._ThermalWatchdogTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._ModelEncryptionTab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._OPCUATab.__module__.endswith(
        "industrial_safety_tabs"
    )
    assert industrial_safety_page_module._TwinStreamerTab.__module__.endswith(
        "industrial_safety_tabs"
    )
