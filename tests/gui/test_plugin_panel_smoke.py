from PySide6.QtWidgets import QCheckBox, QLabel

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets.plugin_panel import PluginPanel


def test_plugin_panel_uses_global_theme_roles(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    panel = None
    try:
        panel = PluginPanel()
        qtbot.addWidget(panel)
        panel.resize(520, 620)
        panel.show()
        qapp.processEvents()

        assert panel.objectName() == "PluginPanel"
        assert panel._tts_cb.objectName() == "PluginToggle"
        assert panel._gest_cb.objectName() == "PluginToggle"
        assert panel._tts_rate_lbl.objectName() == "ParamValue"
        assert panel._tts_vol_lbl.objectName() == "ParamValue"
        assert panel._gest_sens_lbl.objectName() == "ParamValue"
        assert len(panel.findChildren(QLabel, "SecondaryText")) >= 5
        assert panel.findChild(QLabel, "MutedText") is not None

        for widget in [
            *panel.findChildren(QLabel),
            *panel.findChildren(QCheckBox),
        ]:
            assert widget.styleSheet() == ""
    finally:
        if panel is not None:
            panel.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_stylesheet)
