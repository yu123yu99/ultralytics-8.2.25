import subprocess
import sys
import types

from yolov8.gui import main as gui_main


def test_gui_main_import_does_not_eagerly_load_main_window():
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import yolov8.gui.main; "
                "print('yolov8.gui.main_window.window' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert probe.stdout.strip() == "False"


def test_gui_main_dispatches_runtime_diagnostics_without_loading_window(monkeypatch):
    calls = {}
    diagnostics_module = types.ModuleType(
        "yolov8.utils.system.accelerated_runtime_diagnostics"
    )

    def diagnostics_main(argv):
        calls["argv"] = list(argv)
        return 7

    diagnostics_module.main = diagnostics_main
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.system.accelerated_runtime_diagnostics",
        diagnostics_module,
    )
    monkeypatch.delitem(sys.modules, "yolov8.gui.main_window.window", raising=False)

    result = gui_main._run_runtime_diagnostics_if_requested(
        ["--runtime-diagnostics", "--report", "result.json"]
    )

    assert result == 7
    assert calls["argv"] == ["--report", "result.json"]
    assert "yolov8.gui.main_window.window" not in sys.modules
