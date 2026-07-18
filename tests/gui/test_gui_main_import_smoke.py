import subprocess
import sys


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
