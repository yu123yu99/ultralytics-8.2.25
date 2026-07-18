import os
import sys
from pathlib import Path


def _add_project_root_to_path() -> None:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def main() -> int:
    print("Checking GUI initialization...")
    _add_project_root_to_path()

    try:
        from PySide6.QtWidgets import QApplication

        from yolov8.gui.main_window.window import MainWindow
        from yolov8.gui.utils.font_manager import configure_application_fonts

        app = QApplication.instance() or QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        configure_application_fonts(app)

        print("Creating MainWindow...")
        window = MainWindow()
        app.processEvents()

        required_attrs = (
            "nav_bar",
            "control_bar",
            "video_display",
            "status_bar",
            "main_layout",
        )
        missing_attrs = [name for name in required_attrs if not hasattr(window, name)]
        if missing_attrs:
            missing = ", ".join(missing_attrs)
            raise RuntimeError(f"MainWindow missing public attributes: {missing}")

        print("MainWindow public attribute contract OK.")
        window.close()
        window.deleteLater()
        app.processEvents()
    except Exception as exc:
        print(f"[ERROR] GUI initialization failed: {type(exc).__name__}: {exc}")
        import traceback

        traceback.print_exc()
        return 1

    print("Diagnostic complete.")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    sys.exit(main())
