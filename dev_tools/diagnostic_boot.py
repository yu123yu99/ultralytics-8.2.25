import sys
import os
import traceback


def diagnostic():
    log_path = os.path.join(os.getcwd(), "BOOT_DIAGNOSTIC.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=== YOLOv8 GUI Boot Diagnostic ===\n")
        f.write(f"CWD: {os.getcwd()}\n")
        f.write(f"Python: {sys.executable}\n")
        f.write(f"Path: {sys.path}\n\n")

        try:
            f.write("Step 1: Importing PySide6...\n")
            from PySide6.QtWidgets import QApplication

            f.write("PySide6 imported successfully.\n\n")

            f.write("Step 2: Importing MainWindow...\n")
            import yolov8.gui.main_window.window as win

            f.write("MainWindow imported successfully.\n\n")

            f.write("Step 3: Attempting Initialization...\n")
            app = QApplication([])
            window = win.MainWindow()
            window.show()
            app.processEvents()
            window.close()
            f.write("MainWindow initialized successfully.\n")

        except Exception:
            f.write("FAILED with Traceback:\n")
            f.write(traceback.format_exc())
            print("DIAGNOSTIC_FAILED")
            sys.exit(1)

    print("DIAGNOSTIC_SUCCESS")


if __name__ == "__main__":
    diagnostic()
