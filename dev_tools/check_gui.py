import sys
import os
from pathlib import Path

# Add project root to sys.path
project_root = Path(os.getcwd()).resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

print("Checking GUI initialization...")

try:
    from yolov8.gui.controllers.ui_controller import UIController
    print("✓ Successfully imported UIController")
    
    # Mock MainWindow for simple test
    class MockWindow:
        def __init__(self):
            self.video_display = type('obj', (object,), {'toggle_fullscreen': lambda: print("Toggle Fullscreen called")})()

    mw = MockWindow()
    uic = UIController(mw)
    print("✓ Successfully initialized UIController")
    
    print("Checking MainWindow initialization (full)...")
    from yolov8.gui.main_window.window import MainWindow
    from yolov8.utils.common_init import init_common_modules
    from PySide6.QtWidgets import QApplication
    
    app = QApplication.instance() or QApplication(sys.argv)
    config, logger, _ = init_common_modules()
    
    print("Attempting to create MainWindow...")
    window = MainWindow(config=config, logger=logger)
    print("✓ Successfully initialized MainWindow")
    
except Exception as e:
    print(f"\n✗ CRITICAL ERROR during initialization: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("Diagnostic complete.")
