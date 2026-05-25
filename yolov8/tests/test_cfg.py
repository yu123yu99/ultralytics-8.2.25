import sys
from pathlib import Path
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
try:
    from yolov8.utils.config_manager import ConfigManager
    with open('error.txt', 'w', encoding='utf-8') as f:
        f.write("OK\n")
except Exception as e:
    import traceback
    with open('error.txt', 'w', encoding='utf-8') as f:
        traceback.print_exc(file=f)
