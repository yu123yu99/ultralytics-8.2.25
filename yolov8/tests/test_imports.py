import sys
from pathlib import Path
import importlib

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

dialogs_dir = project_root / 'yolov8' / 'gui' / 'dialogs'
failed = []
print("Starting import test...")
for py_file in dialogs_dir.glob('**/*.py'):
    if py_file.name in ('__init__.py', 'base_dialog.py'):
        continue
    mod_name = 'yolov8.gui.dialogs.' + py_file.stem
    if py_file.parent.name == 'train' and py_file.parent.parent.name == 'dialogs':
        mod_name = 'yolov8.gui.dialogs.train.' + py_file.stem
    elif py_file.parent.name == 'panels':
        mod_name = 'yolov8.gui.dialogs.train.panels.' + py_file.stem
    try:
        importlib.import_module(mod_name)
    except Exception as e:
        failed.append((mod_name, type(e).__name__, str(e)))

print(f'共有 {len(failed)} 个文件导入异常')
for m, t, e in failed:
    print(f'  [FAIL] {m} ({t}: {e})')
