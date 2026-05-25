import os
import sys
import ast
import traceback
import importlib
import pkgutil
from pathlib import Path

# Add project root to path
PROJECT_ROOT = os.getcwd()
sys.path.insert(0, PROJECT_ROOT)


def check_syntax(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            source = f.read()
        ast.parse(source)
        return True, None
    except Exception as e:
        return False, str(e)


def check_import(module_name):
    try:
        importlib.import_module(module_name)
        return True, None
    except Exception as e:
        return False, str(e)


def scan_directory(root_dir):
    print(f"Scanning codebase in: {root_dir}")

    python_files = []
    for r, d, f in os.walk(root_dir):
        for file in f:
            if file.endswith(".py"):
                python_files.append(os.path.join(r, file))

    print(f"Found {len(python_files)} Python files.")

    syntax_errors = []
    import_errors = []

    # 1. Syntax Check
    print("\n--- Phase 1: Syntax Check ---")
    for file_path in python_files:
        success, error = check_syntax(file_path)
        if not success:
            rel_path = os.path.relpath(file_path, PROJECT_ROOT)
            print(f"Syntax Error in {rel_path}: {error}")
            syntax_errors.append((rel_path, error))

    if not syntax_errors:
        print("[PASS] All files passed syntax check.")
    else:
        print(f"FAILED: Found {len(syntax_errors)} syntax errors.")

    # 2. Import Check (Module level)
    # We primarily scan the 'yolov8' package
    print("\n--- Phase 2: Import Check (yolov8 package) ---")

    # Exclude tests and setup files from strict import checks as they might need args
    excludes = ["tests", "setup.py"]

    # Explicitly check root scripts
    root_scripts = [f for f in os.listdir(PROJECT_ROOT) if f.endswith(".py") and f.startswith("yolov8")]

    # Walk yolov8 package
    yolov8_dir = os.path.join(PROJECT_ROOT, "yolov8")
    if os.path.exists(yolov8_dir):
        for r, d, f in os.walk(yolov8_dir):
            if "tests" in r or "__pycache__" in r or "yolocode" in r:
                continue

            for file in f:
                if file.endswith(".py") and file != "__init__.py":
                    # Convert path to module name
                    rel_path = os.path.relpath(os.path.join(r, file), PROJECT_ROOT)
                    module_name = rel_path.replace(os.path.sep, ".")[:-3]

                    # Skip GUI main execution blocks or similar that might run on import
                    # We can't easily skip, but we catch exceptions

                    # Skip PySide6 dependent files if headless? No, we want to know if they fail.
                    # But we wrap in try/except

                    try:
                        # Dry run import
                        importlib.import_module(module_name)
                    except Exception as e:
                        # Filter out expected errors (e.g. missing optional libs like torch/pyside if env is not perfect)
                        # But here we assume environment is mostly good or we want to know what's broken
                        error_msg = str(e)
                        # Ignore "No module named 'ultralytics'" if we know it might be missing,
                        # but user asked to check if it "works", so missing dependency Is an issue.

                        # Special handling for circular imports or invalid logic
                        print(f"Import Error in {rel_path}: {error_msg}")
                        import_errors.append((rel_path, error_msg))

    print("\n--- Analysis Report ---")
    if not syntax_errors and not import_errors:
        print("SUCCESS: Codebase appears structurally sound.")
        sys.exit(0)
    else:
        print(f"ISSUES FOUND: {len(syntax_errors)} syntax errors, {len(import_errors)} import/runtime errors.")
        sys.exit(1)


if __name__ == "__main__":
    scan_directory(PROJECT_ROOT)
