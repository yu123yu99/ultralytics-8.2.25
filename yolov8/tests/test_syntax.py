import ast
import traceback
import sys

files = [
    r"yolov8\core\trainer.py",
    r"yolov8\cli\cli_parser.py",
    r"yolov8\optimization\automl.py",
    r"yolov8\data\loaders.py",
    r"yolov8\data\preprocessor.py",
    r"yolov8\data\dataset_validator.py"
]

has_error = False
for f in files:
    try:
        with open(f, "r", encoding="utf-8") as file:
            content = file.read()
        ast.parse(content, filename=f)
    except Exception as e:
        print(f"Error in {f}:\n{traceback.format_exc()}")
        has_error = True

if not has_error:
    print("All syntax checks passed.")
