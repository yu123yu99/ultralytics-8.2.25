import importlib.util
from pathlib import Path


def test_run_deployment_import_has_no_runtime_side_effects(capsys):
    script = (
        Path(__file__).resolve().parents[2]
        / "yolov8"
        / "deployment"
        / "package"
        / "scripts"
        / "run_deployment.py"
    )
    spec = importlib.util.spec_from_file_location("run_deployment_import_smoke", script)
    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == ""
    assert module.device_info is None
    assert module.YOLO is None
    assert module.cv2 is None
    assert module.np is None

