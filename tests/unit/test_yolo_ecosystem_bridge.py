import ast
import json
import zipfile
import pytest

from yolov8.adapters.yolo_ecosystem_bridge import (
    _normalize_external_training_outputs,
    _resolve_yolox_variant,
    build_ecosystem_bridge_reason,
    build_ecosystem_predict_reason,
    build_ecosystem_train_command,
    build_ecosystem_val_command,
    create_ecosystem_predict_adapter,
    ecosystem_bridge_ready,
    ecosystem_export_bridge_ready,
    ecosystem_predict_bridge_ready,
    ecosystem_track_bridge_ready,
    run_ecosystem_export,
    run_ecosystem_prediction,
    run_ecosystem_validation,
)
from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
import yolov8.adapters.yolo_ecosystem_bridge as bridge_module
import yolov8.adapters.yolo_ecosystem_bridge_export as export_module
import yolov8.adapters.yolo_ecosystem_bridge_predict as predict_module
from pathlib import Path
from PIL import Image


@pytest.mark.parametrize("module", [bridge_module, export_module, predict_module])
def test_ecosystem_bridge_modules_have_no_shadowed_top_level_definitions(module):
    source_path = Path(module.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    seen: dict[str, list[int]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            seen.setdefault(node.name, []).append(node.lineno)
    duplicated = {name: lines for name, lines in seen.items() if len(lines) > 1}
    assert duplicated == {}


def _runtime(tmp_path):
    runtime_dir = tmp_path / "yolor"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "detect.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolor_csp.cfg").write_text("# cfg\n", encoding="utf-8")
    (runtime_dir / "data" / "hyp.scratch.640.yaml").write_text("lr0: 0.01\n", encoding="utf-8")
    return EcosystemRuntimeInfo(
        family="yolor",
        display_name="YOLOR",
        root_dir=str(runtime_dir),
        train_entry=str(runtime_dir / "train.py"),
        val_entry=str(runtime_dir / "test.py"),
        available=True,
    )


def _darknet_runtime(tmp_path, family="yolov4"):
    runtime_dir = tmp_path / family
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "darknet.exe").write_text("binary\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")
    cfg_name = "yolov4.cfg" if family == "yolov4" else "yolov3.cfg"
    (runtime_dir / "cfg" / cfg_name).write_text(
        "\n".join(
            [
                "[net]",
                "batch=64",
                "subdivisions=16",
                "width=416",
                "height=416",
                "max_batches=500200",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return EcosystemRuntimeInfo(
        family=family,
        display_name="YOLOv4/Darknet" if family == "yolov4" else "YOLOv3/Darknet",
        root_dir=str(runtime_dir),
        train_entry=str(runtime_dir / "darknet.exe"),
        val_entry=str(runtime_dir / "darknet.exe"),
        available=True,
    )


def _darknet_dataset(tmp_path):
    dataset_root = tmp_path / "dataset"
    train_dir = dataset_root / "images" / "train"
    val_dir = dataset_root / "images" / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    (train_dir / "a.jpg").write_bytes(b"jpg")
    (val_dir / "b.jpg").write_bytes(b"jpg")
    data_yaml = dataset_root / "demo.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {dataset_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: person",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yaml


def _yolox_runtime(tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export onnx')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")
    return EcosystemRuntimeInfo(
        family="yolox",
        display_name="YOLOX",
        root_dir=str(runtime_dir),
        train_entry=str(runtime_dir / "tools" / "train.py"),
        val_entry=str(runtime_dir / "tools" / "eval.py"),
        available=True,
    )


def _ppyoloe_runtime(tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )
    return EcosystemRuntimeInfo(
        family="ppyoloe",
        display_name="PP-YOLOE",
        root_dir=str(runtime_dir),
        train_entry=str(runtime_dir / "tools" / "train.py"),
        val_entry=str(runtime_dir / "tools" / "eval.py"),
        available=True,
    )


def _yolo_nas_runtime(tmp_path, python_executable=""):
    runtime_dir = tmp_path / "yolo_nas"
    runtime_dir.mkdir(parents=True)
    return EcosystemRuntimeInfo(
        family="yolo_nas",
        display_name="YOLO-NAS",
        root_dir=str(runtime_dir),
        train_entry="super_gradients.train_from_recipe",
        val_entry="super_gradients.evaluate_checkpoint",
        python_executable=str(python_executable),
        available=True,
    )


def _yolox_dataset(tmp_path):
    dataset_root = tmp_path / "yolox_dataset"
    train_dir = dataset_root / "images" / "train"
    val_dir = dataset_root / "images" / "val"
    label_train = dataset_root / "labels" / "train"
    label_val = dataset_root / "labels" / "val"
    for directory in (train_dir, val_dir, label_train, label_val):
        directory.mkdir(parents=True)

    Image.new("RGB", (32, 24), color=(255, 0, 0)).save(train_dir / "a.jpg")
    Image.new("RGB", (40, 30), color=(0, 255, 0)).save(val_dir / "b.jpg")
    (label_train / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (label_val / "b.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    data_yaml = dataset_root / "demo.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {dataset_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: object",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yaml


def test_ecosystem_bridge_ready_only_enables_supported_detect_runtime(tmp_path):
    runtime = _runtime(tmp_path)

    assert ecosystem_bridge_ready("yolor", task_type="detect", runtime=runtime) is True
    assert ecosystem_bridge_ready("yolor", task_type="segment", runtime=runtime) is False
    assert ecosystem_bridge_ready("yolox", task_type="detect", runtime=runtime) is False


def test_ecosystem_bridge_ready_enables_darknet_detect_runtime(tmp_path):
    runtime = _darknet_runtime(tmp_path, family="yolov4")

    assert ecosystem_bridge_ready(
        "yolov4",
        task_type="detect",
        runtime=runtime,
        model_path="weights/yolov4.weights",
    ) is True
    assert ecosystem_bridge_ready(
        "yolov4",
        task_type="segment",
        runtime=runtime,
        model_path="weights/yolov4.weights",
    ) is False


def test_ecosystem_bridge_ready_enables_yolox_detect_runtime(tmp_path):
    runtime = _yolox_runtime(tmp_path)

    assert ecosystem_bridge_ready(
        "yolox",
        task_type="detect",
        runtime=runtime,
        model_path="weights/yolox_s.pth",
    ) is True
    assert ecosystem_bridge_ready(
        "yolox",
        task_type="segment",
        runtime=runtime,
        model_path="weights/yolox_s.pth",
    ) is False


def test_ecosystem_bridge_ready_enables_ppyoloe_detect_runtime(tmp_path):
    runtime = _ppyoloe_runtime(tmp_path)

    assert ecosystem_bridge_ready(
        "ppyoloe",
        task_type="detect",
        runtime=runtime,
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    ) is True
    assert ecosystem_bridge_ready(
        "ppyoloe",
        task_type="segment",
        runtime=runtime,
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    ) is False


def test_ecosystem_bridge_ready_enables_yolo_nas_detect_runtime(tmp_path):
    runtime = _yolo_nas_runtime(tmp_path)

    assert ecosystem_bridge_ready(
        "yolo_nas",
        task_type="detect",
        runtime=runtime,
        model_path="weights/yolo_nas_s_coco.pth",
    ) is True
    assert ecosystem_bridge_ready(
        "yolo_nas",
        task_type="segment",
        runtime=runtime,
        model_path="weights/yolo_nas_s_coco.pth",
    ) is False


def test_ecosystem_predict_bridge_ready_for_supported_external_families(tmp_path):
    yolor_runtime = _runtime(tmp_path)
    darknet_runtime = _darknet_runtime(tmp_path, family="yolov4")
    yolox_runtime = _yolox_runtime(tmp_path)
    ppyoloe_runtime = _ppyoloe_runtime(tmp_path)
    yolo_nas_runtime = _yolo_nas_runtime(tmp_path)

    assert ecosystem_predict_bridge_ready(
        "yolor",
        task_type="detect",
        runtime=yolor_runtime,
        model_path="weights/yolor_csp.pt",
    ) is True
    assert ecosystem_predict_bridge_ready(
        "yolov4",
        task_type="detect",
        runtime=darknet_runtime,
        model_path="weights/yolov4.weights",
    ) is True
    assert ecosystem_predict_bridge_ready(
        "yolox",
        task_type="detect",
        runtime=yolox_runtime,
        model_path="weights/yolox_s.pth",
    ) is True
    assert ecosystem_predict_bridge_ready(
        "ppyoloe",
        task_type="detect",
        runtime=ppyoloe_runtime,
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    ) is True
    assert ecosystem_predict_bridge_ready(
        "yolo_nas",
        task_type="detect",
        runtime=yolo_nas_runtime,
        model_path="weights/yolo_nas_s_coco.pth",
    ) is True


def test_build_ecosystem_predict_reason_reports_predict_bridge_gap(tmp_path):
    runtime = _ppyoloe_runtime(tmp_path)
    Path(runtime.root_dir, "tools", "infer.py").unlink()

    reason = build_ecosystem_predict_reason(
        runtime,
        task_type="detect",
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    )

    assert "统一推理桥" in reason


def test_ecosystem_track_bridge_ready_follows_predict_bridge(tmp_path):
    runtime = _ppyoloe_runtime(tmp_path)

    assert ecosystem_track_bridge_ready(
        "ppyoloe",
        task_type="detect",
        runtime=runtime,
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    ) is True


def test_ecosystem_export_bridge_ready_for_supported_external_families(tmp_path):
    yolor_runtime = _runtime(tmp_path)
    (Path(yolor_runtime.root_dir) / "models").mkdir(parents=True, exist_ok=True)
    (Path(yolor_runtime.root_dir) / "models" / "export.py").write_text("print('export')\n", encoding="utf-8")
    yolox_runtime = _yolox_runtime(tmp_path)
    ppyoloe_runtime = _ppyoloe_runtime(tmp_path)
    yolo_nas_runtime = _yolo_nas_runtime(tmp_path)

    assert ecosystem_export_bridge_ready(
        "yolor",
        task_type="detect",
        runtime=yolor_runtime,
        model_path="weights/yolor_csp.pt",
        export_format="onnx",
    ) is True
    assert ecosystem_export_bridge_ready(
        "yolox",
        task_type="detect",
        runtime=yolox_runtime,
        model_path="weights/yolox_s.pth",
        export_format="onnx",
    ) is True
    assert ecosystem_export_bridge_ready(
        "yolo_nas",
        task_type="detect",
        runtime=yolo_nas_runtime,
        model_path="weights/yolo_nas_s_coco.pth",
        export_format="onnx",
    ) is True
    original_probe = bridge_module._probe_paddle2onnx_runtime
    try:
        bridge_module._probe_paddle2onnx_runtime = lambda *_args, **_kwargs: (True, "")
        assert ecosystem_export_bridge_ready(
            "ppyoloe",
            task_type="detect",
            runtime=ppyoloe_runtime,
            model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
            export_format="onnx",
        ) is True
    finally:
        bridge_module._probe_paddle2onnx_runtime = original_probe


def test_run_ecosystem_export_supports_ppyoloe_onnx(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    output_path = tmp_path / "runs" / "export" / "ppyoloe_export" / "ppyoloe_plus_crn_s_80e_coco.onnx"
    monkeypatch.setattr(bridge_module, "_probe_paddle2onnx_runtime", lambda *_args, **_kwargs: (True, ""))

    def _fake_subprocess(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"onnx")
        return "export ok"

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", _fake_subprocess)

    result = run_ecosystem_export(
        runtime,
        weights="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
        export_format="onnx",
        imgsz=640,
        half=False,
        device="cpu",
        run_name="ppyoloe_export",
        project_dir=str(tmp_path / "runs" / "export"),
    )

    assert result.output_path.endswith(".onnx")
    assert Path(result.output_path).exists()
    assert "ppyoloe_export.py" in " ".join(result.command)
    runner_source = Path(result.command[-1]).read_text(encoding="utf-8")
    assert "FLAGS_enable_pir_api" in runner_source
    assert "_legacy_safe_sigmoid" in runner_source
    assert "_OnnxExportWrapper" in runner_source
    assert "InputSpec([1, 2], 'float32', 'scale_factor')" in runner_source
    assert "InputSpec([1, 2], 'float32', 'im_shape')" not in runner_source


def test_run_ecosystem_export_yolo_nas_uses_runtime_python(tmp_path, monkeypatch):
    python_executable = tmp_path / "yolonas_env" / "python.exe"
    runtime = _yolo_nas_runtime(tmp_path, python_executable=python_executable)
    monkeypatch.setattr(
        bridge_module,
        "_run_streaming_subprocess",
        lambda *args, **kwargs: "export ok",
    )

    result = run_ecosystem_export(
        runtime,
        weights="weights/yolo_nas_s_coco.pth",
        export_format="onnx",
        imgsz=640,
        half=False,
        device="cpu",
        run_name="yolo_nas_export",
        project_dir=str(tmp_path / "runs" / "export"),
    )

    assert result.command[0] == str(python_executable)
    assert Path(result.command[1]).name == "yolo_nas_s_coco_onnx_export.py"


def test_ecosystem_export_bridge_ready_enables_darknet_native_bundle(tmp_path):
    runtime = _darknet_runtime(tmp_path, family="yolov4")

    assert (
        ecosystem_export_bridge_ready(
            "yolov4",
            task_type="detect",
            runtime=runtime,
            model_path="weights/yolov4.weights",
            export_format="native_bundle",
        )
        is True
    )


def test_run_ecosystem_export_supports_darknet_native_bundle(tmp_path):
    runtime = _darknet_runtime(tmp_path, family="yolov4")
    weights_path = tmp_path / "weights" / "yolov4.weights"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(b"darknet")

    result = run_ecosystem_export(
        runtime,
        weights=str(weights_path),
        export_format="native_bundle",
        imgsz=640,
        half=False,
        device="cpu",
        run_name="yolov4_native_bundle",
        project_dir=str(tmp_path / "runs" / "export"),
    )

    bundle_path = Path(result.output_path)
    assert bundle_path.suffix == ".zip"
    assert bundle_path.exists()
    assert result.command[0] == "internal-native-bundle"
    with zipfile.ZipFile(bundle_path) as bundle:
        names = set(bundle.namelist())
    assert "weights/yolov4.weights" in names
    assert "cfg/yolov4.cfg" in names
    assert "bundle_manifest.json" in names


def test_ecosystem_export_bridge_ready_disables_ppyoloe_when_paddle2onnx_broken(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    monkeypatch.setattr(
        bridge_module,
        "_probe_paddle2onnx_runtime",
        lambda *_args, **_kwargs: (False, "当前环境中的 paddle2onnx 动态库不可用"),
    )

    assert (
        ecosystem_export_bridge_ready(
            "ppyoloe",
            task_type="detect",
            runtime=runtime,
            model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
            export_format="onnx",
        )
        is False
    )
    assert "paddle2onnx" in bridge_module.build_ecosystem_export_reason(
        runtime,
        task_type="detect",
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
        export_format="onnx",
    )


def test_ecosystem_export_bridge_ready_enables_ppyoloe_native_bundle_without_paddle2onnx(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    monkeypatch.setattr(
        bridge_module,
        "_probe_paddle2onnx_runtime",
        lambda *_args, **_kwargs: (False, "paddle2onnx unavailable"),
    )

    assert (
        ecosystem_export_bridge_ready(
            "ppyoloe",
            task_type="detect",
            runtime=runtime,
            model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
            export_format="native_bundle",
        )
        is True
    )


def test_run_ecosystem_export_supports_ppyoloe_native_bundle(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    weights_path = tmp_path / "weights" / "ppyoloe_plus_crn_s_80e_coco.pdparams"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(b"pdparams")
    monkeypatch.setattr(
        bridge_module,
        "_probe_paddle2onnx_runtime",
        lambda *_args, **_kwargs: (False, "paddle2onnx unavailable"),
    )

    result = run_ecosystem_export(
        runtime,
        weights=str(weights_path),
        export_format="native_bundle",
        imgsz=640,
        half=False,
        device="cpu",
        run_name="ppyoloe_native_bundle",
        project_dir=str(tmp_path / "runs" / "export"),
    )

    bundle_path = Path(result.output_path)
    assert bundle_path.suffix == ".zip"
    assert bundle_path.exists()
    with zipfile.ZipFile(bundle_path) as bundle:
        names = set(bundle.namelist())
        manifest = json.loads(bundle.read("bundle_manifest.json").decode("utf-8"))
    assert "weights/ppyoloe_plus_crn_s_80e_coco.pdparams" in names
    assert "configs/ppyoloe_plus_crn_s_80e_coco.yml" in names
    assert "bundle_manifest.json" in names
    assert manifest["bundle_type"] == "native_bundle"
    assert manifest["family"] == "ppyoloe"
    assert manifest["export_format"] == "native_bundle"
    assert manifest["task_type"] == "detect"
    assert manifest["weights_name"] == "ppyoloe_plus_crn_s_80e_coco.pdparams"
    categories = {item["category"] for item in manifest["artifacts"]}
    assert {"weights", "configs", "runtime"} <= categories


def test_ecosystem_export_bridge_ready_uses_ppyoloe_export_python(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    export_python = tmp_path / "ppyoloe_export_env" / "python.exe"
    export_python.parent.mkdir(parents=True)
    export_python.write_text("", encoding="utf-8")
    runtime = EcosystemRuntimeInfo(
        family=runtime.family,
        display_name=runtime.display_name,
        root_dir=runtime.root_dir,
        train_entry=runtime.train_entry,
        val_entry=runtime.val_entry,
        export_python=str(export_python),
        available=True,
    )
    observed: dict[str, str | None] = {}

    def _fake_probe(python_executable=None):
        observed["python"] = python_executable
        return True, ""

    monkeypatch.setattr(bridge_module, "_probe_paddle2onnx_runtime", _fake_probe)

    assert (
        ecosystem_export_bridge_ready(
            "ppyoloe",
            task_type="detect",
            runtime=runtime,
            model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
            export_format="onnx",
        )
        is True
    )
    assert observed["python"] == str(export_python.resolve())


def test_preferred_ecosystem_export_format_prefers_ppyoloe_native_bundle_on_windows(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    monkeypatch.setattr(bridge_module.sys, "platform", "win32")
    monkeypatch.setattr(
        bridge_module,
        "ecosystem_export_bridge_ready",
        lambda family, **kwargs: kwargs.get("export_format") in {"native_bundle", "onnx"},
    )

    preferred = bridge_module.preferred_ecosystem_export_format(
        "ppyoloe",
        task_type="detect",
        runtime=runtime,
        model_path="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
    )

    assert preferred == "native_bundle"


def test_build_ecosystem_bridge_reason_reports_future_families(tmp_path):
    runtime = EcosystemRuntimeInfo(
        family="yolox",
        display_name="YOLOX",
        root_dir=str(tmp_path / "yolox"),
        train_entry="train.py",
        val_entry="eval.py",
        available=True,
    )

    reason = build_ecosystem_bridge_reason(runtime, task_type="detect")

    assert "YOLOX" in reason


def test_build_ecosystem_train_and_val_commands_for_yolor(tmp_path):
    runtime = _runtime(tmp_path)

    train_command, train_save_dir = build_ecosystem_train_command(
        runtime,
        weights="weights/yolor_csp.pt",
        data="datasets/demo.yaml",
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        run_name="demo_train",
        workers=0,
    )
    val_command, val_save_dir = build_ecosystem_val_command(
        runtime,
        weights="weights/yolor_csp.pt",
        data="datasets/demo.yaml",
        imgsz=640,
        batch=2,
        device="cpu",
        run_name="demo_val",
    )

    assert "--cfg" in train_command
    assert "--hyp" in train_command
    assert "--data" in val_command
    assert "demo_train" in train_save_dir
    assert "demo_val" in val_save_dir


def test_build_ecosystem_train_and_val_commands_for_darknet(tmp_path):
    runtime = _darknet_runtime(tmp_path, family="yolov4")
    data_yaml = _darknet_dataset(tmp_path)

    train_command, train_save_dir = build_ecosystem_train_command(
        runtime,
        weights="weights/yolov4.weights",
        data=str(data_yaml),
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        run_name="darknet_train",
    )
    val_command, val_save_dir = build_ecosystem_val_command(
        runtime,
        weights="weights/yolov4.weights",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="cpu",
        run_name="darknet_val",
    )

    assert "detector" in train_command
    assert "train" in train_command
    assert "-map" in train_command
    assert "map" in val_command
    assert Path(train_command[3]).exists()
    assert Path(train_command[3]).read_text(encoding="utf-8").count("classes = 1") == 1
    train_cfg = Path(train_command[4])
    assert train_cfg.exists()
    train_cfg_text = train_cfg.read_text(encoding="utf-8")
    assert "batch=8" in train_cfg_text
    assert "subdivisions=8" in train_cfg_text
    assert "max_batches=1" in train_cfg_text
    assert "darknet_train" in train_save_dir
    assert "darknet_val" in val_save_dir


def test_build_ecosystem_darknet_commands_force_cpu_for_no_gpu_binary(tmp_path):
    runtime = _darknet_runtime(tmp_path, family="yolov3")
    runtime = EcosystemRuntimeInfo(
        family=runtime.family,
        display_name=runtime.display_name,
        root_dir=runtime.root_dir,
        train_entry=str(Path(runtime.root_dir) / "darknet_no_gpu.exe"),
        val_entry=str(Path(runtime.root_dir) / "darknet_no_gpu.exe"),
        available=True,
    )
    Path(runtime.train_entry).write_text("binary\n", encoding="utf-8")
    data_yaml = _darknet_dataset(tmp_path)

    train_command, _ = build_ecosystem_train_command(
        runtime,
        weights="weights/yolov3-tiny.weights",
        data=str(data_yaml),
        imgsz=416,
        epochs=1,
        batch=1,
        device="0",
        run_name="darknet_train_gpu_request",
    )
    val_command, _ = build_ecosystem_val_command(
        runtime,
        weights="weights/yolov3-tiny.weights",
        data=str(data_yaml),
        imgsz=416,
        batch=1,
        device="0",
        run_name="darknet_val_gpu_request",
    )

    assert train_command[-2:] == ["-gpus", "-1"]
    assert val_command[-2:] == ["-gpus", "-1"]


def test_build_ecosystem_train_and_val_commands_for_yolox(tmp_path):
    runtime = _yolox_runtime(tmp_path)
    data_yaml = _yolox_dataset(tmp_path)

    train_command, train_save_dir = build_ecosystem_train_command(
        runtime,
        weights="weights/yolox_s.pth",
        data=str(data_yaml),
        imgsz=640,
        epochs=1,
        batch=2,
        device="0",
        run_name="yolox_train",
        workers=0,
    )
    val_command, val_save_dir = build_ecosystem_val_command(
        runtime,
        weights="weights/yolox_s.pth",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="0",
        run_name="yolox_val",
    )

    assert "-f" in train_command
    assert "-d" in train_command
    assert "-c" in train_command
    assert Path(train_command[train_command.index("-f") + 1]).exists()
    assert "train_ann = 'instances_train2017.json'" in Path(train_command[train_command.index("-f") + 1]).read_text(encoding="utf-8")
    assert "yolox_train" in train_save_dir
    assert "yolox_val" in val_save_dir


def test_resolve_yolox_variant_reads_sidecar_metadata(tmp_path):
    weights = tmp_path / "best.pth"
    weights.write_text("fake", encoding="utf-8")
    (tmp_path / "best.pth.bridge.json").write_text(
        json.dumps({"family": "yolox", "variant": "yolox_tiny"}),
        encoding="utf-8",
    )

    assert _resolve_yolox_variant(str(weights)) == "yolox_tiny"


def test_build_ecosystem_train_and_val_commands_for_ppyoloe(tmp_path):
    runtime = _ppyoloe_runtime(tmp_path)
    data_yaml = _yolox_dataset(tmp_path)

    train_command, train_save_dir = build_ecosystem_train_command(
        runtime,
        weights="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
        data=str(data_yaml),
        imgsz=320,
        epochs=1,
        batch=1,
        device="cpu",
        run_name="ppyoloe_train",
    )
    val_command, val_save_dir = build_ecosystem_val_command(
        runtime,
        weights="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
        data=str(data_yaml),
        imgsz=320,
        batch=1,
        device="cpu",
        run_name="ppyoloe_val",
    )

    assert train_command[:3] == [bridge_module.sys.executable, runtime.train_entry, "-c"]
    assert val_command[:3] == [bridge_module.sys.executable, runtime.val_entry, "-c"]
    train_config = Path(train_command[3])
    val_config = Path(val_command[3])
    assert train_config.exists()
    assert val_config.exists()
    assert "use_gpu: false" in train_config.read_text(encoding="utf-8")
    assert any(item.startswith("weights=") for item in val_command)
    assert "ppyoloe_train" in train_save_dir
    assert "ppyoloe_val" in val_save_dir


def test_build_ecosystem_train_and_val_commands_for_yolo_nas(tmp_path):
    python_executable = tmp_path / "yolonas_env" / "python.exe"
    runtime = _yolo_nas_runtime(tmp_path, python_executable=python_executable)
    data_yaml = _yolox_dataset(tmp_path)

    train_command, train_save_dir = build_ecosystem_train_command(
        runtime,
        weights="weights/yolo_nas_s_coco.pth",
        data=str(data_yaml),
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        run_name="yolo_nas_train",
        workers=0,
    )
    val_command, val_save_dir = build_ecosystem_val_command(
        runtime,
        weights="weights/yolo_nas_s_coco.pth",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="cpu",
        run_name="yolo_nas_val",
    )

    assert train_command[0] == str(python_executable)
    assert val_command[0] == str(python_executable)
    train_script = Path(train_command[1])
    val_script = Path(val_command[1])
    assert train_script.exists()
    assert val_script.exists()
    train_text = train_script.read_text(encoding="utf-8")
    assert "super_gradients" in train_text
    assert "COCO_DETECTION_YOLO_FORMAT_TRAIN" in train_text
    assert "Trainer(" in train_text
    assert "'resume': False" in train_text
    assert "training_params['valid_metrics_list'] = metrics" in train_text
    assert "training_params['metric_to_watch'] = 'mAP@0.50:0.95'" in train_text
    assert "yolo_nas_train" in train_save_dir
    assert "yolo_nas_val" in val_save_dir


def test_yolo_nas_predict_runner_uses_runtime_python(tmp_path):
    python_executable = tmp_path / "yolonas_env" / "python.exe"
    runtime = _yolo_nas_runtime(tmp_path, python_executable=python_executable)
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (24, 24), color=(255, 255, 255)).save(image_path)

    command, output_json = predict_module._write_yolo_nas_predict_runner(
        runtime=runtime,
        weights="weights/yolo_nas_s_coco.pth",
        image_path=str(image_path),
        conf=0.25,
        iou=0.45,
        device="cpu",
        project_dir=str(tmp_path / "runs" / "predict"),
        run_name="yolo_nas_predict",
    )

    assert command[0] == str(python_executable)
    assert Path(command[1]).name == "frame_yolo_nas_predict.py"
    assert Path(output_json).name == "frame.predictions.json"


def test_run_ecosystem_validation_parses_yolor_metrics(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        if on_line is not None:
            on_line("all 10 20 0.81 0.73 0.66 0.55")
        return "all 10 20 0.81 0.73 0.66 0.55"

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_validation(
        runtime,
        weights="weights/yolor_csp.pt",
        data="datasets/demo.yaml",
        imgsz=640,
        batch=2,
        device="cpu",
    )

    assert result.metrics["Precision"] == 0.81
    assert result.metrics["Recall"] == 0.73
    assert result.metrics["mAP50"] == 0.66
    assert result.metrics["mAP50-95"] == 0.55


def test_run_ecosystem_validation_parses_darknet_metrics(tmp_path, monkeypatch):
    runtime = _darknet_runtime(tmp_path, family="yolov4")
    data_yaml = _darknet_dataset(tmp_path)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        lines = [
            "precision = 0.81, recall = 0.73, F1-score = 0.77",
            "mean average precision (mAP@0.50) = 74.53 %",
        ]
        if on_line is not None:
            for line in lines:
                on_line(line)
        return "\n".join(lines)

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_validation(
        runtime,
        weights="weights/yolov4.weights",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="cpu",
    )

    assert result.metrics["Precision"] == 0.81
    assert result.metrics["Recall"] == 0.73
    assert result.metrics["mAP50"] == 0.7453
    assert result.metrics["mAP50-95"] == 0.0


def test_run_ecosystem_validation_parses_yolox_metrics(tmp_path, monkeypatch):
    runtime = _yolox_runtime(tmp_path)
    data_yaml = _yolox_dataset(tmp_path)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        lines = [
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.412",
            "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.673",
            "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.581",
        ]
        if on_line is not None:
            for line in lines:
                on_line(line)
        return "\n".join(lines)

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_validation(
        runtime,
        weights="weights/yolox_s.pth",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="0",
    )

    assert result.metrics["mAP50"] == 0.673
    assert result.metrics["mAP50-95"] == 0.412
    assert result.metrics["Recall"] == 0.581


def test_run_ecosystem_validation_parses_ppyoloe_metrics(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    data_yaml = _yolox_dataset(tmp_path)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        assert "-c" in command
        config_file = Path(command[command.index("-c") + 1])
        assert config_file.exists()
        assert "TrainDataset:" in config_file.read_text(encoding="utf-8")
        lines = [
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.451",
            "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.702",
            "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.612",
        ]
        if on_line is not None:
            for line in lines:
                on_line(line)
        return "\n".join(lines)

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_validation(
        runtime,
        weights="weights/ppyoloe_plus_crn_s_80e_coco.pdparams",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="cpu",
    )

    assert result.metrics["mAP50"] == 0.702
    assert result.metrics["mAP50-95"] == 0.451
    assert result.metrics["Recall"] == 0.612


def test_run_ecosystem_validation_parses_yolo_nas_metrics(tmp_path, monkeypatch):
    runtime = _yolo_nas_runtime(tmp_path)
    data_yaml = _yolox_dataset(tmp_path)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        lines = [
            "Precision=0.8210",
            "Recall=0.7330",
            "mAP50=0.6840",
            "mAP50-95=0.4720",
        ]
        if on_line is not None:
            for line in lines:
                on_line(line)
        return "\n".join(lines)

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_validation(
        runtime,
        weights="weights/yolo_nas_s_coco.pth",
        data=str(data_yaml),
        imgsz=640,
        batch=2,
        device="cpu",
    )

    assert result.metrics["Precision"] == 0.821
    assert result.metrics["Recall"] == 0.733
    assert result.metrics["mAP50"] == 0.684
    assert result.metrics["mAP50-95"] == 0.472


def test_run_ecosystem_prediction_supports_list_sources(tmp_path, monkeypatch):
    runtime = _yolo_nas_runtime(tmp_path)
    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.jpg"
    Image.new("RGB", (24, 24), color=(255, 0, 0)).save(image_a)
    Image.new("RGB", (24, 24), color=(0, 255, 0)).save(image_b)

    def fake_writer(**kwargs):
        output_json = Path(kwargs["project_dir"]) / kwargs["run_name"] / "predictions.json"
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "predictions": [
                {
                    "image_path": str(Path(kwargs["image_path"]).resolve()),
                    "width": 24,
                    "height": 24,
                    "names": {"0": "object"},
                    "detections": [
                        {
                            "class_id": 0,
                            "class_name": "object",
                            "confidence": 0.88,
                            "bbox": [1.0, 2.0, 10.0, 12.0],
                        }
                    ],
                }
            ]
        }
        output_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return [bridge_module.sys.executable, "-c", "print('ok')"], str(output_json)

    monkeypatch.setattr(bridge_module, "_write_yolo_nas_predict_runner", fake_writer)
    monkeypatch.setattr(
        bridge_module,
        "_run_streaming_subprocess",
        lambda *args, **kwargs: "ok",
    )

    result = run_ecosystem_prediction(
        runtime,
        weights="weights/yolo_nas_s_coco.pth",
        source=[str(image_a), str(image_b)],
        imgsz=640,
        conf=0.25,
        iou=0.45,
        device="cpu",
    )

    assert len(result.results) == 2
    assert result.results[0].boxes[0].conf.tolist() == pytest.approx([0.88], abs=1e-6)


def test_run_ecosystem_prediction_ppyoloe_uses_predict_config_without_dataset(tmp_path, monkeypatch):
    runtime = _ppyoloe_runtime(tmp_path)
    weights = tmp_path / "ppyoloe_plus_crn_s_80e_coco.pdparams"
    weights.write_text("weights\n", encoding="utf-8")
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (32, 24), color=(255, 255, 255)).save(image)

    def fake_run_stream(command, *, cwd, on_line=None, stop_check=None, env_overrides=None):
        script_path = Path(command[1])
        script_text = script_path.read_text(encoding="utf-8")
        payload_line = next(line for line in script_text.splitlines() if line.startswith("PAYLOAD = "))
        payload = ast.literal_eval(payload_line.split("=", 1)[1].strip())
        config_text = Path(payload["config"]).read_text(encoding="utf-8")
        assert "ppyoloe_predict_runtime.yml" in payload["config"]
        assert "TrainDataset" not in config_text
        assert "EvalDataset" not in config_text
        Path(payload["output_json"]).write_text(
            json.dumps(
                {
                    "predictions": [
                        {
                            "image_path": str(image.resolve()),
                            "width": 32,
                            "height": 24,
                            "names": {"0": "object"},
                            "detections": [],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return "ok"

    monkeypatch.setattr(bridge_module, "_run_streaming_subprocess", fake_run_stream)

    result = run_ecosystem_prediction(
        runtime,
        weights=str(weights),
        source=str(image),
        imgsz=640,
        conf=0.25,
        iou=0.45,
        device="cpu",
    )

    assert len(result.results) == 1


def test_create_ecosystem_predict_adapter_returns_prediction_results(tmp_path, monkeypatch):
    runtime = _yolox_runtime(tmp_path)
    adapter = create_ecosystem_predict_adapter(runtime, "weights/yolox_s.pth")
    fake_result = bridge_module.EcosystemPredictResult(
        results=["demo"],
        stdout="ok",
        command=["python"],
    )
    monkeypatch.setattr(bridge_module, "run_ecosystem_prediction", lambda *args, **kwargs: fake_result)

    assert adapter.predict(str(tmp_path / "demo.jpg")) == ["demo"]


def test_create_ecosystem_predict_adapter_track_assigns_stable_ids(tmp_path, monkeypatch):
    runtime = _yolox_runtime(tmp_path)
    adapter = create_ecosystem_predict_adapter(runtime, "weights/yolox_s.pth")
    result = bridge_module._BridgePredictFrameResult(
        {
            "image_path": "demo.jpg",
            "width": 320,
            "height": 320,
            "names": {"0": "object"},
            "detections": [
                {
                    "bbox": [10, 20, 40, 60],
                    "confidence": 0.9,
                    "class_id": 0,
                }
            ],
        }
    )
    fake_result = bridge_module.EcosystemPredictResult(
        results=[result],
        stdout="",
        command=["python"],
    )
    monkeypatch.setattr(bridge_module, "run_ecosystem_prediction", lambda *args, **kwargs: fake_result)

    tracked_once = adapter.track(str(tmp_path / "demo.jpg"))
    tracked_twice = adapter.track(str(tmp_path / "demo.jpg"))

    assert tracked_once[0].boxes.id.tolist() == [1]
    assert tracked_twice[0].boxes.id.tolist() == [1]


def test_ecosystem_adapter_rejects_failed_temporary_frame_write(monkeypatch):
    import cv2
    import numpy as np

    from yolov8.adapters.yolo_ecosystem_bridge_adapter import (
        EcosystemPredictAdapterBase,
    )

    adapter = EcosystemPredictAdapterBase(
        runtime=object(),
        weights="weights/model.pt",
        predict_runner=lambda: None,
        export_runner=lambda: None,
    )
    monkeypatch.setattr(cv2, "imwrite", lambda *_args, **_kwargs: False)

    with pytest.raises(OSError, match="Failed to write temporary prediction frame"):
        adapter._coerce_source_to_predictable_input(
            np.zeros((8, 8, 3), dtype=np.uint8)
        )


def test_normalize_external_training_outputs_for_yolo_nas_writes_variant_metadata(tmp_path):
    save_dir = tmp_path / "yolo_nas_train"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "yolo_nas_s_train_runtime.py").write_text("# runtime\n", encoding="utf-8")
    (save_dir / "ckpt_best.pth").write_text("best", encoding="utf-8")
    (save_dir / "ckpt_latest.pth").write_text("last", encoding="utf-8")

    _normalize_external_training_outputs("yolo_nas", str(save_dir))

    assert (weights_dir / "best.pth").exists()
    assert (weights_dir / "last.pth").exists()
    metadata = json.loads((weights_dir / "best.pth.bridge.json").read_text(encoding="utf-8"))
    assert metadata["family"] == "yolo_nas"
    assert metadata["variant"] == "yolo_nas_s"


def test_normalize_external_training_outputs_for_yolox_writes_variant_metadata(tmp_path):
    save_dir = tmp_path / "yolox_train"
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "yolox_s_custom_exp.py").write_text("# exp\n", encoding="utf-8")
    (save_dir / "best_ckpt.pth").write_text("best", encoding="utf-8")

    _normalize_external_training_outputs("yolox", str(save_dir))

    assert (weights_dir / "best.pth").exists()
    metadata = json.loads((weights_dir / "best.pth.bridge.json").read_text(encoding="utf-8"))
    assert metadata["family"] == "yolox"
    assert metadata["variant"] == "yolox_s"
