import ast
from pathlib import Path

import yolov8.utils.yolo_legacy_runtime as legacy_runtime_module
import yolov8.utils.yolo_legacy_runtime_bridge as legacy_bridge_module
import yolov8.utils.yolo_legacy_runtime_commands as legacy_commands_module
import yolov8.utils.yolo_legacy_runtime_common as legacy_common_module
import yolov8.utils.yolo_legacy_runtime_constants as legacy_constants_module
import yolov8.utils.yolo_legacy_runtime_export as legacy_export_module
import yolov8.utils.yolo_legacy_runtime_install as legacy_install_module
import yolov8.utils.yolo_legacy_runtime_metrics as legacy_metrics_module
import yolov8.utils.yolo_legacy_runtime_predict as legacy_predict_module
import yolov8.utils.yolo_legacy_runtime_results as legacy_results_module
from yolov8.utils.yolo_legacy_runtime import (
    build_legacy_bridge_reason,
    build_legacy_export_reason,
    build_legacy_predict_reason,
    build_legacy_train_command,
    build_legacy_val_command,
    create_legacy_predict_adapter,
    discover_legacy_runtime,
    install_legacy_runtime,
    legacy_export_bridge_ready,
    legacy_predict_bridge_ready,
    list_legacy_runtime_condition_snapshots,
    run_legacy_export,
    parse_legacy_validation_metrics,
    run_legacy_prediction,
    run_legacy_validation,
)


def test_legacy_runtime_modules_have_no_shadowed_top_level_definitions():
    for module in (
        legacy_runtime_module,
        legacy_bridge_module,
        legacy_commands_module,
        legacy_common_module,
        legacy_constants_module,
        legacy_export_module,
        legacy_install_module,
        legacy_metrics_module,
        legacy_predict_module,
        legacy_results_module,
    ):
        source_path = Path(module.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        definitions: dict[str, list[int]] = {}
        assignments: dict[str, list[int]] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions.setdefault(node.name, []).append(node.lineno)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments.setdefault(target.id, []).append(node.lineno)
        duplicated_defs = {name: lines for name, lines in definitions.items() if len(lines) > 1}
        duplicated_all = assignments.get("__all__", [])
        assert duplicated_defs == {}
        assert len(duplicated_all) <= 1


def test_discover_legacy_runtime_from_configured_dir(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    runtime_dir.mkdir()
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())

    assert info.available is True
    assert info.can_train is True
    assert info.can_val is True
    assert Path(info.train_script).name == "train.py"
    assert Path(info.val_script).name == "test.py"


def test_discover_legacy_runtime_resolves_relative_config_path_from_config_file(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    runtime_dir = project_root / "legacy_runtimes" / "yolov7"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (project_root / "config.yaml").write_text("legacy_runtime: {}\n", encoding="utf-8")
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    class _Config:
        config_path = project_root / "config.yaml"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return "legacy_runtimes/yolov7"
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())

    assert info.available is True
    assert Path(info.root_dir) == runtime_dir.resolve()


def test_build_legacy_train_command_uses_family_specific_args(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    runtime_dir.mkdir()
    (runtime_dir / "tools").mkdir()
    (runtime_dir / "configs").mkdir()
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "configs" / "yolov6n_finetune.py").write_text(
        "model = dict(pretrained='weights/yolov6n.pt')\n",
        encoding="utf-8",
    )
    weights_file = tmp_path / "yolov6n.pt"
    weights_file.write_text("fake", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    command, save_dir = build_legacy_train_command(
        info,
        weights=str(weights_file),
        data="data.yaml",
        imgsz=640,
        epochs=100,
        batch=16,
        device="cuda:0",
        run_name="demo",
        workers=0,
    )

    assert "--data-path" in command
    assert "--conf-file" in command
    assert "--output-dir" in command
    assert "--img-size" in command
    assert "--batch-size" in command
    assert "--weights" not in command
    assert save_dir.endswith("runs\\train\\demo") or save_dir.endswith("runs/train/demo")
    generated_cfg = Path(command[command.index("--conf-file") + 1])
    assert generated_cfg.exists()
    assert "pretrained=r'" in generated_cfg.read_text(encoding="utf-8")


def test_build_legacy_val_command_uses_runtime_specific_flags(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    runtime_dir.mkdir()
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    command, _ = build_legacy_val_command(
        info,
        weights="weights/yolov7-tiny.pt",
        data="data.yaml",
        imgsz=96,
        batch=2,
        device="cpu",
    )

    assert "--img-size" in command
    assert "--batch-size" in command
    assert "--task" in command
    assert "--batch" not in command


def test_parse_legacy_validation_metrics_prefers_summary_table():
    output = """
                     all        200        400      0.812      0.744      0.891      0.653
    """

    metrics = parse_legacy_validation_metrics(output)

    assert metrics == {
        "mAP50": 0.891,
        "mAP50-95": 0.653,
        "Precision": 0.812,
        "Recall": 0.744,
    }


def test_parse_legacy_validation_metrics_supports_coco_summary_lines():
    output = """
     Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.512
     Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.653
     Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.522
    """

    metrics = parse_legacy_validation_metrics(output)

    assert metrics == {
        "mAP50": 0.653,
        "mAP50-95": 0.512,
        "Precision": 0.653,
        "Recall": 0.522,
    }


def test_run_legacy_validation_executes_fake_runtime(tmp_path):
    runtime_dir = tmp_path / "yolov5"
    runtime_dir.mkdir()
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text(
        "\n".join(
            [
                "import argparse",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--weights')",
                "parser.add_argument('--data')",
                "parser.add_argument('--device')",
                "parser.add_argument('--project')",
                "parser.add_argument('--name')",
                "parser.add_argument('--exist-ok', action='store_true')",
                "parser.add_argument('--imgsz')",
                "parser.add_argument('--batch-size')",
                "parser.add_argument('--task')",
                "parser.add_argument('--workers')",
                "args = parser.parse_args()",
                "Path(args.project, args.name).mkdir(parents=True, exist_ok=True)",
                "print('all 20 50 0.701 0.688 0.845 0.592')",
            ]
        ),
        encoding="utf-8",
    )

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())
    result = run_legacy_validation(
        info,
        weights="weights/yolov5s.pt",
        data="data.yaml",
        imgsz=640,
        batch=8,
        device="cpu",
    )

    assert result.metrics["mAP50"] == 0.845
    assert result.metrics["Recall"] == 0.688


def test_install_legacy_runtime_clones_repo_and_persists_config(tmp_path, monkeypatch):
    install_root = tmp_path / "legacy_runtimes" / "yolov5"
    command_log = []

    def fake_run_capture(command, *, cwd, on_step=None):
        command_log.append((tuple(command), str(cwd)))
        install_root.mkdir(parents=True, exist_ok=True)
        (install_root / ".git").mkdir(exist_ok=True)
        (install_root / "train.py").write_text("print('train')\n", encoding="utf-8")
        (install_root / "val.py").write_text("print('val')\n", encoding="utf-8")
        if on_step is not None:
            on_step("fake clone ok")
        return "ok"

    monkeypatch.setattr(legacy_runtime_module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(legacy_runtime_module, "_run_capture_command", fake_run_capture)

    saved = {}

    class _Config:
        def get(self, key: str, default=None):
            return saved.get(key, default)

        def set(self, key: str, value):
            saved[key] = value

        def save(self):
            saved["_saved"] = True

    result = install_legacy_runtime(
        "yolov5",
        config=_Config(),
        project_root=tmp_path,
    )

    assert result.success is True
    assert result.runtime_ready is True
    assert saved["legacy_runtime.yolov5.root"] == "legacy_runtimes/yolov5"
    assert saved["_saved"] is True
    assert command_log[0][0][:3] == ("git", "clone", "--depth")


def test_legacy_predict_bridge_ready_for_yolov5_classify_and_segment(tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('predict cls')\n", encoding="utf-8")
    (runtime_dir / "segment" / "predict.py").write_text("print('predict seg')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())
    assert legacy_predict_bridge_ready("yolov5", task_type="classify", runtime=info) is True
    assert legacy_predict_bridge_ready("yolov5", task_type="segment", runtime=info) is True
    assert build_legacy_predict_reason(info, task_type="classify") == ""


def test_legacy_reason_reports_missing_official_multitask_scripts_for_yolov6(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    assert "兼容的 cls/classify 分类分支布局" in legacy_runtime_module.build_legacy_bridge_reason(info, task_type="classify")
    assert "图像分类" in build_legacy_predict_reason(info, task_type="classify")


def test_legacy_runtime_condition_snapshots_capture_runtime_gaps(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")

    yolov7_dir = tmp_path / "yolov7"
    yolov7_dir.mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "export.py").write_text("print('export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    rows = list_legacy_runtime_condition_snapshots(
        config=_Config(),
        families=("yolov6", "yolov7"),
    )
    by_family = {row.family: row for row in rows}

    assert by_family["yolov6"].runtime_available is True
    assert by_family["yolov6"].detect_export_enabled is False
    assert by_family["yolov6"].classify_enabled is False
    assert "cls/classify" in by_family["yolov6"].classify_reason
    assert by_family["yolov7"].detect_export_enabled is True
    assert by_family["yolov7"].segment_enabled is False
    assert "u7/seg" in by_family["yolov7"].summary_reason


def test_yolov6_classify_branch_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "cls").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "cls" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "cls" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "cls" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (runtime_dir / "cls" / "export.py").write_text("print('cls export')\n", encoding="utf-8")
    weights_file = tmp_path / "yolov6s-cls.pt"
    weights_file.write_text("fake", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    command, save_dir = build_legacy_train_command(
        info,
        weights=str(weights_file),
        data="dataset_dir",
        imgsz=224,
        epochs=2,
        batch=4,
        device="cpu",
        run_name="cls_demo",
        workers=0,
    )

    assert legacy_runtime_module.legacy_task_bridge_ready("yolov6", task_type="classify", runtime=info) is True
    assert (
        legacy_predict_bridge_ready("yolov6", task_type="classify", runtime=info, model_path=str(weights_file)) is True
    )
    assert (
        legacy_export_bridge_ready(
            "yolov6", task_type="classify", runtime=info, model_path=str(weights_file), export_format="onnx"
        )
        is True
    )
    assert build_legacy_bridge_reason(info, task_type="classify", model_path=str(weights_file)) == ""
    assert build_legacy_predict_reason(info, task_type="classify", model_path=str(weights_file)) == ""
    assert (
        build_legacy_export_reason(info, task_type="classify", model_path=str(weights_file), export_format="onnx") == ""
    )
    assert "--model" in command
    assert "--data" in command
    assert "--batch-size" in command
    assert save_dir.endswith("runs\\train-cls\\cls_demo") or save_dir.endswith("runs/train-cls/cls_demo")


def test_yolov6_segment_branch_layout_enables_train_val_and_predict(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs").mkdir(parents=True)
    (runtime_dir / "yolov6" / "models" / "heads").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "configs" / "yolov6s_seg.py").write_text(
        "model = dict(pretrained='weights/yolov6s-seg.pt')\n",
        encoding="utf-8",
    )
    (runtime_dir / "yolov6" / "models" / "heads" / "effidehead_fuseab_seg.py").write_text(
        "# seg marker\n",
        encoding="utf-8",
    )
    weights_file = tmp_path / "yolov6s-seg.pt"
    weights_file.write_text("fake", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    command, _save_dir = build_legacy_train_command(
        info,
        weights=str(weights_file),
        data="data.yaml",
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        run_name="seg_demo",
        workers=0,
    )
    assert (
        legacy_predict_bridge_ready("yolov6", task_type="segment", runtime=info, model_path=str(weights_file)) is True
    )
    assert "--conf-file" in command
    generated_cfg = Path(command[command.index("--conf-file") + 1])
    assert generated_cfg.exists()
    assert "pretrained=r'" in generated_cfg.read_text(encoding="utf-8")
    val_command, _ = build_legacy_val_command(
        info,
        weights=str(weights_file),
        data="data.yaml",
        imgsz=640,
        batch=2,
        device="cpu",
    )
    assert "--config-file" in val_command


def test_yolov7_mask_branch_layout_enables_segment_train_val_and_predict(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "detect.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolov7-mask.yaml").write_text("mask: true\n", encoding="utf-8")
    (runtime_dir / "data" / "hyp.scratch.mask.yaml").write_text("lr0: 0.01\n", encoding="utf-8")
    weights_file = tmp_path / "yolov7-seg.pt"
    weights_file.write_text("fake", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    command, _save_dir = build_legacy_train_command(
        info,
        weights=str(weights_file),
        data="data.yaml",
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        run_name="mask_demo",
        workers=0,
    )
    assert "--cfg" in command
    assert Path(command[command.index("--cfg") + 1]).name == "yolov7-mask.yaml"
    assert "--hyp" in command
    assert Path(command[command.index("--hyp") + 1]).name == "hyp.scratch.mask.yaml"
    assert (
        legacy_predict_bridge_ready("yolov7", task_type="segment", runtime=info, model_path=str(weights_file)) is True
    )
    assert build_legacy_bridge_reason(info, task_type="segment", model_path=str(weights_file)) == ""
    assert build_legacy_predict_reason(info, task_type="segment", model_path=str(weights_file)) == ""


def test_legacy_export_bridge_ready_for_yolov5_classify_and_segment(tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())
    assert legacy_export_bridge_ready("yolov5", task_type="classify", runtime=info, export_format="onnx") is True
    assert legacy_export_bridge_ready("yolov5", task_type="segment", runtime=info, export_format="torchscript") is True
    assert legacy_export_bridge_ready("yolov5", task_type="segment", runtime=info, export_format="openvino") is False
    assert build_legacy_export_reason(info, task_type="classify", export_format="onnx") == ""


def test_run_legacy_prediction_returns_classification_results(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('predict cls')\n", encoding="utf-8")
    image_path = tmp_path / "demo.jpg"
    image_path.write_bytes(b"fake-image")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())

    def fake_write_runner(**kwargs):
        output_json = tmp_path / "predict.json"
        output_json.write_text(
            """
{
  "predictions": [
    {
      "task_type": "classify",
      "image_path": "demo.jpg",
      "width": 320,
      "height": 240,
      "names": {"0": "cat", "1": "dog"},
      "top5": [
        {"class_id": 0, "class_name": "cat", "confidence": 0.93},
        {"class_id": 1, "class_name": "dog", "confidence": 0.07}
      ]
    }
  ]
}
            """.strip(),
            encoding="utf-8",
        )
        return ["python", "runner.py"], str(output_json)

    monkeypatch.setattr(legacy_runtime_module, "_write_legacy_classify_predict_runner", fake_write_runner)
    monkeypatch.setattr(legacy_runtime_module, "_run_streaming_subprocess", lambda *args, **kwargs: "ok")

    result = run_legacy_prediction(
        info,
        weights="weights/yolov5n-cls.pt",
        source=str(image_path),
        imgsz=224,
        conf=0.25,
        iou=0.45,
        device="cpu",
    )

    assert len(result.results) == 1
    assert result.results[0].task_type == "classify"
    assert result.results[0].probs.top1 == 0
    assert result.results[0].top5[0]["class_name"] == "cat"


def test_legacy_predict_adapter_track_assigns_ids_for_segment(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "segment" / "predict.py").write_text("print('predict seg')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())
    payloads = [
        {
            "task_type": "segment",
            "image_path": "frame1.jpg",
            "width": 128,
            "height": 128,
            "names": {"0": "person"},
            "detections": [{"bbox": [10, 12, 42, 60], "confidence": 0.9, "class_id": 0}],
        },
        {
            "task_type": "segment",
            "image_path": "frame2.jpg",
            "width": 128,
            "height": 128,
            "names": {"0": "person"},
            "detections": [{"bbox": [14, 15, 46, 63], "confidence": 0.88, "class_id": 0}],
        },
    ]

    def fake_run_prediction(*args, **kwargs):
        payload = payloads.pop(0)
        result = legacy_runtime_module._LegacyPredictFrameResult(payload)
        return legacy_runtime_module.LegacyPredictResult(results=[result], stdout="ok", command=["python"])

    monkeypatch.setattr(legacy_runtime_module, "run_legacy_prediction", fake_run_prediction)
    adapter = create_legacy_predict_adapter(info, tmp_path / "yolov5n-seg.pt")

    first = adapter.track("frame1.jpg", persist=True)
    second = adapter.track("frame2.jpg", persist=True)

    assert first[0].boxes.id.tolist() == [1]
    assert first[0].boxes[0].id.tolist() == [1]
    assert second[0].boxes.id.tolist() == [1]
    assert second[0].boxes[0].id.tolist() == [1]


def test_run_legacy_export_returns_first_artifact(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov5", config=_Config())

    def fake_write_runner(**kwargs):
        save_dir = tmp_path / "export"
        save_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = save_dir / "demo.onnx"
        artifact_path.write_bytes(b"onnx")
        output_json = save_dir / "legacy_export_result.json"
        output_json.write_text(
            '{"artifacts": ["%s"]}' % str(artifact_path).replace("\\", "\\\\"),
            encoding="utf-8",
        )
        return ["python", "export_runner.py"], str(output_json)

    monkeypatch.setattr(legacy_runtime_module, "_write_legacy_export_runner", fake_write_runner)
    monkeypatch.setattr(legacy_runtime_module, "_run_streaming_subprocess", lambda *args, **kwargs: "ok")

    result = run_legacy_export(
        info,
        weights="weights/yolov5n-cls.pt",
        imgsz=224,
        export_format="onnx",
        device="cpu",
    )

    assert result.path.endswith(".onnx")


def test_yolov7_u7_classify_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    (runtime_dir / "cls" / "models").mkdir(parents=True)
    (runtime_dir / "cls" / "data" / "hyps").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train root')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val root')\n", encoding="utf-8")
    (runtime_dir / "cls" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "cls" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "cls" / "detect.py").write_text("print('cls detect')\n", encoding="utf-8")
    (runtime_dir / "cls" / "export.py").write_text("print('cls export')\n", encoding="utf-8")
    (runtime_dir / "cls" / "models" / "yolov7.yaml").write_text("nc: 1000\n", encoding="utf-8")
    (runtime_dir / "cls" / "data" / "hyps" / "hyp.scratch-low.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    train_command, _ = build_legacy_train_command(
        info,
        weights="weights/yolov7-cls.pt",
        data="data.yaml",
        imgsz=224,
        epochs=5,
        batch=8,
        device="cpu",
        workers=0,
    )
    val_command, _ = build_legacy_val_command(
        info,
        weights="weights/yolov7-cls.pt",
        data="data.yaml",
        imgsz=224,
        batch=8,
        device="cpu",
        workers=0,
    )

    assert Path(train_command[1]).name == "train.py"
    assert "cls" in Path(train_command[1]).parts
    assert "--weights" in train_command
    assert "--model" not in train_command
    assert "--imgsz" in train_command
    assert "--img-size" not in train_command
    assert "cls" in Path(train_command[train_command.index("--cfg") + 1]).parts
    assert train_command[train_command.index("--hyp") + 1].endswith("hyp.scratch-low.yaml")
    assert Path(val_command[1]).name == "val.py"
    assert "cls" in Path(val_command[1]).parts
    assert (
        legacy_predict_bridge_ready("yolov7", task_type="classify", runtime=info, model_path="weights/yolov7-cls.pt")
        is True
    )
    assert (
        legacy_export_bridge_ready("yolov7", task_type="classify", runtime=info, model_path="weights/yolov7-cls.pt")
        is True
    )
    assert build_legacy_predict_reason(info, task_type="classify", model_path="weights/yolov7-cls.pt") == ""
    assert build_legacy_export_reason(info, task_type="classify", model_path="weights/yolov7-cls.pt") == ""


def test_yolov7_u7_segment_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    (runtime_dir / "seg" / "segment").mkdir(parents=True)
    (runtime_dir / "seg" / "models" / "segment").mkdir(parents=True)
    (runtime_dir / "seg" / "data" / "hyps").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train root')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val root')\n", encoding="utf-8")
    (runtime_dir / "seg" / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (runtime_dir / "seg" / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (runtime_dir / "seg" / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")
    (runtime_dir / "seg" / "export.py").write_text("print('seg export')\n", encoding="utf-8")
    (runtime_dir / "seg" / "models" / "segment" / "yolov7-seg.yaml").write_text("nc: 80\n", encoding="utf-8")
    (runtime_dir / "seg" / "data" / "hyps" / "hyp.scratch-low.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    train_command, _ = build_legacy_train_command(
        info,
        weights="weights/yolov7-seg.pt",
        data="data.yaml",
        imgsz=320,
        epochs=2,
        batch=4,
        device="cpu",
        workers=0,
    )
    assert "seg" in Path(train_command[1]).parts
    assert "segment" in Path(train_command[1]).parts
    assert "--imgsz" in train_command
    assert "--img-size" not in train_command
    assert train_command[train_command.index("--cfg") + 1].endswith("yolov7-seg.yaml")
    assert train_command[train_command.index("--hyp") + 1].endswith("hyp.scratch-low.yaml")
    assert (
        legacy_predict_bridge_ready("yolov7", task_type="segment", runtime=info, model_path="weights/yolov7-seg.pt")
        is True
    )
    assert (
        legacy_export_bridge_ready("yolov7", task_type="segment", runtime=info, model_path="weights/yolov7-seg.pt")
        is True
    )


def test_yolov6_classification_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    (runtime_dir / "classification" / "models").mkdir(parents=True)
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train root')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('val root')\n", encoding="utf-8")
    (runtime_dir / "classification" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classification" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classification" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (runtime_dir / "classification" / "export.py").write_text("print('cls export')\n", encoding="utf-8")
    (runtime_dir / "classification" / "models" / "yolov6n.py").write_text("depth=0.33\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    train_command, _ = build_legacy_train_command(
        info,
        weights="weights/yolov6n-cls.pt",
        data="data_dir",
        imgsz=224,
        epochs=2,
        batch=4,
        device="cpu",
        workers=0,
    )
    val_command, _ = build_legacy_val_command(
        info,
        weights="weights/yolov6n-cls.pt",
        data="data_dir",
        imgsz=224,
        batch=4,
        device="cpu",
        workers=0,
    )

    assert "classification" in Path(train_command[1]).parts
    assert "classification" in Path(val_command[1]).parts
    assert (
        legacy_predict_bridge_ready("yolov6", task_type="classify", runtime=info, model_path="weights/yolov6n-cls.pt")
        is True
    )
    assert (
        legacy_export_bridge_ready("yolov6", task_type="classify", runtime=info, model_path="weights/yolov6n-cls.pt")
        is True
    )


def test_yolov7_u7_nested_classify_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    (runtime_dir / "u7" / "cls" / "models").mkdir(parents=True)
    (runtime_dir / "u7" / "cls" / "data" / "hyps").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train root')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val root')\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "detect.py").write_text("print('cls detect')\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "export.py").write_text("print('cls export')\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "models" / "yolov7.yaml").write_text("nc: 1000\n", encoding="utf-8")
    (runtime_dir / "u7" / "cls" / "data" / "hyps" / "hyp.scratch-low.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    train_command, _ = build_legacy_train_command(
        info,
        weights="weights/yolov7-cls.pt",
        data="data_dir",
        imgsz=224,
        epochs=2,
        batch=4,
        device="cpu",
        workers=0,
    )
    val_command, _ = build_legacy_val_command(
        info,
        weights="weights/yolov7-cls.pt",
        data="data_dir",
        imgsz=224,
        batch=4,
        device="cpu",
        workers=0,
    )

    assert "u7" in Path(train_command[1]).parts
    assert "cls" in Path(train_command[1]).parts
    assert "u7" in Path(val_command[1]).parts
    assert (
        legacy_predict_bridge_ready("yolov7", task_type="classify", runtime=info, model_path="weights/yolov7-cls.pt")
        is True
    )
    assert (
        legacy_export_bridge_ready("yolov7", task_type="classify", runtime=info, model_path="weights/yolov7-cls.pt")
        is True
    )


def test_yolov7_u7_nested_segment_layout_enables_train_val_predict_and_export(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    (runtime_dir / "u7" / "seg" / "segment").mkdir(parents=True)
    (runtime_dir / "u7" / "seg" / "models" / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train root')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val root')\n", encoding="utf-8")
    (runtime_dir / "u7" / "seg" / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (runtime_dir / "u7" / "seg" / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (runtime_dir / "u7" / "seg" / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")
    (runtime_dir / "u7" / "seg" / "export.py").write_text("print('seg export')\n", encoding="utf-8")
    (runtime_dir / "u7" / "seg" / "models" / "segment" / "yolov7-seg.yaml").write_text("nc: 80\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    train_command, _ = build_legacy_train_command(
        info,
        weights="weights/yolov7-seg.pt",
        data="data.yaml",
        imgsz=320,
        epochs=2,
        batch=4,
        device="cpu",
        workers=0,
    )

    assert "u7" in Path(train_command[1]).parts
    assert "seg" in Path(train_command[1]).parts
    assert (
        legacy_predict_bridge_ready("yolov7", task_type="segment", runtime=info, model_path="weights/yolov7-seg.pt")
        is True
    )
    assert (
        legacy_export_bridge_ready("yolov7", task_type="segment", runtime=info, model_path="weights/yolov7-seg.pt")
        is True
    )


def test_yolov6_detect_export_bridge_ready_when_export_script_exists(tmp_path):
    runtime_dir = tmp_path / "yolov6"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('detect export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov6", config=_Config())
    assert (
        legacy_export_bridge_ready("yolov6", task_type="detect", runtime=info, model_path="weights/yolov6s.pt") is True
    )
    assert build_legacy_export_reason(info, task_type="detect", model_path="weights/yolov6s.pt") == ""


def test_yolov7_detect_export_bridge_ready_when_export_script_exists(tmp_path):
    runtime_dir = tmp_path / "yolov7"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('detect export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(runtime_dir)
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())
    assert (
        legacy_export_bridge_ready("yolov7", task_type="detect", runtime=info, model_path="weights/yolov7.pt") is True
    )
    assert build_legacy_export_reason(info, task_type="detect", model_path="weights/yolov7.pt") == ""
