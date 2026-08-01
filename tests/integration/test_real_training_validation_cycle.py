"""Opt-in real CUDA acceptance for the GUI training and validation backends."""

from __future__ import annotations

import gc
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest
import yaml


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.real_training,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_REAL_TRAINING_TESTS") != "1",
        reason="set YOLOV8_RUN_REAL_TRAINING_TESTS=1 to run real training acceptance",
    ),
]


def _require_assets(project_root: Path) -> tuple[Path, Path, Path]:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model_path = project_root / "yolov8" / "weights" / "yolov8n.pt"
    dataset_root = project_root / "data" / "yolo_nas_smoke" / "detect"
    image_path = project_root / "data" / "samples" / "bus.jpg"
    for path in (model_path, dataset_root / "data.yaml", image_path):
        if not path.exists():
            pytest.skip(f"real training acceptance asset is missing: {path}")
    return model_path, dataset_root, image_path


def _write_acceptance_config(
    project_root: Path,
    work: Path,
    *,
    model_path: Path,
    data_yaml: Path,
    run_name: str,
    epochs: int = 1,
) -> Path:
    config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8")) or {}
    training = config.setdefault("training", {})
    training.update(
        {
            "model_path": str(model_path),
            "data_config": str(data_yaml),
            "project": str(work / "runs" / "detect"),
            "name": run_name,
            "epochs": epochs,
            "batch_size": 2,
            "batch": 2,
            "imgsz": 64,
            "device": "0",
            "workers": 0,
            "max_workers": 0,
            "max_workers_windows": 0,
            "cache": False,
            "amp": False,
            "optimizer": "SGD",
            "learning_rate": 0.001,
            "lr0": 0.001,
            "save": True,
            "save_period": -1,
            "use_subprocess_windows": True,
        }
    )
    training.setdefault("early_stopping", {})["enabled"] = False
    validation = config.setdefault("validation", {})
    validation.update(
        {
            "project": str(work / "runs" / "val"),
            "name": f"{run_name}_val",
            "exist_ok": True,
            "imgsz": 64,
            "batch": 2,
            "device": "0",
            "workers": 0,
            "conf": 0.001,
            "iou": 0.6,
            "plots": False,
            "save_json": False,
        }
    )
    config.setdefault("paths", {})["data_config"] = str(data_yaml)

    config_path = work / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def _prepare_acceptance_dataset(source_dataset: Path, destination: Path) -> Path:
    shutil.copytree(source_dataset, destination)
    for cache_file in destination.rglob("*.cache"):
        cache_file.unlink()
    data_yaml = destination / "data.yaml"
    dataset_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    dataset_config["path"] = str(destination.resolve())
    data_yaml.write_text(
        yaml.safe_dump(dataset_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return data_yaml


def _write_training_payload(
    payload_path: Path,
    *,
    data_yaml: Path,
    model_path: Path,
    artifact_root: Path,
    stop_flag_path: Path,
) -> None:
    payload_path.write_text(
        json.dumps(
            {
                "data_yaml": str(data_yaml),
                "model_pt": str(model_path),
                "resume": False,
                "aug_params": {
                    "mosaic": 0.0,
                    "mixup": 0.0,
                    "copy_paste": 0.0,
                    "degrees": 0.0,
                    "translate": 0.0,
                    "scale": 0.0,
                    "shear": 0.0,
                    "perspective": 0.0,
                    "flipud": 0.0,
                    "fliplr": 0.0,
                },
                "project_root": str(artifact_root),
                "stop_flag_path": str(stop_flag_path),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _training_environment(config_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "YOLOV8_CONFIG_PATH": str(config_path),
            "ULTRALYTICS_OFFLINE": "1",
            "YOLO_OFFLINE": "1",
            "NO_ALBUMENTATIONS_UPDATE": "1",
            "WANDB_DISABLED": "true",
        }
    )
    return env


def _run_until_first_batch_then_stop(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stop_flag_path: Path,
    timeout_sec: float = 240.0,
) -> tuple[int, str, bool]:
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def _read_output() -> None:
        try:
            for line in process.stdout:
                output_queue.put(line)
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=_read_output, name="real-training-output", daemon=True)
    reader.start()
    output_lines: list[str] = []
    stop_written = False
    deadline = time.monotonic() + timeout_sec
    timed_out = False

    try:
        while process.poll() is None or reader.is_alive():
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                line = output_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                if process.poll() is not None:
                    break
                continue
            output_lines.append(line)
            marker_at = line.find("__CODEX_BATCH__|")
            if marker_at < 0 or stop_written:
                continue
            marker_parts = line[marker_at:].strip().split("|")
            if len(marker_parts) >= 8 and int(marker_parts[3]) > 0 and marker_parts[7] == "train":
                stop_flag_path.write_text("stop\n", encoding="utf-8")
                stop_written = True
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        reader.join(timeout=5)
        while True:
            try:
                line = output_queue.get_nowait()
            except queue.Empty:
                break
            if line is not None:
                output_lines.append(line)

    if timed_out:
        pytest.fail("real training cancellation process timed out\n" + "".join(output_lines))
    return int(process.returncode or 0), "".join(output_lines), stop_written


def _parse_artifact_payload(output: str) -> dict:
    payloads = [
        json.loads(line.split("|", 1)[1])
        for line in output.splitlines()
        if line.startswith("__CODEX_ARTIFACTS__|")
    ]
    assert len(payloads) == 1, output
    return payloads[0]


def test_real_gui_training_validation_and_inference_cycle(qtbot, monkeypatch, tmp_path):
    import torch

    project_root = Path(__file__).resolve().parents[2]
    model_path, source_dataset, inference_image = _require_assets(project_root)
    dataset_root = tmp_path / "dataset"
    data_yaml = _prepare_acceptance_dataset(source_dataset, dataset_root)
    run_name = f"real_gui_train_{uuid.uuid4().hex[:8]}"
    artifact_root = tmp_path / "artifact_root"
    config_path = _write_acceptance_config(
        project_root,
        tmp_path,
        model_path=model_path,
        data_yaml=data_yaml,
        run_name=run_name,
    )
    payload_path = tmp_path / "payload.json"
    stop_flag_path = tmp_path / "stop.flag"
    _write_training_payload(
        payload_path,
        data_yaml=data_yaml,
        model_path=model_path,
        artifact_root=artifact_root,
        stop_flag_path=stop_flag_path,
    )
    env = _training_environment(config_path)
    baseline_vram = torch.cuda.memory_allocated()
    entry_script = project_root / "yolov8" / "gui" / "widgets" / "train_subprocess_entry.py"

    completed = subprocess.run(
        [sys.executable, "-u", str(entry_script), "--payload", str(payload_path)],
        cwd=str(project_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        check=False,
    )
    output = completed.stdout or ""
    assert completed.returncode == 0, output
    assert "__CODEX_ERROR__|" not in output
    assert "__CODEX_BATCH__|" in output
    assert "__CODEX_EPOCH__|" in output
    artifact_payload = _parse_artifact_payload(output)

    run_dir = tmp_path / "runs" / "detect" / run_name
    best_path = run_dir / "weights" / "best.pt"
    last_path = run_dir / "weights" / "last.pt"
    assert best_path.is_file() and best_path.stat().st_size > 0
    assert last_path.is_file() and last_path.stat().st_size > 0
    train_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    assert Path(train_args["project"]).resolve() == (tmp_path / "runs" / "detect").resolve()
    assert train_args["name"] == run_name
    assert train_args["patience"] == 0
    assert train_args["save"] is True
    assert train_args["save_period"] == -1
    assert train_args["amp"] is False
    assert train_args["workers"] == 0

    primary_path = artifact_root / artifact_payload["primary_rel_path"]
    assert primary_path.is_file() and primary_path.stat().st_size > 0
    assert all((artifact_root / path).is_file() for path in artifact_payload["copied_rel_paths"])

    monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))
    from yolov8.gui.widgets.validate_page_helpers import _ValidateThread

    validation_results: list[dict] = []
    validation_errors: list[str] = []
    validation_thread = _ValidateThread(str(primary_path), str(data_yaml), imgsz=64)
    validation_thread.result_ready.connect(validation_results.append)
    validation_thread.error_occurred.connect(validation_errors.append)
    validation_thread.run()
    qtbot.wait(10)

    assert not validation_errors
    assert len(validation_results) == 1
    result = validation_results[0]
    for key in ("mAP50", "mAP50-95", "Precision", "Recall"):
        assert math.isfinite(float(result[key]))
    assert result["task_type"] == "detect"
    validation_dir = tmp_path / "runs" / "val" / f"{run_name}_val"
    assert validation_dir.is_dir()
    assert Path(result["validation_save_dir"]).resolve() == validation_dir.resolve()
    assert Path(validation_thread.validation_params["project"]).resolve() == (
        tmp_path / "runs" / "val"
    ).resolve()
    assert validation_thread.validation_params["name"] == f"{run_name}_val"
    assert validation_thread.validation_params["exist_ok"] is True
    assert validation_thread.validation_params["workers"] == 0

    from ultralytics import YOLO

    trained_model = YOLO(str(primary_path))
    predictions = trained_model.predict(
        source=str(inference_image),
        imgsz=64,
        conf=0.001,
        device=0,
        verbose=False,
    )
    assert len(predictions) == 1
    assert predictions[0].boxes is not None

    del predictions, trained_model, validation_thread
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= baseline_vram + 32 * 1024**2


def test_real_gui_training_subprocess_stops_gracefully_after_batch(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    model_path, source_dataset, _ = _require_assets(project_root)
    data_yaml = _prepare_acceptance_dataset(source_dataset, tmp_path / "dataset")
    run_name = f"real_gui_stop_{uuid.uuid4().hex[:8]}"
    artifact_root = tmp_path / "artifact_root"
    config_path = _write_acceptance_config(
        project_root,
        tmp_path,
        model_path=model_path,
        data_yaml=data_yaml,
        run_name=run_name,
        epochs=5,
    )
    payload_path = tmp_path / "payload.json"
    stop_flag_path = tmp_path / "stop.flag"
    _write_training_payload(
        payload_path,
        data_yaml=data_yaml,
        model_path=model_path,
        artifact_root=artifact_root,
        stop_flag_path=stop_flag_path,
    )
    entry_script = project_root / "yolov8" / "gui" / "widgets" / "train_subprocess_entry.py"

    returncode, output, stop_written = _run_until_first_batch_then_stop(
        [sys.executable, "-u", str(entry_script), "--payload", str(payload_path)],
        cwd=project_root,
        env=_training_environment(config_path),
        stop_flag_path=stop_flag_path,
    )

    assert stop_written, output
    assert returncode == 0, output
    assert "__CODEX_ERROR__|" not in output
    assert "__CODEX_STOPPED__" in output
    assert "__CODEX_LOG__|OK|训练完成" not in output
    assert "__CODEX_EPOCH__|1|" in output
    assert "__CODEX_BATCH__|2|5|0|" not in output

    run_dir = tmp_path / "runs" / "detect" / run_name
    last_path = run_dir / "weights" / "last.pt"
    assert last_path.is_file() and last_path.stat().st_size > 0
    train_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    assert train_args["epochs"] == 5
    artifact_payload = _parse_artifact_payload(output)
    assert (artifact_root / artifact_payload["primary_rel_path"]).is_file()


def test_real_cuda_hard_example_export_preserves_image_label_pair(qtbot, monkeypatch, tmp_path):
    import torch

    project_root = Path(__file__).resolve().parents[2]
    model_path, source_dataset, _ = _require_assets(project_root)
    data_yaml = _prepare_acceptance_dataset(source_dataset, tmp_path / "dataset")
    config_path = _write_acceptance_config(
        project_root,
        tmp_path,
        model_path=model_path,
        data_yaml=data_yaml,
        run_name=f"hard_export_{uuid.uuid4().hex[:8]}",
    )
    monkeypatch.setenv("YOLOV8_CONFIG_PATH", str(config_path))
    from yolov8.gui.widgets.validate_page_helpers import _MisDetectExportThread

    baseline_vram = torch.cuda.memory_allocated()
    output_dir = tmp_path / "hard_examples"
    results: list[tuple[str, int]] = []
    errors: list[str] = []
    thread = _MisDetectExportThread(
        model_path=str(model_path),
        data_config=str(data_yaml),
        output_dir=str(output_dir),
        iou_threshold=0.5,
        conf_threshold=0.99,
        max_export=1,
    )
    thread.finished_ok.connect(lambda path, count: results.append((path, count)))
    thread.error_occurred.connect(errors.append)
    thread.run()
    qtbot.wait(10)

    assert not errors
    assert results == [(str(output_dir), 1)]
    exported_images = [
        path
        for path in (output_dir / "images").rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    assert len(exported_images) == 1
    relative_label = exported_images[0].relative_to(output_dir / "images").with_suffix(".txt")
    assert (output_dir / "labels" / relative_label).is_file()

    del thread
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= baseline_vram + 32 * 1024**2
