from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from yolov8.commands.doctor import _append_artifact_contract_checks
from yolov8.deployment.tensorrt_validation import read_tensorrt_engine_metadata
from yolov8.utils.system.model_artifact_contract import (
    ModelArtifactContract,
    compare_artifact_contract,
    compare_artifact_contracts,
    inspect_model_artifact,
    normalize_input_size,
)


def _write_engine(path: Path, metadata: dict) -> None:
    encoded = json.dumps(metadata).encode("utf-8")
    path.write_bytes(
        len(encoded).to_bytes(4, byteorder="little", signed=True)
        + encoded
        + b"serialized-engine"
    )


def test_normalize_input_size_accepts_scalar_sequence_and_literal() -> None:
    assert normalize_input_size(640) == (640, 640)
    assert normalize_input_size([320, 512]) == (320, 512)
    assert normalize_input_size("[480, 640]") == (480, 640)
    assert normalize_input_size(["dynamic", 640]) is None


def test_tensorrt_metadata_contract_is_read_without_runtime(tmp_path) -> None:
    engine_path = tmp_path / "model.engine"
    metadata = {
        "task": "detect",
        "batch": 1,
        "channels": 3,
        "imgsz": [640, 640],
        "names": {"0": "person", "1": "car"},
        "args": {"half": True, "int8": False},
    }
    _write_engine(engine_path, metadata)

    assert read_tensorrt_engine_metadata(engine_path) == metadata
    contract = inspect_model_artifact(engine_path)

    assert contract.backend == "tensorrt"
    assert contract.task == "detect"
    assert contract.input_shape == (1, 3, 640, 640)
    assert contract.class_names == ("person", "car")
    assert contract.precision == "fp16"
    assert contract.dynamic_input is None


def test_openvino_contract_uses_exported_metadata(tmp_path) -> None:
    model_dir = tmp_path / "model_openvino_model"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<net/>", encoding="utf-8")
    (model_dir / "model.bin").write_bytes(b"weights")
    metadata = {
        "task": "detect",
        "batch": 1,
        "channels": 3,
        "imgsz": [640, 640],
        "names": {0: "person", 1: "car"},
        "args": {"half": False, "int8": False, "dynamic": True},
    }
    (model_dir / "metadata.yaml").write_text(
        yaml.safe_dump(metadata),
        encoding="utf-8",
    )

    contract = inspect_model_artifact(model_dir)

    assert contract.backend == "openvino"
    assert contract.input_size == (640, 640)
    assert contract.class_count == 2
    assert contract.dynamic_input is True


def test_pytorch_contract_uses_non_executing_global_scan(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"checkpoint")
    scanned = []
    fake_torch = SimpleNamespace(
        serialization=SimpleNamespace(
            get_unsafe_globals_in_checkpoint=lambda path: (
                scanned.append(Path(path)),
                ["ultralytics.nn.tasks.DetectionModel"],
            )[1]
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    contract = inspect_model_artifact(model_path)

    assert scanned == [model_path.resolve()]
    assert contract.backend == "pytorch"
    assert contract.task == "detect"
    assert contract.metadata_source == "torch.serialization.global_scan"


def test_onnx_contract_prefers_actual_graph_shape(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    input_info = helper.make_tensor_value_info(
        "images",
        onnx.TensorProto.FLOAT,
        [1, 3, 320, 320],
    )
    output_info = helper.make_tensor_value_info(
        "output",
        onnx.TensorProto.FLOAT,
        [1, 84, 2100],
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output"])],
        "contract-test",
        [input_info],
        [output_info],
    )
    model = helper.make_model(graph)
    metadata = {
        "task": "detect",
        "imgsz": "[640, 640]",
        "names": "{0: 'person', 1: 'car'}",
    }
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    model_path = tmp_path / "model.onnx"
    onnx.save_model(model, model_path)

    contract = inspect_model_artifact(model_path)

    assert contract.input_shape == (1, 3, 320, 320)
    assert contract.input_size == (320, 320)
    assert contract.precision == "fp32"
    assert contract.dynamic_input is False
    assert contract.declaration_issues == (
        "ONNX 图输入尺寸与 metadata.imgsz 不一致: 320x320 != 640x640",
    )


def test_contract_comparison_reports_expected_and_cross_backend_mismatches(
    tmp_path,
) -> None:
    onnx_contract = ModelArtifactContract(
        path=tmp_path / "model.onnx",
        backend="onnx",
        task="detect",
        input_size=(320, 320),
        class_names=("person", "car"),
    )
    engine_contract = ModelArtifactContract(
        path=tmp_path / "model.engine",
        backend="tensorrt",
        task="detect",
        input_size=(640, 640),
        class_names=("person", "car"),
    )

    expected = compare_artifact_contract(
        onnx_contract,
        expected_task="detect",
        expected_input_size=640,
    )
    cross_backend = compare_artifact_contracts([onnx_contract, engine_contract])

    assert expected.compatible is False
    assert expected.issues == (
        "输入尺寸不一致: artifact=320x320, expected=640x640",
    )
    assert cross_backend.compatible is False
    assert cross_backend.issues == (
        "输入尺寸不一致: model.onnx=320x320, model.engine=640x640",
    )


def test_expected_size_accepts_dynamic_artifact_nominal_size(tmp_path) -> None:
    contract = ModelArtifactContract(
        path=tmp_path / "dynamic.xml",
        backend="openvino",
        task="detect",
        input_size=(640, 640),
        dynamic_input=True,
    )

    comparison = compare_artifact_contract(
        contract,
        expected_task="detect",
        expected_input_size=960,
    )

    assert comparison.compatible is True


def test_doctor_artifact_contract_check_warns_on_cross_backend_drift(
    tmp_path,
) -> None:
    first = tmp_path / "small.engine"
    second = tmp_path / "large.engine"
    shared = {
        "task": "detect",
        "batch": 1,
        "channels": 3,
        "names": {"0": "person"},
    }
    _write_engine(first, {**shared, "imgsz": [320, 320]})
    _write_engine(second, {**shared, "imgsz": [640, 640]})
    checks: list[tuple[str, str, str]] = []

    _append_artifact_contract_checks(
        lambda name, status, detail: checks.append((name, status, detail)),
        [first, second],
        expected_input_size=640,
    )

    per_artifact = {name: status for name, status, _detail in checks}
    assert per_artifact["artifact_contract:tensorrt:small.engine"] == "warn"
    assert per_artifact["artifact_contract:tensorrt:large.engine"] == "pass"
    assert per_artifact["artifact_contract:cross_backend"] == "warn"
