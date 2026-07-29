from pathlib import Path

import pytest

from yolov8.utils import yolo_ppyoloe_onnx_validation as validation_module
from yolov8.utils.yolo_ppyoloe_onnx_validation import validate_ppyoloe_onnx


onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def _write_identity_model(path: Path) -> None:
    helper = onnx.helper
    tensor = onnx.TensorProto
    image = helper.make_tensor_value_info("image", tensor.FLOAT, [1, 3, 8, 8])
    scale_factor = helper.make_tensor_value_info("scale_factor", tensor.FLOAT, [1, 2])
    output = helper.make_tensor_value_info("output", tensor.FLOAT, [1, 3, 8, 8])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["image"], ["output"])],
        "ppyoloe_validation_fixture",
        [image, scale_factor],
        [output],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, str(path))


def test_validate_ppyoloe_onnx_checks_graph_and_executes_inference(tmp_path):
    model_path = tmp_path / "model.onnx"
    _write_identity_model(model_path)
    reference_path = tmp_path / "model.paddle_reference.npz"
    numpy = pytest.importorskip("numpy")
    numpy.savez(reference_path, output_0=numpy.zeros((1, 3, 8, 8), dtype=numpy.float32))

    result = validate_ppyoloe_onnx(
        model_path,
        image_size=8,
        minimum_model_bytes=1,
        providers=("CPUExecutionProvider",),
        reference_path=reference_path,
        parity_relative_tolerance=0.0,
        parity_absolute_tolerance=0.0,
    )

    assert result.model_path == str(model_path.resolve())
    assert result.graph_node_count == 1
    assert result.opset_version == 11
    assert result.input_names == ("image", "scale_factor")
    assert result.output_names == ("output",)
    assert result.output_shapes == ((1, 3, 8, 8),)
    assert result.output_element_count == 192
    assert result.all_outputs_finite is True
    assert result.reference_compared is True
    assert result.parity_max_absolute_error == 0.0


def test_validate_ppyoloe_onnx_rejects_truncated_artifact(tmp_path):
    model_path = tmp_path / "truncated.onnx"
    model_path.write_bytes(b"x")

    with pytest.raises(RuntimeError, match="unexpectedly small"):
        validate_ppyoloe_onnx(
            model_path,
            image_size=8,
            minimum_model_bytes=2,
            providers=("CPUExecutionProvider",),
        )


def test_detection_parity_allows_backend_specific_nms_tie_order():
    numpy = pytest.importorskip("numpy")
    expected = numpy.asarray(
        [
            [0.0, 0.90, 10.0, 20.0, 30.0, 40.0],
            [0.0, 0.90, 50.0, 60.0, 70.0, 80.0],
        ],
        dtype=numpy.float32,
    )
    actual = numpy.asarray(
        [
            [0.0, 0.90001, 50.001, 60.001, 70.001, 80.001],
            [0.0, 0.90001, 10.001, 20.001, 30.001, 40.001],
        ],
        dtype=numpy.float32,
    )

    maximum_error = validation_module._compare_detection_rows(
        actual,
        expected,
        relative_tolerance=0.001,
        absolute_tolerance=0.0001,
    )

    assert 0.0 < maximum_error < 0.002
