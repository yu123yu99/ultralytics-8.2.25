import pytest

from yolov8.models.yolov5 import autoshape, backend


def _invoke_backend():
    return backend.DetectMultiBackend_YOLOv5("missing.pt")


def _invoke_autoshape():
    return autoshape.AutoShape(object(), verbose=False)


def _invoke_detections():
    return autoshape.Detections([], [], [])


@pytest.mark.parametrize(
    ("module", "invoke"),
    [
        (backend, _invoke_backend),
        (autoshape, _invoke_autoshape),
        (autoshape, _invoke_detections),
    ],
)
def test_yolov5_compatibility_classes_fail_with_actionable_runtime_error(
    monkeypatch,
    module,
    invoke,
):
    import_error = ImportError("missing embedded YOLOv5 helpers")
    monkeypatch.setattr(module, "YOLOV5_AVAILABLE", False)
    monkeypatch.setattr(module, "_YOLOV5_IMPORT_ERROR", import_error)

    with pytest.raises(RuntimeError, match=r"legacy_runtime\.yolov5\.root") as raised:
        invoke()

    assert raised.value.__cause__ is import_error
    assert "missing embedded YOLOv5 helpers" in str(raised.value)
