from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


class TestLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def test_vlm_manager_validates_report_and_structured_inputs() -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    class Backend:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], dict]] = []

        def generate_report(self, images, context):
            self.calls.append((images, context))
            return f"report:{images[0]}:{context['site']}"

    backend = Backend()
    manager = object.__new__(VLMManager)
    manager.backend = backend
    manager.logger = SimpleNamespace(info=lambda *_args, **_kwargs: None)

    assert manager.generate_report([Path("frame.jpg")], {"site": "line-a"}) == "report:frame.jpg:line-a"
    assert backend.calls == [(["frame.jpg"], {"site": "line-a"})]

    with pytest.raises(ValueError, match="images"):
        manager.generate_report([], {"site": "line-a"})
    with pytest.raises(ValueError, match="context"):
        manager.generate_report(["frame.jpg"], None)
    with pytest.raises(ValueError, match="model_class"):
        manager.analyze_structured("frame.jpg", "inspect", model_class=None)


def test_position_3d_estimator_returns_safe_result_for_invalid_bbox_and_depth_map() -> None:
    from yolov8.utils.position_3d_estimator import CameraIntrinsics, Position3DEstimator

    estimator = Position3DEstimator(CameraIntrinsics.from_fov(60.0, width=64, height=48))

    invalid_bbox = estimator.bbox_to_3d(["bad", 0, 10, 10], np.ones((8, 8), dtype=np.float32))
    empty_depth = estimator.bbox_to_3d([0, 0, 4, 4], np.array([], dtype=np.float32))
    batched = estimator.batch_bbox_to_3d([{"bbox": [1, 1, 1, 4], "label": "flat"}], np.ones((8, 8), dtype=np.float32))

    assert invalid_bbox["depth"] == 0.0
    assert invalid_bbox["center_pixel"] == (0, 0)
    np.testing.assert_array_equal(invalid_bbox["position_3d"], np.zeros(3, dtype=np.float32))
    assert empty_depth["size_3d"] == (0.0, 0.0)
    assert batched[0]["depth"] == 0.0


def test_deployment_packager_rejects_unsafe_package_names() -> None:
    from yolov8.deployment.packaging_utils import DeploymentPackager

    assert DeploymentPackager._validate_package_name("  edge_pkg ") == "edge_pkg"

    for package_name in ["", ".", "..", "nested/pkg", r"nested\pkg", str(Path.cwd())]:
        with pytest.raises(ValueError, match="package_name"):
            DeploymentPackager._validate_package_name(package_name)


def test_voc_converter_skips_malformed_objects_and_invalid_boxes(tmp_path) -> None:
    from yolov8.data.voc_converter import VOCToYOLOConverter

    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(
        """
<annotation>
  <size><width>100</width><height>50</height></size>
  <object><name>person</name><bndbox><xmin>-10</xmin><ymin>5</ymin><xmax>50</xmax><ymax>25</ymax></bndbox></object>
  <object><name></name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
  <object><name>car</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
  <object><name>person</name></object>
  <object><name>person</name><bndbox><xmin>bad</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
  <object><name>person</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>1</xmax><ymax>4</ymax></bndbox></object>
</annotation>
""",
        encoding="utf-8",
    )
    converter = VOCToYOLOConverter(["person"])
    converter.logger = TestLogger()

    size, annotations = converter.parse_xml(str(xml_path))

    assert size == (100, 50)
    assert annotations == [(0, 0.25, 0.3, 0.5, 0.4)]
    assert len(converter.logger.warnings) == 5

    missing_size = tmp_path / "missing_size.xml"
    missing_size.write_text("<annotation></annotation>", encoding="utf-8")
    with pytest.raises(ValueError, match="missing image size"):
        converter.parse_xml(str(missing_size))


def test_resource_arbiter_clamps_thresholds_and_rejects_invalid_tasks() -> None:
    from yolov8.core.experimental.resource_arbiter import ResourceArbiter

    arbiter = ResourceArbiter(mem_threshold="nan", compute_threshold=2.0)
    assert arbiter.mem_threshold == 0.90
    assert arbiter.compute_threshold == 1.0

    with pytest.raises(ValueError, match="task_id"):
        arbiter.register_task("", priority=1, target_fps=10.0)
    with pytest.raises(ValueError, match="positive"):
        arbiter.register_task("bad-fps", priority=1, target_fps=0)
    with pytest.raises(ValueError, match="numeric"):
        arbiter.register_task("bad-priority", priority="high", target_fps=10.0)

    arbiter.register_task("camera-a", priority="2", target_fps="12.5")
    assert arbiter.tasks["camera-a"]["priority"] == 2
    assert arbiter.tasks["camera-a"]["target_fps"] == 12.5
