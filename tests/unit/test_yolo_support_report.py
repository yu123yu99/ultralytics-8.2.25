from pathlib import Path
from types import SimpleNamespace

from yolov8.utils import yolo_support_report as report_module
from yolov8.utils.yolo_legacy_runtime import LegacyRuntimeConditionSnapshot


class _ProfileStub:
    def __init__(
        self,
        version: str,
        task_label: str,
        enabled: set[str],
        reason: str = "",
        notes=None,
        family: str | None = None,
        task_type: str | None = None,
    ):
        self.family = family or version.strip().lower().replace("/", "_")
        self.version = version
        self.task_type = task_type or {
            "目标检测": "detect",
            "图像分类": "classify",
            "图像分割": "segment",
            "姿态估计": "pose",
            "旋转框": "obb",
        }.get(task_label, "")
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def test_build_yolo_support_report_markdown_contains_matrix_and_smoke(monkeypatch):
    monkeypatch.setattr(
        report_module,
        "build_yolo_support_matrix",
        lambda config=None: [
            _ProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            ),
            _ProfileStub(
                "YOLOv7",
                "图像分类",
                {"export"},
                reason="当前未检测到兼容的 cls/u7-cls 分类分支布局。",
            ),
        ],
    )
    monkeypatch.setattr(
        report_module,
        "list_legacy_runtime_condition_snapshots",
        lambda config=None, families=None: [
            LegacyRuntimeConditionSnapshot(
                family="yolov6",
                display_name="YOLOv6",
                runtime_root="D:/legacy/yolov6",
                runtime_available=True,
                detect_export_enabled=True,
                detect_export_reason="",
                classify_enabled=False,
                classify_reason="当前未检测到兼容的 cls/classify 分类分支布局。",
                segment_enabled=False,
                segment_reason="当前未检测到兼容的 yolov6-seg 分支布局。",
            )
        ],
    )
    markdown = report_module.build_yolo_support_report_markdown(
        ecosystem_results=[
            SimpleNamespace(
                display_name="YOLOX",
                predict_enabled=True,
                predict_count=3,
                predict_reason="",
                track_enabled=True,
                track_ids=[1, 2],
                track_reason="",
                export_enabled=True,
                export_format="onnx",
                export_output_path="D:/tmp/yolox.onnx",
                export_reason="",
            )
        ]
    )

    assert "# YOLO 支持现状报告" in markdown
    assert "## 当前机器 YOLOv4+ 支持清单" in markdown
    assert "| YOLO26 | 目标检测 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | - |" in markdown
    assert "## YOLOv6 / YOLOv7 条件接通说明" in markdown
    assert (
        "| YOLOv6 | 已就绪 | 支持 | 灰置 | 灰置 | D:/legacy/yolov6 | "
        "当前未检测到兼容的 cls/classify 分类分支布局。；当前未检测到兼容的 yolov6-seg 分支布局。 |"
    ) in markdown
    assert "## 支持矩阵" in markdown
    assert "| YOLO26 | 目标检测 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | 支持 | - |" in markdown
    assert "当前未检测到兼容的 cls/u7-cls 分类分支布局。" in markdown
    assert "## 外部生态能力 Smoke 台账" in markdown
    assert "YOLOX" in markdown
    assert "通过(3)" in markdown


def test_export_yolo_support_report_writes_markdown_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        report_module,
        "build_yolo_support_matrix",
        lambda config=None: [
            _ProfileStub("YOLO26", "目标检测", {"train", "validate", "predict", "export", "report", "leaderboard"})
        ],
    )
    monkeypatch.setattr(
        report_module,
        "list_legacy_runtime_condition_snapshots",
        lambda config=None, families=None: [],
    )

    output = report_module.export_yolo_support_report(project_root=tmp_path, ecosystem_results=[])

    assert output.is_file()
    assert output.parent == Path(tmp_path) / "runs" / "reports" / "support"
    text = output.read_text(encoding="utf-8")
    assert "# YOLO 支持现状报告" in text
    assert "## 当前机器 YOLOv4+ 支持清单" in text
    assert "## YOLOv6 / YOLOv7 条件接通说明" in text
    assert "当前尚未执行外部生态能力 Smoke" in text
