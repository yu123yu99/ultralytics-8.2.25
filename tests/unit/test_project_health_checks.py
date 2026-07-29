from datetime import datetime

from yolov8.gui.widgets import project_health_page_checks as health_checks_module
from yolov8.gui.widgets import project_health_page_field_checks as field_checks_module
from yolov8.gui.widgets.project_health_page_checks import (
    HealthCheckResult,
    STATUS_OK,
    STATUS_WARN,
    build_diagnostic_report,
    collect_field_diagnostics,
    collect_project_health,
    export_diagnostic_report,
    find_missing_config_paths,
    ignore_config_path_issue,
    repair_config_path,
)
from yolov8.utils.health_check import runtime_checks as runtime_checks_module


def test_project_health_report_is_chinese_markdown(tmp_path):
    results = [
        HealthCheckResult("Python 环境", STATUS_OK, "解释器可用"),
        HealthCheckResult("CUDA 状态", STATUS_WARN, "未检测到 CUDA", "检查驱动。"),
    ]

    report = build_diagnostic_report(
        results,
        checked_at=datetime(2026, 4, 20, 12, 0, 0),
        project_root=tmp_path,
    )

    assert report.startswith("# 项目健康诊断报告")
    assert "检测时间：2026-04-20 12:00:00" in report
    assert "正常：1" in report
    assert "提醒：1" in report
    assert "### 正常：Python 环境" in report
    assert "### 提醒：CUDA 状态" in report


def test_project_health_export_writes_markdown_report(tmp_path):
    results = [HealthCheckResult("配置文件", STATUS_OK, "可读取")]

    report_path = export_diagnostic_report(
        results,
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 12, 1, 2),
    )

    assert report_path.name == "project_health_20260420_120102.md"
    assert report_path.parent == tmp_path / "runs" / "reports" / "health"
    assert "配置文件" in report_path.read_text(encoding="utf-8")


def test_collect_project_health_reports_config_path_and_consistency_warnings(tmp_path):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nqt_api = pyside6\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.black]\nline-length = 120\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        """
gui:
  language: en_US
prediction:
  conf: 1.5
  iou: 0.45
  backend: tensorrt
  tensorrt:
    enabled: false
  model_path: missing.pt
model:
  paths:
    default: missing.pt
training:
  model_path: missing_train.pt
data:
  dataset_path: missing.yaml
  split:
    train_ratio: 0.7
    val_ratio: 0.2
    test_ratio: 0.2
""".strip(),
        encoding="utf-8",
    )

    results = collect_project_health(tmp_path)
    by_name = {result.name: result for result in results}

    assert by_name["配置路径"].status == STATUS_WARN
    assert "missing.pt" in by_name["配置路径"].detail
    assert by_name["配置一致性"].status == STATUS_WARN
    assert "en_US" in by_name["配置一致性"].detail
    assert "prediction.conf=1.5" in by_name["配置一致性"].detail


def test_collect_project_health_stops_between_checks(tmp_path, monkeypatch):
    stop_state = {"requested": False}
    later_calls = []

    def first_check(_root):
        stop_state["requested"] = True
        return HealthCheckResult("项目目录", STATUS_OK, "已检查")

    monkeypatch.setattr(
        health_checks_module,
        "_check_project_root",
        first_check,
    )
    monkeypatch.setattr(
        health_checks_module,
        "_check_python_environment",
        lambda: later_calls.append(True),
    )

    results = collect_project_health(
        tmp_path,
        stop_requested=lambda: stop_state["requested"],
    )

    assert [result.name for result in results] == ["项目目录"]
    assert later_calls == []


def test_text_integrity_check_reports_cooperative_cancellation(tmp_path):
    source_dir = tmp_path / "yolov8"
    source_dir.mkdir()
    (source_dir / "first.py").write_text("value = 1\n", encoding="utf-8")
    (source_dir / "second.py").write_text("value = 2\n", encoding="utf-8")
    interruption_checks = iter((False, True))

    result = runtime_checks_module._check_text_integrity(
        tmp_path,
        stop_requested=lambda: next(interruption_checks),
    )

    assert result.status == STATUS_WARN
    assert "检查已取消" in result.detail
    assert "已扫描 1 个文本文件" in result.detail


def test_collect_field_diagnostics_reports_core_device_checks(tmp_path, monkeypatch):
    (tmp_path / "yolov8" / "weights").mkdir(parents=True)
    (tmp_path / "yolov8" / "weights" / "custom_best.pt").write_bytes(b"model")
    (tmp_path / "config.yaml").write_text(
        """
prediction:
  model_path: yolov8/weights/custom_best.pt
api:
  port: 18181
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        health_checks_module,
        "_check_field_camera",
        lambda: HealthCheckResult("摄像头", STATUS_OK, "测试摄像头可用"),
    )
    monkeypatch.setattr(
        health_checks_module,
        "_check_cuda_runtime",
        lambda: HealthCheckResult("CUDA 状态", STATUS_WARN, "测试环境未启用 CUDA", "实机启用时再确认驱动"),
    )
    monkeypatch.setattr(
        health_checks_module,
        "_check_configured_stream_sources",
        lambda root: HealthCheckResult("真实流验证", STATUS_OK, "测试流可用"),
    )
    monkeypatch.setattr(health_checks_module, "_is_port_available", lambda port: True)

    results = collect_field_diagnostics(tmp_path)
    by_name = {result.name: result for result in results}

    assert set(by_name) == {
        "摄像头",
        "真实流验证",
        "模型文件",
        "CUDA 状态",
        "磁盘空间",
        "配置文件",
        "端口占用",
        "读写权限",
    }
    assert by_name["模型文件"].status == STATUS_OK
    assert by_name["配置文件"].status == STATUS_OK
    assert by_name["端口占用"].status == STATUS_OK
    assert by_name["读写权限"].status == STATUS_OK


def test_configured_stream_sources_warn_when_no_targets(tmp_path):
    (tmp_path / "config.yaml").write_text("hardware_validation:\n  camera_sources: []\n  rtsp_urls: []\n", encoding="utf-8")

    result = field_checks_module._check_configured_stream_sources(tmp_path)

    assert result.name == "真实流验证"
    assert result.status == STATUS_WARN
    assert "未配置" in result.detail


def test_configured_stream_sources_reports_validation_failures(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(
        """
hardware_validation:
  camera_sources: ["0"]
  timeout_sec: 0.1
  min_frames: 1
  fps_target: 15
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        field_checks_module,
        "validate_configured_stream_sources",
        lambda config: [
            type(
                "_Result",
                (),
                {
                    "ok": False,
                    "label": "camera:0",
                    "source": "0",
                    "frames_seen": 0,
                    "error": "no frame",
                },
            )()
        ],
    )

    result = field_checks_module._check_configured_stream_sources(tmp_path)

    assert result.status == STATUS_WARN
    assert "camera:0" in result.detail
    assert "no frame" in result.detail


def test_config_path_repair_writes_relative_path(tmp_path):
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    selected_model = tmp_path / "yolov8" / "weights" / "midas_v31.pt"
    selected_model.parent.mkdir(parents=True)
    selected_model.write_text("stub", encoding="utf-8")

    issues = find_missing_config_paths(tmp_path)
    assert len(issues) == 1
    assert issues[0].label == "深度模型"
    assert issues[0].dotted_key == "vision.depth.model_path"

    stored_path = repair_config_path(issues[0].dotted_key, selected_model, tmp_path)

    assert stored_path == "yolov8/weights/midas_v31.pt"
    assert find_missing_config_paths(tmp_path) == []
    assert "model_path: yolov8/weights/midas_v31.pt" in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_config_path_issue_can_be_ignored(tmp_path):
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )

    issues = find_missing_config_paths(tmp_path)
    assert len(issues) == 1

    ignored = ignore_config_path_issue(issues[0].dotted_key, tmp_path)

    assert ignored == ["vision.depth.model_path"]
    assert find_missing_config_paths(tmp_path) == []
    assert find_missing_config_paths(tmp_path, include_ignored=True)[0].dotted_key == "vision.depth.model_path"


def test_optional_depth_model_does_not_warn_when_core_paths_are_valid(tmp_path):
    model_path = tmp_path / "yolov8" / "weights" / "yolov8m.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"model")
    (tmp_path / "config.yaml").write_text(
        """
prediction:
  model_path: yolov8/weights/yolov8m.pt
vision:
  depth:
    model_path: yolov8/weights/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )

    result = health_checks_module._check_config_paths(tmp_path)

    assert result.status == STATUS_OK
    assert "可选能力未启用：深度模型" in result.detail
    assert "不影响目标检测、训练与评估" in result.detail


def test_optional_depth_model_alone_does_not_satisfy_core_path_health(tmp_path):
    depth_path = tmp_path / "yolov8" / "weights" / "midas.pt"
    depth_path.parent.mkdir(parents=True)
    depth_path.write_bytes(b"depth-model")
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: yolov8/weights/midas.pt
""".strip(),
        encoding="utf-8",
    )

    result = health_checks_module._check_config_paths(tmp_path)

    assert result.status == STATUS_WARN
    assert "未发现可验证的配置路径" in result.detail
    assert "已启用可选能力：深度模型" in result.detail
