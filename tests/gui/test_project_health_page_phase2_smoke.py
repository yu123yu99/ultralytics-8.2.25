from types import SimpleNamespace

from yolov8.gui.widgets import project_health_page as health_page_module
from yolov8.gui.widgets import project_health_page_checks as health_checks_module
from yolov8.gui.widgets import project_health_page_helpers as health_helpers_module


def _stub_results():
    return [
        health_helpers_module.HealthCheckResult(
            "Python 环境",
            health_checks_module.STATUS_OK,
            "解释器可用",
        ),
        health_helpers_module.HealthCheckResult(
            "CUDA 状态",
            health_checks_module.STATUS_WARN,
            "未检测到 CUDA",
            "如需 GPU 推理，请检查驱动。",
        ),
    ]


def _candidate(candidate_id: str, source_text: str, applied: bool = False):
    return SimpleNamespace(
        candidate_id=candidate_id,
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12 if candidate_id == "fix_1" else 24,
        source_text=source_text,
        suggested_text="开始导出" if candidate_id == "fix_1" else "压缩流程",
        english_terms=["Start", "Export"] if candidate_id == "fix_1" else ["Compression", "Pipeline"],
        confidence=0.95,
        applied=applied,
    )


def test_project_health_page_phase2_gui_fix_assistant(qtbot, monkeypatch, tmp_path):
    notifications = []
    state = [_candidate("fix_1", "Start Export"), _candidate("fix_2", "Compression Pipeline")]
    build_calls = []
    apply_calls = []

    def _clone_items():
        return [SimpleNamespace(**item.__dict__) for item in state]

    def _apply(project_root=None, candidate_ids=None):
        apply_calls.append(list(candidate_ids or []))
        updated = []
        for item in state:
            if item.candidate_id in set(candidate_ids or []):
                item.applied = True
                updated.append(SimpleNamespace(**item.__dict__))
        return updated

    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(health_page_module, "list_field_acceptance_reports", lambda project_root=None: [])
    monkeypatch.setattr(health_page_module, "build_gui_localization_fix_candidates", lambda project_root=None, new_files_only=False: build_calls.append(new_files_only) or _clone_items())
    monkeypatch.setattr(health_page_module, "list_gui_localization_fix_candidates", lambda project_root=None: _clone_items())
    monkeypatch.setattr(health_page_module, "apply_gui_localization_fix_candidates", _apply)
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._gui_fix_new_only_chk.text() == "仅扫描本次新增文件"
    assert page._gui_fix_select_all_btn.text() == "勾选全部未应用"
    assert page._gui_fix_apply_checked_btn.text() == "应用勾选项"

    page._gui_fix_new_only_chk.setChecked(True)
    page._build_gui_fix_candidates()

    assert build_calls[-1] is True
    assert page._gui_fix_table.rowCount() == 2
    assert page._gui_fix_table.item(0, 1).text() == "yolov8/gui/widgets/sample_page.py"

    page._select_all_pending_gui_fixes()
    checked = page._checked_gui_fix_candidate_ids()
    assert checked == ["fix_1", "fix_2"]

    page._apply_checked_gui_fixes()

    assert apply_calls[-1] == ["fix_1", "fix_2"]
    assert notifications[-1] == ("已应用 2 条勾选的中文化修复候选", "OK")
