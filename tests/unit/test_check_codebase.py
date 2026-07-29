from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_check_codebase_module():
    project_root = Path(__file__).resolve().parents[2]
    module_path = project_root / "support" / "scripts" / "check" / "check_codebase.py"
    spec = importlib.util.spec_from_file_location("support_check_codebase", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scan_boundary_excludes_generated_and_vendored_sources(tmp_path):
    checker = _load_check_codebase_module()
    package_root = tmp_path / "yolov8"
    package_root.mkdir()
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "bom_module.py").write_text("\ufeffVALUE = 1\n", encoding="utf-8")

    excluded_files = (
        tmp_path / "build" / "lib" / "broken.py",
        tmp_path / "runs" / "generated" / "broken.py",
        tmp_path / "tests" / "pytest_tmp" / "broken.py",
        package_root / "weights" / "hub" / "vendored.py",
    )
    for excluded_file in excluded_files:
        excluded_file.parent.mkdir(parents=True, exist_ok=True)
        excluded_file.write_text("    broken\n", encoding="utf-8")

    imported: list[str] = []
    result = checker.scan_directory(
        tmp_path,
        import_checker=lambda module_name: (imported.append(module_name) is None, None),
    )

    assert result["files_checked"] == 2
    assert result["modules_checked"] == 2
    assert result["syntax_errors"] == []
    assert result["import_errors"] == []
    assert result["module_name_conflicts"] == {}
    assert imported == ["yolov8", "yolov8.bom_module"]


def test_check_import_records_system_exit(monkeypatch):
    checker = _load_check_codebase_module()

    def _exit_on_import(_module_name):
        raise SystemExit(7)

    monkeypatch.setattr(checker.importlib, "import_module", _exit_on_import)

    success, error = checker.check_import("yolov8.exiting_module")

    assert success is False
    assert error == "SystemExit: 7"


def test_scan_reports_module_and_package_name_conflict(tmp_path):
    checker = _load_check_codebase_module()
    package_root = tmp_path / "yolov8"
    conflicting_package = package_root / "duplicate"
    conflicting_package.mkdir(parents=True)
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "duplicate.py").write_text("VALUE = 'module'\n", encoding="utf-8")
    (conflicting_package / "__init__.py").write_text(
        "VALUE = 'package'\n",
        encoding="utf-8",
    )

    result = checker.scan_directory(
        tmp_path,
        import_checker=lambda _module_name: (True, None),
    )

    conflicts = result["module_name_conflicts"]
    assert list(conflicts) == ["yolov8.duplicate"]
    assert {path.relative_to(tmp_path).as_posix() for path in conflicts["yolov8.duplicate"]} == {
        "yolov8/duplicate.py",
        "yolov8/duplicate/__init__.py",
    }
