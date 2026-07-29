from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import yolov8.utils.code_analyzer as analyzer_module
from yolov8.utils.code_analyzer import (
    CodeAnalyzer,
    analyze_codebase,
    generate_analysis_report,
)
from yolov8.utils.code_analyzer_config import (
    CONFIG_PREFIX,
    CodeAnalyzerSettings,
)
from yolov8.utils.code_analyzer_scan import (
    analyze_source_file,
    classify_module,
    is_test_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "default_root": "yolov8",
    "max_source_file_bytes": 2_000_000,
    "minimum_test_files": 10,
    "type_hint_target_ratio": 0.5,
    "config_usage_target_ratio": 0.3,
    "include_test_files": False,
}


def config(**overrides):
    return {CONFIG_PREFIX: {**BASE_CONFIG, **overrides}}


def settings(**overrides) -> CodeAnalyzerSettings:
    return replace(CodeAnalyzerSettings.from_config(config()), **overrides)


class FalseyLogger:
    def __init__(self) -> None:
        self.messages = []

    def __bool__(self) -> bool:
        return False

    def info(self, message, *args) -> None:
        self.messages.append(message % args if args else message)


def make_project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    package = project / "yolov8"
    for directory in (
        project / "docs",
        project / "tests",
        package / "utils",
        package / "core",
        package / "gui",
        package / "data",
        package / "deployment",
        package / "optimization",
        package / "tests",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    (project / "config.yaml").write_text("name: fixture\n")
    (project / "README.md").write_text("# Fixture\n")
    (project / "requirements.txt").write_text("pyyaml\n")
    (project / "tests" / "test_public.py").write_text("def test_ok():\n    pass\n")

    feature_source = '''"""Feature docs."""
import logging
from package import ConfigManager, ErrorHandler, init_common_modules

SETTING: int = 1

class Resource:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_statistics(self):
        return {}

    def reset_statistics(self):
        return None

async def create_feature(value: int, /, *items: str, flag: bool = False, **kwargs: int) -> str:
    try:
        logging.info("run")
    except ValueError:
        ErrorHandler()
    return str(value)
'''
    (package / "utils" / "feature.py").write_text(feature_source, encoding="utf-8")
    (package / "core" / "simple.py").write_text("value = 1\n", encoding="utf-8")
    (package / "gui" / "context.py").write_text(
        "def use_context(path):\n"
        "    with open(path) as stream:\n"
        "        return stream.read()\n",
        encoding="utf-8",
    )
    (package / "data" / "invalid.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )
    (package / "deployment" / "large.py").write_text(
        "payload = '" + ("x" * 1200) + "'\n",
        encoding="utf-8",
    )
    (package / "optimization" / "bom.py").write_bytes(
        b"\xef\xbb\xbfdef optimized() -> bool:\n    return True\n"
    )
    (package / "contest.py").write_text("def contest():\n    return True\n")
    (package / "test_helper.py").write_text("def helper():\n    return True\n")
    (package / "tests" / "test_inside.py").write_text(
        "def test_inside():\n    pass\n"
    )
    return project, package


def test_configuration_is_synchronized_and_default_settings_load() -> None:
    sections = []
    for relative_path in CONFIG_PATHS:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document[CONFIG_PREFIX])

    assert all(section == sections[0] for section in sections[1:])
    loaded = CodeAnalyzerSettings.from_config()
    assert loaded.default_root == Path("yolov8")
    assert loaded.include_test_files is False


def test_settings_support_dotted_mapping_and_keyword_getter() -> None:
    dotted = {
        f"{CONFIG_PREFIX}.{name}": value for name, value in BASE_CONFIG.items()
    }
    assert CodeAnalyzerSettings.from_config(dotted).minimum_test_files == 10

    class KeywordGetter:
        def get(self, key, *, default):
            return dotted.get(key, default)

    assert CodeAnalyzerSettings.from_config(
        KeywordGetter()
    ).max_source_file_bytes == 2_000_000


def test_settings_reject_missing_or_invalid_source() -> None:
    with pytest.raises(TypeError, match="provide get"):
        CodeAnalyzerSettings.from_config(object())
    with pytest.raises(ValueError, match="Missing"):
        CodeAnalyzerSettings.from_config({CONFIG_PREFIX: {}})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("default_root", "", "non-empty path"),
        ("max_source_file_bytes", True, "positive integer"),
        ("max_source_file_bytes", 0, "positive integer"),
        ("max_source_file_bytes", "bad", "positive integer"),
        ("max_source_file_bytes", float("inf"), "positive integer"),
        ("max_source_file_bytes", 1.5, "positive integer"),
        ("minimum_test_files", True, "non-negative integer"),
        ("minimum_test_files", -1, "non-negative integer"),
        ("minimum_test_files", "bad", "non-negative integer"),
        ("minimum_test_files", 1.5, "non-negative integer"),
        ("type_hint_target_ratio", True, "finite ratio"),
        ("type_hint_target_ratio", "bad", "finite ratio"),
        ("type_hint_target_ratio", float("nan"), "finite ratio"),
        ("type_hint_target_ratio", 1.1, "finite ratio"),
        ("config_usage_target_ratio", -0.1, "finite ratio"),
        ("include_test_files", "false", "boolean"),
    ],
)
def test_settings_reject_invalid_values(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        CodeAnalyzerSettings.from_config(config(**{field: value}))


def test_module_classification_and_test_file_detection(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert classify_module(root / "utils" / "x.py", root) == "utils"
    assert classify_module(root / "core" / "x.py", root) == "core"
    assert classify_module(root / "gui" / "x.py", root) == "gui"
    assert classify_module(root / "deployment" / "x.py", root) == "deployment"
    assert classify_module(root / "optimization" / "x.py", root) == "optimization"
    assert classify_module(root / "data" / "x.py", root) == "data"
    assert classify_module(root / "feature.py", root) == "other"
    assert classify_module(tmp_path.parent / "gui" / "outside.py", root) == "gui"

    assert is_test_file(root / "tests" / "sample.py", root)
    assert is_test_file(root / "test_sample.py", root)
    assert is_test_file(root / "sample_test.py", root)
    assert not is_test_file(root / "contest.py", root)
    assert not is_test_file(tmp_path.parent / "contest.py", root)


def test_source_scan_extracts_ast_features_and_accepts_bom(tmp_path) -> None:
    root = tmp_path / "root"
    source = root / "utils" / "feature.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(
        b"\xef\xbb\xbf"
        + b'''"""Docs."""
import logging
ConfigManager = object
error_handler = object
common_init = object

class C:
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def get_statistics(self): return {}
    def reset_statistics(self): return None

async def create_item(value: int, /, *args: str, **kwargs: int) -> str:
    try:
        logging.info("ok")
    except ValueError:
        error_handler()
    return str(value)
'''
    )

    result = analyze_source_file(source, root, max_source_file_bytes=10_000)

    assert result.parsed
    assert result.module_type == "utils"
    assert result.class_count == 1
    assert result.function_count == 5
    assert result.import_count == 1
    assert result.error_handling
    assert result.logging_usage
    assert result.docstrings
    assert result.type_hints
    assert result.context_managers
    assert result.statistics_tracking
    assert result.config_usage
    assert result.logger_usage
    assert result.error_handler_usage
    assert result.common_init_usage
    assert result.create_pattern
    assert result.issue is None


def test_source_scan_reports_metadata_size_decode_and_syntax_failures(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    stat_failure = root / "stat.py"
    stat_failure.write_text("value = 1\n")
    read_failure = root / "read.py"
    read_failure.write_text("value = 1\n")
    too_large = root / "large.py"
    too_large.write_text("x" * 20)
    invalid_encoding = root / "encoding.py"
    invalid_encoding.write_bytes(b"\xff\xfe")
    syntax_error = root / "syntax.py"
    syntax_error.write_text("def broken(:\n")

    real_stat = Path.stat
    real_read_bytes = Path.read_bytes

    def failing_stat(path, *args, **kwargs):
        if path == stat_failure:
            raise OSError("stat failed")
        return real_stat(path, *args, **kwargs)

    def failing_read(path):
        if path == read_failure:
            raise OSError("read failed")
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "stat", failing_stat)
    monkeypatch.setattr(Path, "read_bytes", failing_read)

    metadata = analyze_source_file(
        stat_failure, root, max_source_file_bytes=100
    )
    unreadable = analyze_source_file(
        read_failure, root, max_source_file_bytes=100
    )
    oversized = analyze_source_file(too_large, root, max_source_file_bytes=5)
    undecodable = analyze_source_file(
        invalid_encoding, root, max_source_file_bytes=100
    )
    invalid = analyze_source_file(
        syntax_error, root, max_source_file_bytes=100
    )

    assert metadata.issue["type"] == "read_error"
    assert "元数据" in metadata.issue["description"]
    assert unreadable.issue["type"] == "read_error"
    assert "UTF-8" in unreadable.issue["description"]
    assert oversized.issue["type"] == "source_too_large"
    assert undecodable.issue["type"] == "read_error"
    assert invalid.issue["type"] == "syntax_error"
    assert invalid.issue["line"] == 1
    assert invalid.line_count == 1


def test_analyzer_performs_one_scan_and_reports_real_failures(tmp_path) -> None:
    _, package = make_project(tmp_path)
    falsey_logger = FalseyLogger()
    instance = CodeAnalyzer(
        package,
        falsey_logger,
        settings=settings(
            max_source_file_bytes=800,
            minimum_test_files=2,
            type_hint_target_ratio=0.9,
            config_usage_target_ratio=0.9,
        ),
    )

    result = instance.analyze()

    assert instance.logger is falsey_logger
    assert falsey_logger.messages
    assert result["structure"]["total_files"] == 7
    assert result["structure"]["parsed_files"] == 5
    assert result["structure"]["failed_files"] == 2
    assert result["structure"]["modules"] == {
        "core": 1,
        "data": 1,
        "deployment": 1,
        "gui": 1,
        "optimization": 1,
        "other": 1,
        "utils": 1,
    }
    assert result["quality"]["analyzed_files"] == 5
    assert result["quality"]["type_hints"] == 2
    assert result["quality"]["context_managers"] == 2
    assert result["consistency"]["common_init_usage"] == 1
    assert {issue["type"] for issue in result["issues"]} == {
        "syntax_error",
        "source_too_large",
    }
    assert any("测试文件" in item for item in result["recommendations"])
    assert any("类型提示" in item for item in result["recommendations"])
    assert any("统一配置层" in item for item in result["recommendations"])
    assert any("common_init" in item for item in result["recommendations"])
    assert any("无法完成 AST" in item for item in result["recommendations"])
    assert result["completeness"]["test_file_count"] == 1
    assert result["completeness"]["test_coverage"] == 1


def test_analyzer_can_include_tests_and_returns_isolated_results(tmp_path) -> None:
    _, package = make_project(tmp_path)
    instance = CodeAnalyzer(
        package,
        settings=settings(
            max_source_file_bytes=10_000,
            include_test_files=True,
        ),
    )

    first = instance.analyze()
    first["structure"]["total_files"] = -1
    second_report = instance.generate_report()

    assert instance.analysis_results["structure"]["total_files"] == 9
    assert "总文件数: 9" in second_report
    assert "成功解析: 8" in second_report
    assert "## 5. 发现的问题" in second_report
    assert "invalid.py:1" in second_report
    assert instance._get_module_type(package / "utils" / "feature.py") == "utils"


def test_generate_report_analyzes_empty_tree_and_missing_artifacts(tmp_path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    instance = CodeAnalyzer(
        root,
        settings=settings(
            minimum_test_files=0,
            type_hint_target_ratio=0.0,
            config_usage_target_ratio=0.0,
        ),
    )

    report = instance.generate_report()
    results = instance.analysis_results

    assert results["structure"]["total_files"] == 0
    assert results["issues"][0]["type"] == "empty_source_tree"
    assert any("项目交付物" in item for item in results["recommendations"])
    assert "测试框架: NO" in report
    assert "成功解析: 0" in report
    assert "empty" in report


def test_no_recommendation_case_gets_explicit_normal_result(tmp_path) -> None:
    project, package = make_project(tmp_path)
    (package / "data" / "invalid.py").write_text("value: int = 1\n")
    (package / "deployment" / "large.py").write_text("value = 1\n")
    (package / "utils" / "feature.py").write_text(
        "from package import ConfigManager\nvalue: int = 1\n"
    )
    (package / "core" / "simple.py").write_text(
        "from package import ConfigManager\nvalue: int = 1\n"
    )
    (package / "gui" / "context.py").write_text(
        "from package import ConfigManager\nvalue: int = 1\n"
    )
    (package / "contest.py").write_text(
        "from package import ConfigManager\nvalue: int = 1\n"
    )
    (project / "tests" / "test_second.py").write_text("def test_ok(): pass\n")

    instance = CodeAnalyzer(
        package,
        settings=settings(
            minimum_test_files=0,
            type_hint_target_ratio=0.0,
            config_usage_target_ratio=0.0,
        ),
    )
    result = instance.analyze()
    report = instance.generate_report()

    assert result["issues"] == []
    assert result["recommendations"] == ["当前扫描范围未发现结构性改进项"]
    assert "## 6. 改进建议" in report


def test_constructor_rejects_invalid_roots(tmp_path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        CodeAnalyzer("", settings=settings())
    with pytest.raises(FileNotFoundError, match="does not exist"):
        CodeAnalyzer(tmp_path / "missing", settings=settings())
    file_path = tmp_path / "file.py"
    file_path.write_text("value = 1\n")
    with pytest.raises(NotADirectoryError, match="directory"):
        CodeAnalyzer(file_path, settings=settings())


def test_statistics_track_success_failure_and_reset(tmp_path, monkeypatch) -> None:
    _, package = make_project(tmp_path)
    instance = CodeAnalyzer(package, settings=settings(max_source_file_bytes=10_000))
    instance.analyze()

    def fail_scan():
        raise RuntimeError("scan failed")

    monkeypatch.setattr(instance, "_scan_files", fail_scan)
    with pytest.raises(RuntimeError, match="scan failed"):
        instance.analyze()

    statistics = instance.get_statistics()
    assert statistics["total_analyses"] == 2
    assert statistics["successful_analyses"] == 1
    assert statistics["failed_analyses"] == 1
    assert statistics["total_files_analyzed"] == 6
    assert statistics["last_analysis_duration_seconds"] >= 0
    assert statistics["analysis_success_rate"] == 0.5

    instance.reset_statistics()
    reset = instance.get_statistics()
    assert reset["total_analyses"] == 0
    assert reset["analysis_success_rate"] == 0.0
    assert reset["last_analysis_duration_seconds"] == 0.0


def test_facades_forward_dependencies_and_generate_report(tmp_path, monkeypatch) -> None:
    _, package = make_project(tmp_path)
    configured = settings(max_source_file_bytes=10_000)
    calls = []
    real_analyzer = analyzer_module.CodeAnalyzer

    class RecordingAnalyzer(real_analyzer):
        def __init__(self, root_dir, logger, config, *, settings):
            calls.append((root_dir, logger, config, settings))
            super().__init__(root_dir, logger, config, settings=settings)

    monkeypatch.setattr(analyzer_module, "CodeAnalyzer", RecordingAnalyzer)
    result = analyze_codebase(package, None, {"ignored": True}, settings=configured)
    report = generate_analysis_report(
        package,
        None,
        {"ignored": True},
        settings=configured,
    )

    assert result["structure"]["total_files"] == 7
    assert "代码库分析报告" in report
    assert len(calls) == 2
    assert all(call[0] == package for call in calls)
    assert all(call[3] is configured for call in calls)
