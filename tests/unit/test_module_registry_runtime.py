from __future__ import annotations

import ast
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest
import yaml

import yolov8.utils.model.module_registry_reporting as reporting_module
import yolov8.utils.model.module_registry_scanner as scanner_module
from yolov8.utils.model.module_analyzer import (
    ModuleAnalysisError,
    ModuleAnalyzer,
)
from yolov8.utils.model.module_registry import (
    DuplicationReport,
    FunctionInfo,
    ModuleInfo,
    ModuleNameCollisionError,
    ModuleRegistry,
    ModuleRegistrySettings,
)


def _write_python(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_registry_config_is_synchronized_across_runtime_copies() -> None:
    root = Path(__file__).resolve().parents[2]
    sections = []
    for relative_path in (
        "config.yaml",
        "yolov8/config/default_config.yaml",
        "yolov8/config.yaml",
    ):
        payload = yaml.safe_load((root / relative_path).read_text(encoding="utf-8"))
        sections.append(payload["module_registry"])

    assert sections[0] == sections[1] == sections[2]
    assert ModuleRegistrySettings.from_config(
        {"module_registry": sections[0]}
    ).exclude_patterns == (
        "__pycache__",
        ".git",
        ".pytest_cache",
        "test_*",
    )


def test_settings_accept_config_objects_and_validate_values() -> None:
    class ConfigObject:
        def get(self, key: str, default=None):
            assert key == "module_registry"
            return {
                "exclude_patterns": ["generated_*"],
                "duplicate_similarity_threshold": 0.9,
                "minimum_duplicates": 3,
                "high_complexity_threshold": 7,
                "body_similarity_weight": 3,
                "signature_similarity_weight": 1,
                "complexity_similarity_weight": 0,
            }

    settings = ModuleRegistrySettings.from_config(ConfigObject())
    assert settings.exclude_patterns == ("generated_*",)
    assert settings.duplicate_similarity_threshold == 0.9
    assert settings.minimum_duplicates == 3
    assert settings.high_complexity_threshold == 7

    with pytest.raises(ValueError, match="不能同时"):
        ModuleRegistry(settings, config={})
    with pytest.raises(TypeError, match="映射"):
        ModuleRegistrySettings.from_config(object())
    with pytest.raises(TypeError, match="配置节"):
        ModuleRegistrySettings.from_config({"module_registry": []})
    assert (
        ModuleRegistrySettings.from_config({"module_registry": None})
        == ModuleRegistrySettings()
    )


@pytest.mark.parametrize(
    ("kwargs", "error_type"),
    [
        ({"exclude_patterns": "test_*"}, TypeError),
        ({"exclude_patterns": [""]}, ValueError),
        ({"duplicate_similarity_threshold": 1.1}, ValueError),
        ({"minimum_duplicates": 1}, ValueError),
        ({"high_complexity_threshold": 0}, ValueError),
        ({"body_similarity_weight": -1}, ValueError),
        (
            {
                "body_similarity_weight": 0,
                "signature_similarity_weight": 0,
                "complexity_similarity_weight": 0,
            },
            ValueError,
        ),
    ],
)
def test_settings_reject_invalid_values(
    kwargs: dict[str, object],
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        ModuleRegistrySettings(**kwargs)


def test_analyzer_handles_declared_encoding_async_signatures_and_complexity(
    tmp_path: Path,
) -> None:
    source = '''# -*- coding: cp1252 -*-
"""café module"""
import os.path
from . import helper
from ..core import tool

class Demo:
    pass

async def run(a: int, /, b=1, *args: str, c: bool=True, **kwargs) -> str:
    if a and b:
        values = [item async for item in args if item]
    try:
        match c:
            case True:
                return "yes"
            case _:
                return "no"
    except ValueError:
        return "error"
    def nested():
        if values:
            return 1
    return ""
'''
    path = tmp_path / "encoded.py"
    path.write_bytes(source.encode("cp1252"))
    analyzer = ModuleAnalyzer()

    functions, classes, dependencies, imports, lines = analyzer.analyze_file(path)

    run = next(function for function in functions if function.name == "run")
    assert run.signature == (
        "run(a: int, /, b=1, *args: str, c: bool=True, **kwargs) -> str"
    )
    assert run.is_async is True
    assert run.complexity == 8
    assert run.lines_of_code > 1
    assert classes == ["Demo"]
    assert dependencies == {"os.path", ".helper", "..core"}
    assert imports == dependencies
    assert lines > 10
    assert analyzer.get_module_description(path) == "café module"

    analyzer.clear_cache(path)
    assert analyzer.get_module_description(path) == ""
    analyzer.analyze_file(path)
    analyzer.clear_cache()
    assert analyzer.ast_cache == {}


def test_analyzer_rejects_missing_and_invalid_python(tmp_path: Path) -> None:
    analyzer = ModuleAnalyzer()
    invalid = _write_python(tmp_path / "invalid.py", "def broken(:\n")

    with pytest.raises(ModuleAnalysisError, match="无法分析"):
        analyzer.analyze_file(invalid)
    with pytest.raises(ModuleAnalysisError, match="无法分析"):
        analyzer.analyze_file(tmp_path / "missing.py")


def test_complexity_covers_sync_loops_expressions_and_nested_scopes() -> None:
    node = ast.parse(
        """
def calculate(items):
    for item in items:
        while item:
            item = item - 1 if item > 0 else 0
    helper = lambda value: value if value else 0
    class Inner:
        def method(self):
            if self:
                return True
    async def nested_async():
        if items:
            return True
    return item
"""
    ).body[0]
    assert ModuleAnalyzer._calculate_complexity(node) == 4

    async_node = ast.parse(
        """
async def consume(stream):
    async for item in stream:
        yield item
"""
    ).body[0]
    assert ModuleAnalyzer._calculate_complexity(async_node) == 2


def test_signature_fallback_and_function_span(monkeypatch: pytest.MonkeyPatch) -> None:
    node = ast.parse("def sample(first, second=2):\n    return first\n").body[0]

    def fail_unparse(_node):
        raise AttributeError("unparse unavailable")

    monkeypatch.setattr(ast, "unparse", fail_unparse)
    assert ModuleAnalyzer._get_function_signature(node) == "sample(first, second)"

    info = FunctionInfo("sample", "sample()", None, 4, end_line_number=7)
    assert info.lines_of_code == 4
    assert FunctionInfo("single", "single()", None, 2).lines_of_code == 1


def test_module_info_metadata_handles_existing_missing_and_explicit_paths(
    tmp_path: Path,
) -> None:
    path = _write_python(tmp_path / "metadata.py", "value = 1\n")
    discovered = ModuleInfo("metadata", str(path))
    assert discovered.last_modified is not None
    assert discovered.file_size == path.stat().st_size

    missing = ModuleInfo("missing", str(tmp_path / "missing.py"))
    assert missing.last_modified is None
    assert missing.file_size == 0

    explicit_time = datetime(2025, 1, 1)
    explicit = ModuleInfo(
        "explicit",
        str(path),
        last_modified=explicit_time,
        file_size=123,
    )
    assert explicit.last_modified is explicit_time
    assert explicit.file_size == 123


def test_scan_detects_same_metadata_changes_and_rebuilds_indexes(
    tmp_path: Path,
) -> None:
    path = _write_python(
        tmp_path / "sample.py",
        "import os\n\ndef old():\n    return 1\n",
    )
    registry = ModuleRegistry()
    assert set(registry.scan_modules(tmp_path, exclude_patterns=[])) == {"sample"}
    assert registry.scan_modules(tmp_path, exclude_patterns=[]) == {}
    assert registry._should_skip_scan(path) is True

    stat_result = path.stat()
    _write_python(
        path,
        "import sys\n\ndef new():\n    return 2\n",
    )
    os.utime(path, ns=(stat_result.st_atime_ns, stat_result.st_mtime_ns))

    assert set(registry.scan_modules(tmp_path, exclude_patterns=[])) == {"sample"}
    assert "old" not in registry.function_map
    assert registry.function_map["new"] == ["sample"]
    assert "sample" not in registry.reverse_dependency_graph.get("os", set())
    assert registry.reverse_dependency_graph["sys"] == {"sample"}
    assert set(
        registry.scan_modules(tmp_path, exclude_patterns=[], force_rescan=True)
    ) == {"sample"}

    path.unlink()
    assert registry.scan_modules(tmp_path, exclude_patterns=[]) == {}
    assert "sample" not in registry.modules
    assert registry._should_skip_scan(path) is False


def test_exclusion_globs_are_real_globs_and_empty_list_disables_them(
    tmp_path: Path,
) -> None:
    _write_python(tmp_path / "__init__.py", '"""package"""\n')
    _write_python(tmp_path / "keep.py", "def keep():\n    pass\n")
    _write_python(tmp_path / "test_hidden.py", "def hidden():\n    pass\n")
    _write_python(tmp_path / "__private.py", "def private():\n    pass\n")
    _write_python(tmp_path / "nested" / "skip_me.py", "def skip():\n    pass\n")

    default_modules = ModuleRegistry().scan_modules(
        tmp_path,
        exclude_patterns=["test_*", "nested/*.py"],
    )
    assert f"{tmp_path.name}.test_hidden" not in default_modules
    assert f"{tmp_path.name}.nested.skip_me" not in default_modules
    assert f"{tmp_path.name}.__private" not in default_modules
    assert f"{tmp_path.name}.keep" in default_modules
    assert tmp_path.name in default_modules

    all_modules = ModuleRegistry().scan_modules(tmp_path, exclude_patterns=[])
    assert f"{tmp_path.name}.test_hidden" in all_modules
    assert f"{tmp_path.name}.nested.skip_me" in all_modules


def test_package_names_and_relative_dependencies_are_resolved(
    tmp_path: Path,
) -> None:
    package = tmp_path / "pkg"
    _write_python(
        package / "__init__.py",
        "from .helper import value\n",
    )
    _write_python(package / "helper.py", "value = 1\n")
    _write_python(
        package / "sub" / "mod.py",
        "from ..helper import value\nfrom . import sibling\n",
    )
    _write_python(package / "sub" / "sibling.py", "value = 2\n")

    registry = ModuleRegistry()
    modules = registry.scan_modules(package, exclude_patterns=[])

    assert set(modules) == {
        "pkg",
        "pkg.helper",
        "pkg.sub.mod",
        "pkg.sub.sibling",
    }
    assert modules["pkg"].dependencies == {"pkg.helper"}
    assert modules["pkg.sub.mod"].dependencies == {
        "pkg.helper",
        "pkg.sub.sibling",
    }
    assert registry.reverse_dependency_graph["pkg.helper"] == {
        "pkg",
        "pkg.sub.mod",
    }


def test_invalid_source_is_removed_reported_and_retried(tmp_path: Path) -> None:
    source = _write_python(tmp_path / "plugin.py", "def ready():\n    return True\n")
    registry = ModuleRegistry()
    registry.scan_modules(tmp_path, exclude_patterns=[])
    assert "plugin" in registry.modules

    _write_python(source, "def broken(:\n")
    assert registry.scan_modules(tmp_path, exclude_patterns=[]) == {}
    assert "plugin" not in registry.modules
    assert registry.last_scan_errors[str(source.resolve())].error_type == (
        "ModuleAnalysisError"
    )

    _write_python(source, "def recovered():\n    return True\n")
    assert "plugin" in registry.scan_modules(tmp_path, exclude_patterns=[])
    assert registry.last_scan_errors == {}


def test_missing_root_and_file_root_prune_or_report(tmp_path: Path) -> None:
    package = tmp_path / "source"
    _write_python(package / "module.py", "value = 1\n")
    registry = ModuleRegistry()
    registry.scan_modules(package, exclude_patterns=[])
    assert "module" in registry.modules

    shutil.rmtree(package)
    registry.scan_modules(package, exclude_patterns=[])
    assert registry.modules == {}

    file_root = _write_python(tmp_path / "not_a_directory.py", "value = 1\n")
    registry.scan_modules(file_root, exclude_patterns=[])
    error = registry.last_scan_errors[str(file_root.resolve())]
    assert error.error_type == "NotADirectoryError"


def test_scan_rejects_invalid_root_inputs(tmp_path: Path) -> None:
    registry = ModuleRegistry()
    assert registry._normalize_roots([tmp_path, tmp_path]) == [tmp_path.resolve()]
    with pytest.raises(TypeError, match="路径或路径序列"):
        registry.scan_modules(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="每一项"):
        registry.scan_modules([tmp_path, 123])  # type: ignore[list-item]


def test_candidate_collection_records_discovery_errors_and_runtime_noise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "source"
    _write_python(root / "valid.py", "value = 1\n")
    _write_python(root / ".git" / "noise.py", "value = 2\n")
    registry = ModuleRegistry()

    modules = registry.scan_modules(root, exclude_patterns=[])
    assert set(modules) == {"valid"}

    original_rglob = Path.rglob

    def fail_rglob(self: Path, pattern: str):
        if self == root.resolve():
            raise OSError("directory unavailable")
        return original_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", fail_rglob)
    assert registry.scan_modules(root, exclude_patterns=[]) == {}
    assert registry.last_scan_errors[str(root.resolve())].error_type == "OSError"
    assert set(registry.modules) == {"valid"}


def test_candidate_resolution_error_is_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "source"
    broken = _write_python(root / "broken.py", "value = 1\n")
    original_resolve = Path.resolve

    def selective_resolve(self: Path, *args, **kwargs):
        if self == broken and kwargs.get("strict") is True:
            raise OSError("cannot resolve")
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", selective_resolve)
    registry = ModuleRegistry()
    assert registry.scan_modules(root, exclude_patterns=[]) == {}
    assert registry.last_scan_errors[str(broken)].error_type == "OSError"


def test_module_name_collisions_do_not_partially_commit(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_python(first / "same.py", "def first():\n    pass\n")
    _write_python(second / "same.py", "def second():\n    pass\n")
    registry = ModuleRegistry()
    registry.scan_modules(first, exclude_patterns=[])
    before = dict(registry.modules)

    with pytest.raises(ModuleNameCollisionError, match="模块名冲突"):
        registry.scan_modules([first, second], exclude_patterns=[])
    assert registry.modules == before
    assert registry.function_map == {"first": ["same"]}


def test_overlapping_roots_and_file_package_collision_are_rejected(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    _write_python(child / "item.py", "value = 1\n")
    with pytest.raises(ModuleNameCollisionError, match="重复收集"):
        ModuleRegistry().scan_modules([parent, child], exclude_patterns=[])

    collision_root = tmp_path / "collision"
    _write_python(collision_root / "thing.py", "value = 1\n")
    _write_python(collision_root / "thing" / "__init__.py", "value = 2\n")
    with pytest.raises(ModuleNameCollisionError, match="模块名冲突"):
        ModuleRegistry().scan_modules(collision_root, exclude_patterns=[])


def test_sequential_root_collisions_cover_registered_path_and_name(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    _write_python(child / "item.py", "value = 1\n")
    registry = ModuleRegistry()
    registry.scan_modules(parent, exclude_patterns=[])
    with pytest.raises(ModuleNameCollisionError, match="已注册"):
        registry.scan_modules(child, exclude_patterns=[])

    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_python(first / "same.py", "value = 1\n")
    _write_python(second / "same.py", "value = 2\n")
    names = ModuleRegistry()
    names.scan_modules(first, exclude_patterns=[])
    with pytest.raises(ModuleNameCollisionError, match="模块名冲突"):
        names.scan_modules(second, exclude_patterns=[])


def test_file_change_during_analysis_is_discarded(tmp_path: Path) -> None:
    path = _write_python(tmp_path / "moving.py", "value = 1\n")

    class MutatingAnalyzer(ModuleAnalyzer):
        def analyze_file(self, file_path):
            result = super().analyze_file(file_path)
            Path(file_path).write_text("value = 2\n", encoding="utf-8")
            return result

    registry = ModuleRegistry(analyzer=MutatingAnalyzer())
    assert registry.scan_modules(tmp_path, exclude_patterns=[]) == {}
    assert registry.modules == {}
    assert registry.last_scan_errors[str(path.resolve())].error_type == (
        "ModuleAnalysisError"
    )


def test_fingerprint_failure_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write_python(tmp_path / "denied.py", "value = 1\n")

    def deny_hash(_path):
        raise PermissionError("denied")

    monkeypatch.setattr(scanner_module, "hash_file", deny_hash)
    registry = ModuleRegistry()
    assert registry.scan_modules(tmp_path, exclude_patterns=[]) == {}
    assert registry.last_scan_errors[str(path.resolve())].error_type == (
        "PermissionError"
    )


def test_concurrent_scans_leave_one_consistent_index(tmp_path: Path) -> None:
    for index in range(8):
        _write_python(
            tmp_path / f"module_{index}.py",
            f"import os\n\ndef shared_{index}():\n    return {index}\n",
        )
    registry = ModuleRegistry()
    barrier = threading.Barrier(8)

    def scan(index: int) -> int:
        barrier.wait()
        return len(
            registry.scan_modules(
                tmp_path,
                exclude_patterns=[],
                force_rescan=index % 2 == 0,
            )
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        counts = list(executor.map(scan, range(8)))

    assert max(counts) == 8
    assert len(registry.modules) == 8
    assert all(len(modules) == 1 for modules in registry.function_map.values())
    assert registry.reverse_dependency_graph["os"] == set(registry.modules)


def test_remove_and_clear_release_all_derived_state(tmp_path: Path) -> None:
    _write_python(tmp_path / "one.py", "import os\n\ndef one():\n    pass\n")
    _write_python(tmp_path / "two.py", "def two():\n    pass\n")
    registry = ModuleRegistry()
    registry.scan_modules(tmp_path, exclude_patterns=[])

    assert registry.remove_module("missing") is False
    assert registry.remove_module("one") is True
    assert "one" not in registry.modules
    assert "one" not in registry.function_map
    assert "one" not in registry.reverse_dependency_graph.get("os", set())

    registry.clear()
    assert registry.modules == {}
    assert registry.function_map == {}
    assert registry.dependency_graph == {}
    assert registry.reverse_dependency_graph == {}
    assert registry.analyzer.ast_cache == {}


def test_duplicate_detection_uses_implementation_and_separates_components(
    tmp_path: Path,
) -> None:
    _write_python(
        tmp_path / "a.py",
        "def process(value):\n    return value + 1\n",
    )
    _write_python(
        tmp_path / "b.py",
        "def process(value):\n    return value + 1\n",
    )
    _write_python(
        tmp_path / "unrelated.py",
        "def process(value):\n    raise RuntimeError(value)\n",
    )
    registry = ModuleRegistry()
    registry.scan_modules(tmp_path, exclude_patterns=[])

    reports = registry.find_duplicate_functions()

    assert len(reports) == 1
    assert reports[0].modules == ["a", "b"]
    assert reports[0].similarity_score == 1.0
    assert reports[0].impact_analysis["duplicate_lines"] == 4
    assert "unrelated" not in reports[0].modules


def test_similarity_and_duplicate_threshold_validation() -> None:
    registry = ModuleRegistry()
    first = FunctionInfo(
        "same",
        "same(value)",
        None,
        1,
        complexity=1,
        hash_value="first",
        normalized_source="return value + 1",
    )
    second = FunctionInfo(
        "same",
        "same(value)",
        None,
        1,
        complexity=2,
        hash_value="second",
        normalized_source="raise RuntimeError(value)",
    )

    score = registry._calculate_function_similarity(
        [("first", first), ("second", second)]
    )
    assert 0 < next(iter(score.values())) < 0.8
    assert registry._calculate_function_similarity([]) == {}
    assert registry._calculate_function_similarity([("first", first)]) == {}
    empty_source_first = FunctionInfo(
        "same",
        "same()",
        None,
        1,
        hash_value="one",
    )
    empty_source_second = FunctionInfo(
        "same",
        "same()",
        None,
        1,
        hash_value="two",
    )
    assert registry._function_similarity(
        empty_source_first,
        empty_source_second,
    ) == pytest.approx(0.25)
    assert (
        registry._calculate_module_pair_similarities(
            [
                ("same_module", first),
                ("same_module", second),
            ]
        )
        == {}
    )
    with pytest.raises(ValueError, match="similarity_threshold"):
        registry.find_duplicate_functions(1.1)
    with pytest.raises(ValueError, match="min_duplicates"):
        registry.suggest_consolidation(1)


def test_similarity_components_and_stale_manual_indexes_are_tolerated() -> None:
    components = ModuleRegistry._similarity_components(
        ["a", "b", "c", "isolated"],
        {
            ("a", "b"): 1.0,
            ("b", "c"): 1.0,
            ("a", "c"): 1.0,
        },
        0.8,
    )
    assert components == [["a", "b", "c"]]

    registry = ModuleRegistry()
    registry.function_map["unique"] = ["only"]
    assert registry.find_duplicate_functions() == []
    registry.function_map["stale"] = ["missing", "also_missing"]
    assert registry.find_duplicate_functions() == []
    impact = registry._analyze_duplication_impact(
        ["missing"],
        "stale",
    )
    assert impact["duplicate_lines"] == 0
    assert registry._select_consolidation_target(["missing", "other"]) == "missing"


def test_consolidation_selects_used_target_and_detects_transitive_cycles(
    tmp_path: Path,
) -> None:
    _write_python(tmp_path / "a.py", "def shared():\n    return 1\n")
    _write_python(tmp_path / "b.py", "def shared():\n    return 1\n")
    registry = ModuleRegistry()
    registry.scan_modules(tmp_path, exclude_patterns=[])
    registry.modules["b"].usage_count = 5
    registry.dependency_graph.update(
        {
            "a": {"middle"},
            "middle": {"b"},
            "b": set(),
        }
    )

    suggestions = registry.suggest_consolidation()

    assert len(suggestions) == 1
    assert suggestions[0].target_module == "b"
    assert suggestions[0].source_modules == ["a"]
    assert suggestions[0].functions_to_move == ["shared"]
    assert "Potential circular dependency risk" in suggestions[0].potential_issues


def test_effort_risk_benefits_and_recommendation_branches() -> None:
    registry = ModuleRegistry()
    assert registry._assess_consolidation_effort("target", ["source"], ["f"]) == (
        "LOW",
        "LOW",
    )

    registry.reverse_dependency_graph["source"] = {
        f"dependent_{index}" for index in range(12)
    }
    effort, risk = registry._assess_consolidation_effort(
        "target",
        ["source"],
        [f"function_{index}" for index in range(9)],
    )
    assert (effort, risk) == ("HIGH", "HIGH")
    registry.reverse_dependency_graph["source"] = {
        f"dependent_{index}" for index in range(6)
    }
    assert registry._assess_consolidation_effort(
        "target",
        ["source"],
        ["one", "two", "three", "four"],
    ) == ("MEDIUM", "MEDIUM")

    sources = [f"source_{index}" for index in range(6)]
    registry.reverse_dependency_graph.update({source: {"a", "b"} for source in sources})
    registry.dependency_graph["target"] = {"middle"}
    registry.dependency_graph["middle"] = {sources[0]}
    benefits, issues = registry._analyze_consolidation_benefits_risks(
        "target",
        sources,
        ["one", "two"],
    )
    assert benefits[0] == "Eliminate 2 duplicate functions"
    assert "High number of dependent modules (12)" in issues
    assert "Many source modules involved (6)" in issues
    assert "Potential circular dependency risk" in issues
    assert "CONSOLIDATE" in registry._generate_duplication_recommendation(
        "f", ["a", "b"], 0.95, {}
    )
    assert "REVIEW" in registry._generate_duplication_recommendation(
        "f", ["a", "b"], 0.8, {}
    )
    assert "MONITOR" in registry._generate_duplication_recommendation(
        "f", ["a", "b"], 0.7, {}
    )
    registry.dependency_graph = {"left": {"right"}, "right": {"left"}}
    assert registry._has_dependency_path("left", "missing") is False
    registry.dependency_graph = {
        "start": ["shared", "branch"],  # type: ignore[dict-item]
        "branch": {"shared"},
        "shared": set(),
    }
    assert registry._has_dependency_path("start", "missing") is False


def test_suggestion_minimum_filter_and_empty_source_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ModuleRegistry()
    two_modules = DuplicationReport("f", ["a", "b"], 1.0, "", {})
    monkeypatch.setattr(
        registry,
        "find_duplicate_functions",
        lambda: [two_modules],
    )
    assert registry.suggest_consolidation(3) == []

    one_module = DuplicationReport("f", ["a", "a"], 1.0, "", {})
    monkeypatch.setattr(
        registry,
        "find_duplicate_functions",
        lambda: [one_module],
    )
    assert registry.suggest_consolidation(1 + 1) == []


def test_stats_and_atomic_report_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_python(
        tmp_path / "a.py",
        '"""documented"""\n\ndef shared(value):\n    if value:\n        return 1\n    return 0\n',
    )
    _write_python(
        tmp_path / "b.py",
        "def shared(value):\n    if value:\n        return 1\n    return 0\n",
    )
    settings = ModuleRegistrySettings(high_complexity_threshold=1)
    registry = ModuleRegistry(settings)
    registry.scan_modules(tmp_path, exclude_patterns=[])

    stats = registry.get_module_stats()
    assert stats["total_modules"] == 2
    assert stats["total_functions"] == 2
    assert stats["duplicate_functions"] == 1
    assert stats["high_complexity_functions"] == 2
    assert stats["modules_with_no_docs"] == 1

    output = tmp_path / "reports" / "modules.json"
    registry.export_report(output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["stats"]["total_modules"] == 2
    assert list(report["modules"]) == ["a", "b"]
    assert report["duplicates"][0]["modules"] == ["a", "b"]

    monkeypatch.setattr(reporting_module, "atomic_write", lambda *_a, **_k: False)
    with pytest.raises(OSError, match="写入失败"):
        registry.export_report(tmp_path / "failed.json")


def test_empty_stats_and_scan_error_report_are_serialized(tmp_path: Path) -> None:
    registry = ModuleRegistry()
    assert registry.get_module_stats()["average_complexity"] == 0

    invalid = _write_python(tmp_path / "invalid.py", "def broken(:\n")
    registry.scan_modules(tmp_path, exclude_patterns=[])
    output = tmp_path / "errors.json"
    registry.export_report(output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["scan_errors"] == [
        {
            "path": str(invalid.resolve()),
            "error_type": "ModuleAnalysisError",
            "message": registry.last_scan_errors[str(invalid.resolve())].message,
        }
    ]


def test_dependency_resolution_and_root_init_fallback(tmp_path: Path) -> None:
    init_file = _write_python(tmp_path / "__init__.py", "value = 1\n")
    assert (
        ModuleRegistry._get_module_name(
            init_file,
            tmp_path,
            root_is_package=False,
        )
        == "__init__"
    )
    assert ModuleRegistry._resolve_dependencies(
        {".", "...outside", "absolute.module"},
        "single",
        is_package=False,
    ) == {"outside", "absolute.module"}


def test_compatibility_shim_exports_new_and_existing_contracts() -> None:
    from yolov8.utils import module_registry as compatibility

    assert compatibility.ModuleRegistry is ModuleRegistry
    assert compatibility.ModuleAnalyzer is ModuleAnalyzer
    assert compatibility.ModuleRegistrySettings is ModuleRegistrySettings
    assert compatibility.ModuleNameCollisionError is ModuleNameCollisionError
