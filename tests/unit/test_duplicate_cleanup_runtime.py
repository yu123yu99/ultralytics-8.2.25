from __future__ import annotations

import ast
import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import yolov8.utils.data.cleanup_duplicates as cleanup_module
import yolov8.utils.data.duplicate_cleanup_analysis as analysis_module
from yolov8.utils.common.hashing import hash_file
from yolov8.utils.data.cleanup_duplicates import DuplicateFilesCleaner, main
from yolov8.utils.data.duplicate_cleanup_analysis import (
    CandidateAssessment,
    assess_candidates,
    find_import_references,
)
from yolov8.utils.data.duplicate_cleanup_config import (
    CleanupCandidate,
    DuplicateCleanupSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _config(candidate_groups=None, **overrides):
    section = {
        "project_root": ".",
        "utils_dir": "yolov8/utils",
        "backup_dir": "runs/backups",
        "guide_path": "runs/migration.md",
        "confirmation_token": "CONFIRM",
        "scan_roots": ["yolov8", "tests", "support"],
        "excluded_directories": ["__pycache__", "ignored"],
        "candidate_groups": {} if candidate_groups is None else candidate_groups,
    }
    section.update(overrides)
    return {"duplicate_cleanup": section}


def _candidate(source: str, replacement: str, digest: str, group: str = "legacy"):
    return {
        "source": source,
        "replacement": replacement,
        "source_sha256": digest,
    }


def _project_with_candidate(
    tmp_path: Path,
    *,
    source_name: str = "old.py",
    replacement_name: str = "new.py",
    source_text: str = "VALUE = 1\n",
    replacement_text: str = "VALUE = 1\n",
    group: str = "legacy",
):
    utils = tmp_path / "yolov8" / "utils"
    utils.mkdir(parents=True)
    (tmp_path / "yolov8" / "__init__.py").write_text("", encoding="utf-8")
    (utils / "__init__.py").write_text("", encoding="utf-8")
    source = utils / source_name
    replacement_path = utils / replacement_name
    source.parent.mkdir(parents=True, exist_ok=True)
    replacement_path.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(source_text, encoding="utf-8")
    replacement_path.write_text(replacement_text, encoding="utf-8")
    config = _config(
        {group: [_candidate(source_name, replacement_name, hash_file(source))]}
    )
    cleaner = DuplicateFilesCleaner(project_root=tmp_path, config=config)
    return cleaner, source, replacement_path, config


class _KeywordGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, *, default):
        return self.values.get(key, default)


class _PositionalGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, default):
        return self.values.get(key, default)


class _FalseyLogger:
    def __init__(self):
        self.messages = []

    def __bool__(self):
        return False

    def info(self, message, *args):
        self.messages.append(str(message) % args if args else str(message))

    def debug(self, message, *args):
        self.messages.append(str(message) % args if args else str(message))


def test_configuration_is_synchronized_and_default_cleanup_is_safe(capsys) -> None:
    sections = [
        yaml.safe_load((PROJECT_ROOT / relative).read_text(encoding="utf-8"))[
            "duplicate_cleanup"
        ]
        for relative in CONFIG_FILES
    ]
    assert all(section == sections[0] for section in sections[1:])
    settings = DuplicateCleanupSettings.from_config()
    assert settings.candidates == ()
    cleaner = DuplicateFilesCleaner(project_root=PROJECT_ROOT)
    assert cleaner.duplicate_groups == {}
    assert cleaner.analyze_duplicates() == {}
    assert cleaner.run_cleanup() == {
        "status": "preview",
        "configured": 0,
        "ready": 0,
        "blocked": 0,
        "groups": {},
        "backup_dir": "",
        "guide_path": "",
    }
    assert main(["--analyze-only"]) == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "preview"


def test_configuration_supports_flat_and_getter_sources() -> None:
    nested = _config()
    flat = {
        f"duplicate_cleanup.{name}": value
        for name, value in nested["duplicate_cleanup"].items()
    }
    expected = DuplicateCleanupSettings.from_config(flat)
    assert expected == DuplicateCleanupSettings.from_config(_KeywordGetter(flat))
    assert expected == DuplicateCleanupSettings.from_config(_PositionalGetter(flat))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"project_root": ""}, "non-empty string"),
        ({"project_root": ".."}, "safe relative path"),
        ({"utils_dir": "/outside"}, "safe relative path"),
        ({"scan_roots": "yolov8"}, "string sequence"),
        ({"scan_roots": []}, "unique values"),
        ({"scan_roots": ["yolov8", "yolov8"]}, "unique values"),
        ({"excluded_directories": [1]}, "non-empty string"),
        ({"candidate_groups": []}, "mapping"),
        ({"candidate_groups": {"group": "old.py"}}, "must be a list"),
        ({"candidate_groups": {"group": [1]}}, "must be a mapping"),
    ],
)
def test_configuration_rejects_invalid_top_level_values(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        DuplicateCleanupSettings.from_config(_config(**overrides))


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (
            _candidate("../old.py", "new.py", "0" * 64),
            "safe relative path",
        ),
        (
            _candidate("old.txt", "new.py", "0" * 64),
            "Python module",
        ),
        (
            _candidate("__init__.py", "new.py", "0" * 64),
            "protected",
        ),
        (
            _candidate("nested/cleanup_duplicates.py", "new.py", "0" * 64),
            "protected",
        ),
        (
            _candidate("old.py", "old.py", "0" * 64),
            "must differ",
        ),
        (
            _candidate("old.py", "new.py", "bad"),
            "64-character",
        ),
        (
            {"source": "old.py", "replacement": "new.py"},
            "source_sha256",
        ),
    ],
)
def test_configuration_rejects_invalid_candidates(record, message) -> None:
    with pytest.raises(ValueError, match=message):
        DuplicateCleanupSettings.from_config(_config({"group": [record]}))


def test_configuration_rejects_duplicate_sources_groups_and_missing_source() -> None:
    record = _candidate("old.py", "new.py", "0" * 64)
    with pytest.raises(ValueError, match="configured twice"):
        DuplicateCleanupSettings.from_config(
            _config({"one": [record], "two": [record]})
        )
    with pytest.raises(ValueError, match="group"):
        DuplicateCleanupSettings.from_config(_config({"": [record]}))
    with pytest.raises(ValueError, match="source"):
        DuplicateCleanupSettings.from_config(
            _config({"group": [{"replacement": "new.py", "source_sha256": "0" * 64}]})
        )
    with pytest.raises(ValueError, match="Missing duplicate cleanup config"):
        DuplicateCleanupSettings.from_config({})
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        DuplicateCleanupSettings.from_config(object())


def test_ready_candidate_and_compatibility_views(tmp_path) -> None:
    logger = _FalseyLogger()
    cleaner, source, replacement_path, _ = _project_with_candidate(tmp_path)
    cleaner = DuplicateFilesCleaner(
        project_root=tmp_path,
        config=_config(
            {
                "legacy": [
                    _candidate("old.py", "new.py", hash_file(source)),
                ]
            }
        ),
        logger=logger,
    )
    assessment = cleaner.analyze_plan()[0]
    assert assessment.ready
    assert assessment.status == "ready"
    assert assessment.references == ()
    assert assessment.source_path == source
    assert assessment.replacement_path == replacement_path
    assert cleaner.analyze_duplicates() == {"legacy": ["old.py"]}
    assert cleaner.duplicate_groups == {"legacy": ["old.py"]}
    assert cleaner.keep_files == {"__init__.py", "cleanup_duplicates.py"}
    assert cleaner.logger is logger
    assert any("ready" in message for message in logger.messages)


@pytest.mark.parametrize(
    ("state", "status", "reason"),
    [
        ("missing", "missing", "does not exist"),
        ("directory", "unsafe", "regular file"),
        ("replacement_missing", "blocked", "unavailable"),
        ("changed", "changed", "does not match"),
    ],
)
def test_analysis_blocks_invalid_candidate_states(tmp_path, state, status, reason) -> None:
    cleaner, source, replacement_path, config = _project_with_candidate(tmp_path)
    if state == "missing":
        source.unlink()
    elif state == "directory":
        source.unlink()
        source.mkdir()
    elif state == "replacement_missing":
        replacement_path.unlink()
    else:
        source.write_text("VALUE = 2\n", encoding="utf-8")
    assessment = DuplicateFilesCleaner(
        project_root=tmp_path,
        config=config,
    ).analyze_plan()[0]
    assert assessment.status == status
    assert reason in assessment.reason
    assert not assessment.ready


def test_analysis_blocks_source_and_replacement_symlinks_without_following(
    tmp_path,
    monkeypatch,
) -> None:
    cleaner, source, replacement_path, _ = _project_with_candidate(tmp_path)
    original = Path.is_symlink

    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == source or original(path),
    )
    assessment = cleaner.analyze_plan()[0]
    assert assessment.status == "unsafe"

    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == replacement_path or original(path),
    )
    assessment = cleaner.analyze_plan()[0]
    assert assessment.status == "blocked"


def test_analysis_blocks_boundary_alias_and_hash_failure(tmp_path, monkeypatch) -> None:
    cleaner, source, replacement_path, _ = _project_with_candidate(tmp_path)
    settings = cleaner.settings
    outside_candidate = CleanupCandidate(
        "legacy",
        "../outside.py",
        "new.py",
        hash_file(source),
    )
    unsafe = assess_candidates(
        replace(settings, candidates=(outside_candidate,)),
        project_root=tmp_path,
        utils_dir=cleaner.utils_dir,
        logger=logging.getLogger("test"),
    )[0]
    assert unsafe.status == "unsafe"
    same_candidate = CleanupCandidate(
        "legacy",
        "old.py",
        "old.py",
        hash_file(source),
    )
    same = assess_candidates(
        replace(settings, candidates=(same_candidate,)),
        project_root=tmp_path,
        utils_dir=cleaner.utils_dir,
        logger=logging.getLogger("test"),
    )[0]
    assert same.status == "unsafe"

    monkeypatch.setattr(
        analysis_module,
        "hash_file",
        lambda _path: (_ for _ in ()).throw(OSError("unreadable")),
    )
    failed = cleaner.analyze_plan()[0]
    assert failed.status == "blocked"
    assert "hash failed" in failed.reason


def test_import_scanner_detects_absolute_parent_relative_and_dynamic_imports(
    tmp_path,
) -> None:
    cleaner, source, _, _ = _project_with_candidate(tmp_path)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "absolute.py").write_text(
        "import yolov8.utils.old\n"
        "from yolov8.utils.old import VALUE\n"
        "from yolov8.utils import old\n",
        encoding="utf-8",
    )
    (tests_dir / "dynamic.py").write_text(
        "MODULE = 'yolov8.utils.old'\n",
        encoding="utf-8",
    )
    (tmp_path / "yolov8" / "consumer.py").write_text(
        "from .utils import old\n",
        encoding="utf-8",
    )
    references = find_import_references(
        cleaner.settings,
        project_root=tmp_path,
        source_path=source,
    )
    assert references == (
        "tests/absolute.py",
        "tests/dynamic.py",
        "yolov8/consumer.py",
    )
    assessment = cleaner.analyze_plan()[0]
    assert assessment.status == "referenced"
    assert "3 import reference" in assessment.reason
    assert cleaner.analyze_duplicates() == {}


def test_import_scanner_handles_syntax_errors_unreadable_and_exclusions(
    tmp_path,
    monkeypatch,
) -> None:
    cleaner, source, _, _ = _project_with_candidate(tmp_path)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    syntax = tests_dir / "syntax.py"
    syntax.write_text("x = 'yolov8.utils.old'\nthis is (\n", encoding="utf-8")
    ignored_syntax = tests_dir / "other_syntax.py"
    ignored_syntax.write_text("this is (\n", encoding="utf-8")
    unreadable = tests_dir / "unreadable.py"
    unreadable.write_text("x = 1\n", encoding="utf-8")
    excluded = tests_dir / "ignored" / "reference.py"
    excluded.parent.mkdir()
    excluded.write_text("import yolov8.utils.old\n", encoding="utf-8")
    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == unreadable:
            raise OSError("denied")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    references = find_import_references(
        cleaner.settings,
        project_root=tmp_path,
        source_path=source,
    )
    assert references == (
        "tests/syntax.py:syntax-error",
        "tests/unreadable.py:unreadable",
    )


def test_import_scanner_supports_file_roots_and_ignores_outside_roots(tmp_path) -> None:
    cleaner, source, _, _ = _project_with_candidate(tmp_path)
    main_file = tmp_path / "main.py"
    main_file.write_text("import yolov8.utils.old\n", encoding="utf-8")
    settings = replace(
        cleaner.settings,
        scan_roots=("main.py", "../outside"),
    )
    assert find_import_references(
        settings,
        project_root=tmp_path,
        source_path=source,
    ) == ("main.py",)


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("from yolov8.utils.old import VALUE", "tests"),
        ("from yolov8.utils import old", "tests"),
        ("from .old import VALUE", "yolov8.utils"),
        ("from . import old", "yolov8.utils"),
    ],
)
def test_import_ast_resolves_all_from_import_forms(source, package) -> None:
    assert analysis_module._tree_imports_module(
        ast.parse(source),
        "yolov8.utils.old",
        package,
    )


def test_import_ast_rejects_unrelated_from_import_alias() -> None:
    assert not analysis_module._tree_imports_module(
        ast.parse("from yolov8.utils import different"),
        "yolov8.utils.old",
        "tests",
    )


def test_backup_manifest_is_verified_and_execute_requires_confirmation(tmp_path) -> None:
    cleaner, source, replacement_path, _ = _project_with_candidate(tmp_path)
    assert cleaner.remove_duplicates(dry_run=True) == {"legacy": 1}
    assert source.exists()
    with pytest.raises(PermissionError, match="confirmation"):
        cleaner.remove_duplicates(dry_run=False, confirmation="wrong")
    with pytest.raises(RuntimeError, match="verified backup"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")

    backup_dir = cleaner.backup_files()
    manifest = json.loads((backup_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert len(manifest["files"]) == 1
    backup_path = Path(manifest["files"][0]["backup"])
    assert hash_file(backup_path) == hash_file(source)

    assert cleaner.remove_duplicates(
        dry_run=False,
        confirmation="CONFIRM",
    ) == {"legacy": 1}
    assert not source.exists()
    assert backup_path.is_file()
    assert replacement_path.is_file()


def test_backup_rejects_no_ready_checksum_and_manifest_failures(
    tmp_path,
    monkeypatch,
) -> None:
    empty = DuplicateFilesCleaner(project_root=tmp_path, config=_config())
    with pytest.raises(RuntimeError, match="No verified"):
        empty.backup_files()

    cleaner, source, _, _ = _project_with_candidate(tmp_path / "checksum")
    monkeypatch.setattr(cleanup_module, "hash_file", lambda _path: "f" * 64)
    with pytest.raises(OSError, match="checksum mismatch"):
        cleaner.backup_files()
    assert source.exists()

    cleaner, _, _, _ = _project_with_candidate(tmp_path / "manifest")
    monkeypatch.setattr(cleanup_module, "hash_file", hash_file)
    monkeypatch.setattr(cleanup_module, "atomic_write", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="manifest"):
        cleaner.backup_files()


def test_execute_detects_source_or_backup_changes_after_verification(tmp_path) -> None:
    cleaner, source, _, _ = _project_with_candidate(tmp_path / "source-change")
    cleaner.backup_files()
    source.write_text("VALUE = 9\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="state changed"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")
    assert source.exists()

    cleaner, source, _, _ = _project_with_candidate(tmp_path / "backup-change")
    cleaner.backup_files()
    backup = cleaner._verified_backups[source]
    backup.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after verification"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")
    assert source.exists()

    cleaner, source, _, _ = _project_with_candidate(tmp_path / "missing-backup")
    cleaner.backup_files()
    cleaner._verified_backups[source].unlink()
    with pytest.raises(RuntimeError, match="unavailable"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")


def test_execute_rolls_back_all_prior_moves_on_failure(tmp_path, monkeypatch) -> None:
    utils = tmp_path / "yolov8" / "utils"
    utils.mkdir(parents=True)
    (tmp_path / "yolov8" / "__init__.py").write_text("", encoding="utf-8")
    (utils / "__init__.py").write_text("", encoding="utf-8")
    sources = []
    records = []
    for index in (1, 2):
        source = utils / f"old{index}.py"
        replacement_path = utils / f"new{index}.py"
        source.write_text(f"VALUE = {index}\n", encoding="utf-8")
        replacement_path.write_text(f"VALUE = {index}\n", encoding="utf-8")
        sources.append(source)
        records.append(
            _candidate(source.name, replacement_path.name, hash_file(source))
        )
    cleaner = DuplicateFilesCleaner(
        project_root=tmp_path,
        config=_config({"legacy": records}),
    )
    cleaner.backup_files()
    original_replace = Path.replace

    def replace_with_failure(path, target):
        if path == sources[1]:
            raise OSError("busy")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", replace_with_failure)
    with pytest.raises(OSError, match="restored"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")
    assert all(source.exists() for source in sources)


def test_execute_reports_incomplete_rollback(tmp_path, monkeypatch) -> None:
    utils = tmp_path / "yolov8" / "utils"
    utils.mkdir(parents=True)
    (tmp_path / "yolov8" / "__init__.py").write_text("", encoding="utf-8")
    (utils / "__init__.py").write_text("", encoding="utf-8")
    records = []
    sources = []
    for index in (1, 2):
        source = utils / f"old{index}.py"
        replacement_path = utils / f"new{index}.py"
        source.write_text(f"VALUE = {index}\n", encoding="utf-8")
        replacement_path.write_text("", encoding="utf-8")
        sources.append(source)
        records.append(_candidate(source.name, replacement_path.name, hash_file(source)))
    cleaner = DuplicateFilesCleaner(
        project_root=tmp_path,
        config=_config({"legacy": records}),
    )
    cleaner.backup_files()
    first_backup = cleaner._verified_backups[sources[0]]
    original_replace = Path.replace

    def replace_with_rollback_failure(path, target):
        if path == sources[1] or path == first_backup:
            raise OSError("busy")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", replace_with_rollback_failure)
    with pytest.raises(RuntimeError, match="rollback was incomplete"):
        cleaner.remove_duplicates(dry_run=False, confirmation="CONFIRM")


def test_generate_guide_and_full_cleanup_flow(tmp_path) -> None:
    cleaner, source, _, _ = _project_with_candidate(tmp_path)
    guide = cleaner.generate_migration_guide()
    text = guide.read_text(encoding="utf-8")
    assert "Status: `ready`" in text
    assert "Replacement: `new.py`" in text

    result = cleaner.run_cleanup(
        backup=True,
        dry_run=False,
        confirmation="CONFIRM",
    )
    assert result["status"] == "completed"
    assert result["groups"] == {"legacy": 1}
    assert Path(result["backup_dir"]).is_dir()
    assert Path(result["guide_path"]).is_file()
    assert not source.exists()


def test_empty_guide_write_failure_and_output_boundaries(tmp_path, monkeypatch) -> None:
    cleaner = DuplicateFilesCleaner(project_root=tmp_path, config=_config())
    guide = cleaner.generate_migration_guide("runs/empty.md")
    assert "No cleanup candidates" in guide.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty path"):
        cleaner.generate_migration_guide("")
    with pytest.raises(ValueError, match="inside project_root"):
        cleaner.generate_migration_guide(tmp_path.parent / "outside.md")
    with pytest.raises(ValueError, match="inside project_root"):
        DuplicateFilesCleaner(
            project_root=tmp_path,
            utils_dir=tmp_path.parent,
            config=_config(),
        )
    monkeypatch.setattr(cleanup_module, "atomic_write", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="migration report"):
        cleaner.generate_migration_guide("runs/failed.md")


def test_run_cleanup_validation_no_ready_and_no_backup(tmp_path) -> None:
    empty = DuplicateFilesCleaner(project_root=tmp_path, config=_config())
    assert empty.run_cleanup(dry_run=False, confirmation="CONFIRM")["status"] == "completed"
    assert empty.remove_duplicates(dry_run=False, confirmation="CONFIRM") == {}
    with pytest.raises(TypeError, match="booleans"):
        empty.run_cleanup(backup=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="booleans"):
        empty.run_cleanup(dry_run=1)  # type: ignore[arg-type]

    cleaner, source, _, _ = _project_with_candidate(tmp_path / "candidate")
    with pytest.raises(ValueError, match="requires a verified backup"):
        cleaner.run_cleanup(
            backup=False,
            dry_run=False,
            confirmation="CONFIRM",
        )
    assert source.exists()
    with pytest.raises(TypeError, match="dry_run"):
        cleaner.remove_duplicates(dry_run=1)  # type: ignore[arg-type]


def test_candidate_assessment_ready_property() -> None:
    candidate = CleanupCandidate("group", "old.py", "new.py", "0" * 64)
    ready = CandidateAssessment(
        candidate,
        Path("old.py"),
        Path("new.py"),
        "ready",
        "ok",
    )
    blocked = replace(ready, status="blocked")
    assert ready.ready is True
    assert blocked.ready is False
