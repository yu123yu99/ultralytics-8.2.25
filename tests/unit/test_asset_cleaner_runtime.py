from __future__ import annotations

import importlib
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from yolov8.utils.data import asset_cleaner as cleaner_module
from yolov8.utils.data.asset_cleaner import (
    AssetCleaner,
    CleanupRule,
    create_asset_cleaner,
)
from yolov8.utils.data.asset_cleaner_config import (
    CONFIG_PREFIX,
    AssetCleanerSettings,
    ConfiguredCleanupRule,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class FakeLogger:
    def __init__(self, *, falsey: bool = False) -> None:
        self.falsey = falsey
        self.messages: list[tuple[str, str]] = []

    def __bool__(self) -> bool:
        return not self.falsey

    def _record(self, level, message, *args) -> None:
        rendered = str(message) % args if args else str(message)
        self.messages.append((level, rendered))

    def debug(self, message, *args) -> None:
        self._record("debug", message, *args)

    def info(self, message, *args) -> None:
        self._record("info", message, *args)

    def error(self, message, *args) -> None:
        self._record("error", message, *args)

    def critical(self, message, *args) -> None:
        self._record("critical", message, *args)


def config_values(
    *,
    rules=None,
    formats=None,
    overwrite=False,
) -> dict[str, object]:
    configured_rules = (
        [
            {
                "name": "test_rule",
                "path": "cleanup",
                "pattern": "*",
                "max_age_days": 7,
            }
        ]
        if rules is None
        else rules
    )
    configured_formats = ["zip", "tar"] if formats is None else formats
    return {
        f"{CONFIG_PREFIX}.rules": configured_rules,
        f"{CONFIG_PREFIX}.allowed_archive_formats": configured_formats,
        f"{CONFIG_PREFIX}.archive_overwrite": overwrite,
    }


def make_cleaner(
    tmp_path,
    *,
    rules=(),
    logger=None,
    config=None,
) -> AssetCleaner:
    return AssetCleaner(
        logger if logger is not None else FakeLogger(),
        config=config or config_values(),
        base_dir=tmp_path,
        rules=rules,
    )


def write_file(path: Path, size: int, age_seconds: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    modified = time.time() - age_seconds
    os.utime(path, (modified, modified))
    return path.resolve()


def test_asset_cleaner_config_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["asset_cleaner"])
    assert all(section == sections[0] for section in sections[1:])


def test_settings_parse_flat_nested_and_keyword_only_config() -> None:
    flat = config_values(overwrite="yes")
    nested = {
        "asset_cleaner": {
            "rules": flat[f"{CONFIG_PREFIX}.rules"],
            "allowed_archive_formats": ["zip", "zip", "tar"],
            "archive_overwrite": 1,
        }
    }

    class KeywordOnly:
        def get(self, key, *, default):
            return flat.get(key, default)

    flat_settings = AssetCleanerSettings.from_config(flat)
    nested_settings = AssetCleanerSettings.from_config(nested)
    keyword_settings = AssetCleanerSettings.from_config(KeywordOnly())

    assert flat_settings.archive_overwrite is True
    assert nested_settings.allowed_archive_formats == ("zip", "tar")
    assert keyword_settings.rules[0].name == "test_rule"


def test_settings_use_global_source_and_parse_false_boolean(
    monkeypatch,
) -> None:
    import yolov8.utils.config as config_module

    monkeypatch.setattr(
        config_module,
        "get_config_manager",
        lambda: config_values(overwrite="off"),
    )
    settings = AssetCleanerSettings.from_config()
    assert settings.archive_overwrite is False
    for value in ("0", "false", "no", "off"):
        assert AssetCleanerSettings.from_config(
            config_values(overwrite=value)
        ).archive_overwrite is False


def test_settings_reject_missing_incompatible_and_empty_config() -> None:
    with pytest.raises(ValueError, match="Missing"):
        AssetCleanerSettings.from_config({})
    with pytest.raises(TypeError, match="provide get"):
        AssetCleanerSettings.from_config(object())
    for rules in ([], "bad"):
        with pytest.raises(ValueError, match="non-empty sequence"):
            AssetCleanerSettings.from_config(config_values(rules=rules))


@pytest.mark.parametrize(
    "rule",
    [
        "not-a-mapping",
        {"name": "", "path": "temp", "pattern": "*", "max_count": 1},
        {"name": "x", "path": "", "pattern": "*", "max_count": 1},
        {"name": "x", "path": ".", "pattern": "*", "max_count": 1},
        {"name": "x", "path": "../outside", "pattern": "*", "max_count": 1},
        {"name": "x", "path": "temp", "pattern": "", "max_count": 1},
        {"name": "x", "path": "temp", "pattern": "../*", "max_count": 1},
        {"name": "x", "path": "temp", "pattern": "*"},
        {
            "name": "x",
            "path": "temp",
            "pattern": "*",
            "max_age_days": True,
        },
        {
            "name": "x",
            "path": "temp",
            "pattern": "*",
            "max_size_mb": "bad",
        },
        {
            "name": "x",
            "path": "temp",
            "pattern": "*",
            "max_size_mb": float("inf"),
        },
        {
            "name": "x",
            "path": "temp",
            "pattern": "*",
            "max_count": 1.5,
        },
    ],
)
def test_settings_reject_invalid_rules(rule) -> None:
    with pytest.raises(ValueError):
        AssetCleanerSettings.from_config(config_values(rules=[rule]))


def test_settings_reject_duplicate_names_formats_and_boolean() -> None:
    rule = config_values()[f"{CONFIG_PREFIX}.rules"][0]
    with pytest.raises(ValueError, match="unique"):
        AssetCleanerSettings.from_config(config_values(rules=[rule, dict(rule)]))
    for formats in ([], "zip", ["not-real"]):
        with pytest.raises(ValueError):
            AssetCleanerSettings.from_config(config_values(formats=formats))
    with pytest.raises(ValueError, match="boolean"):
        AssetCleanerSettings.from_config(
            {
                **config_values(),
                f"{CONFIG_PREFIX}.archive_overwrite": "sometimes",
            }
        )
    with pytest.raises(ValueError, match="boolean"):
        AssetCleanerSettings.from_config(config_values(overwrite=1.5))


def test_configured_rule_preserves_valid_limits() -> None:
    configured = ConfiguredCleanupRule.from_mapping(
        {
            "name": "logs",
            "path": "logs",
            "pattern": "*.log",
            "max_age_days": "2.5",
            "max_size_mb": 3,
            "max_count": "4",
        },
        0,
    )
    assert asdict(configured) == {
        "name": "logs",
        "path": "logs",
        "pattern": "*.log",
        "max_age_days": 2.5,
        "max_size_mb": 3.0,
        "max_count": 4,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"pattern": ""},
        {"pattern": "../*"},
        {"max_age_days": True},
        {"max_size_mb": float("nan")},
        {"max_count": True},
        {"max_count": 0},
        {"max_age_days": None},
    ],
)
def test_cleanup_rule_validates_direct_construction(kwargs) -> None:
    values = {
        "name": "rule",
        "path": Path("cleanup"),
        "pattern": "*",
        "max_age_days": 1,
    }
    values.update(kwargs)
    if kwargs == {"max_age_days": None}:
        values["max_size_mb"] = None
        values["max_count"] = None
    with pytest.raises(ValueError):
        CleanupRule(**values)


def test_cleaner_preserves_falsey_logger_and_validates_constructor(tmp_path) -> None:
    logger = FakeLogger(falsey=True)
    cleaner = make_cleaner(tmp_path, logger=logger)
    assert cleaner.logger is logger
    with pytest.raises(ValueError, match="base directory"):
        AssetCleaner(config=config_values(), base_dir=tmp_path / "missing")
    with pytest.raises(TypeError, match="CleanupRule"):
        cleaner.add_rule(object())
    with pytest.raises(ValueError, match="Duplicate"):
        rule = CleanupRule("one", Path("cleanup"), "*", max_count=1)
        cleaner.add_rule(rule)
        cleaner.add_rule(rule)


def test_cleaner_resolves_default_base_and_string_rule_path(
    monkeypatch,
    tmp_path,
) -> None:
    path_module = importlib.import_module("yolov8.utils.path")

    monkeypatch.setattr(
        path_module,
        "get_path_helper",
        lambda: SimpleNamespace(base_dir=tmp_path),
    )
    rule = CleanupRule("string-path", "cleanup", "*", max_count=1)
    cleaner = AssetCleaner(config=config_values(), rules=(rule,))
    assert cleaner.base_dir == tmp_path.resolve()
    assert cleaner.rules[0].path == (tmp_path / "cleanup").resolve()


def test_sandbox_blocks_base_and_outside_paths(tmp_path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir(exist_ok=True)
    cleaner = make_cleaner(tmp_path)
    for target in (tmp_path, outside):
        with pytest.raises(PermissionError, match="sandbox"):
            cleaner.clean_by_rule(
                CleanupRule("escape", target, "*", max_count=1)
            )


def test_cleanup_targets_must_remain_directories(tmp_path) -> None:
    target = write_file(tmp_path / "target.bin", 1)
    cleaner = make_cleaner(tmp_path)
    with pytest.raises(NotADirectoryError):
        cleaner._resolve_sandbox_directory(target, must_exist=True)
    with pytest.raises(NotADirectoryError):
        cleaner.clean_by_rule(
            CleanupRule("file", target, "*", max_count=1)
        )
    with pytest.raises(NotADirectoryError):
        cleaner.clean_old_experiments(target)


def test_missing_target_is_a_safe_empty_result(tmp_path) -> None:
    cleaner = make_cleaner(tmp_path)
    result = cleaner.clean_by_rule(
        CleanupRule("missing", Path("missing"), "*", max_count=1)
    )
    assert result["files_scanned"] == 0
    assert cleaner.get_statistics()["cleanup_runs"] == 0


def test_max_count_dry_run_keeps_newest_and_does_not_fake_deletion(tmp_path) -> None:
    target = tmp_path / "cleanup"
    newest = write_file(target / "new.txt", 10, age_seconds=10)
    middle = write_file(target / "middle.txt", 20, age_seconds=20)
    oldest = write_file(target / "old.txt", 30, age_seconds=30)
    cleaner = make_cleaner(tmp_path)
    result = cleaner.clean_by_rule(
        CleanupRule("count", target, "*.txt", max_count=2),
        dry_run=True,
    )
    assert result["files_planned"] == 1
    assert result["files_deleted"] == 0
    assert result["space_reclaimable"] == 30
    assert result["space_freed"] == 0
    assert result["files"][0]["path"] == str(oldest)
    assert newest.exists() and middle.exists() and oldest.exists()
    stats = cleaner.get_statistics()
    assert stats["total_files_planned"] == 1
    assert stats["total_files_deleted"] == 0


def test_age_cleanup_deletes_only_expired_files_and_updates_actual_stats(tmp_path) -> None:
    target = tmp_path / "cleanup"
    current = write_file(target / "current.log", 11, age_seconds=3600)
    expired = write_file(target / "expired.log", 13, age_seconds=3 * 86400)
    cleaner = make_cleaner(tmp_path)
    result = cleaner.clean_by_rule(
        CleanupRule("age", target, "*.log", max_age_days=2),
        dry_run=False,
    )
    assert result["files_deleted"] == 1
    assert result["space_freed"] == 13
    assert current.exists()
    assert not expired.exists()
    assert cleaner.get_statistics()["total_space_freed"] == 13


def test_size_cleanup_preserves_newest_files_within_limit(tmp_path) -> None:
    target = tmp_path / "cleanup"
    newest = write_file(target / "new.bin", 700, age_seconds=1)
    older = write_file(target / "older.bin", 700, age_seconds=2)
    oldest = write_file(target / "oldest.bin", 700, age_seconds=3)
    cleaner = make_cleaner(tmp_path)
    result = cleaner.clean_by_rule(
        CleanupRule("size", target, "*.bin", max_size_mb=0.001),
        dry_run=False,
    )
    assert result["files_deleted"] == 2
    assert newest.exists()
    assert not older.exists()
    assert not oldest.exists()


def test_delete_failure_is_reported_and_not_counted(monkeypatch, tmp_path) -> None:
    target = tmp_path / "cleanup"
    victim = write_file(target / "victim.txt", 9)
    cleaner = make_cleaner(tmp_path)
    monkeypatch.setattr(
        cleaner,
        "_delete_file",
        lambda *_args: (_ for _ in ()).throw(PermissionError("denied")),
    )
    result = cleaner.clean_by_rule(
        CleanupRule("failure", target, "*", max_count=1),
        dry_run=False,
    )
    assert result["files_planned"] == 0

    write_file(target / "second.txt", 10, age_seconds=1)
    result = cleaner.clean_by_rule(
        CleanupRule("failure", target, "*", max_count=1),
        dry_run=False,
    )
    assert result["files_failed"] == 1
    assert result["files_deleted"] == 0
    assert victim.exists()


def test_scan_errors_and_non_files_are_reported_safely(monkeypatch, tmp_path) -> None:
    target = tmp_path / "cleanup"
    (target / "directory").mkdir(parents=True)
    cleaner = make_cleaner(tmp_path)
    monkeypatch.setattr(
        cleaner,
        "_scan_files",
        lambda *_args: ([], [{"path": "bad", "error": "scan"}]),
    )
    result = cleaner.clean_by_rule(
        CleanupRule("scan", target, "*", max_count=1)
    )
    assert result["errors"] == [{"path": "bad", "error": "scan"}]


def test_file_scan_guards_links_escapes_and_runtime_errors(tmp_path) -> None:
    cleaner = make_cleaner(tmp_path)
    target = MagicMock()
    symbolic = MagicMock()
    symbolic.is_symlink.return_value = True
    directory = MagicMock()
    directory.is_symlink.return_value = False
    directory.is_file.return_value = False
    escaped = MagicMock()
    escaped.is_symlink.return_value = False
    escaped.is_file.return_value = True
    escaped_resolved = MagicMock()
    escaped_resolved.is_relative_to.return_value = False
    escaped.resolve.return_value = escaped_resolved
    broken = MagicMock()
    broken.is_symlink.return_value = False
    broken.is_file.return_value = True
    broken.resolve.side_effect = OSError("changed")
    target.rglob.return_value = [symbolic, directory, escaped, broken]

    records, errors = cleaner._scan_files(target, "*")
    assert records == []
    assert len(errors) == 2

    target.rglob.side_effect = OSError("scan failed")
    records, errors = cleaner._scan_files(target, "*")
    assert records == []
    assert len(errors) == 1


def test_delete_file_revalidates_link_and_path_identity(tmp_path) -> None:
    cleaner = make_cleaner(tmp_path)
    target = MagicMock()
    symbolic = MagicMock()
    symbolic.is_symlink.return_value = True
    with pytest.raises(PermissionError, match="symbolic link"):
        cleaner._delete_file(
            cleaner_module._FileRecord(symbolic, 1, 1.0),
            target,
        )

    changed = MagicMock()
    changed.is_symlink.return_value = False
    changed.resolve.return_value = MagicMock()
    with pytest.raises(PermissionError, match="changed or escaped"):
        cleaner._delete_file(
            cleaner_module._FileRecord(changed, 1, 1.0),
            target,
        )


def test_clean_by_rules_aggregates_real_results(tmp_path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    write_file(first / "a.txt", 4, age_seconds=10)
    write_file(first / "b.txt", 5, age_seconds=20)
    write_file(second / "c.txt", 6, age_seconds=10)
    write_file(second / "d.txt", 7, age_seconds=20)
    cleaner = make_cleaner(
        tmp_path,
        rules=(
            CleanupRule("one", first, "*", max_count=1),
            CleanupRule("two", second, "*", max_count=1),
        ),
    )
    result = cleaner.clean_by_rules(dry_run=False)
    assert result["total_files_deleted"] == 2
    assert result["total_space_freed"] == 12
    with pytest.raises(TypeError, match="dry_run"):
        cleaner.clean_by_rules(dry_run=1)
    with pytest.raises(TypeError, match="dry_run"):
        cleaner.clean_by_rule(cleaner.rules[0], dry_run=1)
    with pytest.raises(TypeError, match="CleanupRule"):
        cleaner.clean_by_rule(object())


def test_experiment_cleanup_keeps_newest_and_zero_deletes_all(tmp_path) -> None:
    experiments = tmp_path / "experiments"
    newest = write_file(experiments / "new" / "result.bin", 11, age_seconds=1)
    middle = write_file(experiments / "middle" / "result.bin", 12, age_seconds=2)
    oldest = write_file(experiments / "old" / "result.bin", 13, age_seconds=3)
    for file_path in (newest, middle, oldest):
        modified = file_path.stat().st_mtime
        os.utime(file_path.parent, (modified, modified))
    cleaner = make_cleaner(tmp_path)
    preview = cleaner.clean_old_experiments(
        experiments,
        keep_count=1,
        dry_run=True,
    )
    assert preview["experiments_planned"] == 2
    assert preview["experiments_deleted"] == 0
    assert newest.parent.exists()

    actual = cleaner.clean_old_experiments(
        experiments,
        keep_count=0,
        dry_run=False,
    )
    assert actual["experiments_deleted"] == 3
    assert not newest.parent.exists()
    assert not middle.parent.exists()
    assert not oldest.parent.exists()


def test_experiment_cleanup_validates_inputs_and_missing_target(tmp_path) -> None:
    cleaner = make_cleaner(tmp_path)
    for keep_count in (True, -1, 1.5):
        with pytest.raises(ValueError, match="keep_count"):
            cleaner.clean_old_experiments(
                tmp_path / "experiments",
                keep_count=keep_count,
            )
    with pytest.raises(TypeError, match="dry_run"):
        cleaner.clean_old_experiments(
            tmp_path / "experiments",
            dry_run=1,
        )
    result = cleaner.clean_old_experiments(tmp_path / "missing")
    assert result["experiments_scanned"] == 0


def test_experiment_delete_failure_is_not_counted(monkeypatch, tmp_path) -> None:
    experiments = tmp_path / "experiments"
    write_file(experiments / "run" / "result.bin", 4)
    cleaner = make_cleaner(tmp_path)
    monkeypatch.setattr(
        cleaner_module.shutil,
        "rmtree",
        lambda *_args: (_ for _ in ()).throw(PermissionError("denied")),
    )
    result = cleaner.clean_old_experiments(
        experiments,
        keep_count=0,
        dry_run=False,
    )
    assert result["experiments_failed"] == 1
    assert result["experiments_deleted"] == 0


def test_experiment_scan_guards_links_escapes_and_runtime_errors(
    monkeypatch,
    tmp_path,
) -> None:
    cleaner = make_cleaner(tmp_path)
    target = MagicMock()
    target.exists.return_value = True
    target.is_dir.return_value = True
    symbolic = MagicMock()
    symbolic.is_symlink.return_value = True
    regular_file = MagicMock()
    regular_file.is_symlink.return_value = False
    regular_file.is_dir.return_value = False
    escaped = MagicMock()
    escaped.is_symlink.return_value = False
    escaped.is_dir.return_value = True
    escaped_resolved = MagicMock()
    escaped_resolved.is_relative_to.return_value = False
    escaped.resolve.return_value = escaped_resolved
    broken = MagicMock()
    broken.is_symlink.side_effect = OSError("changed")
    target.iterdir.return_value = [symbolic, regular_file, escaped, broken]
    monkeypatch.setattr(
        cleaner,
        "_resolve_sandbox_directory",
        lambda *_args, **_kwargs: target,
    )

    result = cleaner.clean_old_experiments(Path("ignored"))
    assert result["experiments_scanned"] == 0
    assert len(result["errors"]) == 2


def test_experiment_delete_rejects_link_race(monkeypatch, tmp_path) -> None:
    experiments = tmp_path / "experiments"
    run = write_file(experiments / "run" / "result.bin", 4).parent
    cleaner = make_cleaner(tmp_path)
    monkeypatch.setattr(cleaner, "_get_dir_size_fallback", lambda _path: 4)
    original_is_symlink = Path.is_symlink
    calls = 0

    def changing_is_symlink(path):
        nonlocal calls
        if path == run:
            calls += 1
            return calls > 1
        return original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", changing_is_symlink)
    result = cleaner.clean_old_experiments(
        experiments,
        keep_count=0,
        dry_run=False,
    )
    assert result["experiments_failed"] == 1
    assert run.exists()


def test_experiment_delete_rejects_path_replacement(monkeypatch, tmp_path) -> None:
    experiments = tmp_path / "experiments"
    run = write_file(experiments / "run" / "result.bin", 4).parent
    replacement = experiments / "replacement"
    replacement.mkdir()
    cleaner = make_cleaner(tmp_path)
    monkeypatch.setattr(cleaner, "_get_dir_size_fallback", lambda _path: 4)
    original_resolve = Path.resolve
    calls = 0

    def changing_resolve(path, strict=False):
        nonlocal calls
        if path == run:
            calls += 1
            if calls > 1:
                return original_resolve(replacement, strict=strict)
        return original_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", changing_resolve)
    result = cleaner.clean_old_experiments(
        experiments,
        keep_count=0,
        dry_run=False,
    )
    assert result["experiments_failed"] == 1
    assert run.exists()


def test_directory_size_ignores_links_non_files_escapes_and_errors(
    monkeypatch,
    tmp_path,
) -> None:
    target = tmp_path / "assets"
    write_file(target / "real.bin", 10)
    link = target / "link.bin"
    write_file(link, 100)
    (target / "empty").mkdir()
    cleaner = make_cleaner(tmp_path)
    original_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == link or original_is_symlink(path),
    )
    assert cleaner._get_dir_size_fallback(target) == 10

    guarded_target = MagicMock()
    symbolic = MagicMock()
    symbolic.is_symlink.return_value = True
    directory = MagicMock()
    directory.is_symlink.return_value = False
    directory.is_file.return_value = False
    escaped = MagicMock()
    escaped.is_symlink.return_value = False
    escaped.is_file.return_value = True
    escaped_resolved = MagicMock()
    escaped_resolved.is_relative_to.return_value = False
    escaped.resolve.return_value = escaped_resolved
    broken = MagicMock()
    broken.is_symlink.return_value = False
    broken.is_file.return_value = True
    broken.resolve.side_effect = OSError("changed")
    guarded_target.rglob.return_value = [symbolic, directory, escaped, broken]
    monkeypatch.setattr(
        cleaner,
        "_resolve_sandbox_directory",
        lambda *_args, **_kwargs: guarded_target,
    )
    assert cleaner._get_dir_size_fallback(Path("ignored")) == 0
    assert any(level == "debug" for level, _message in cleaner.logger.messages)


def test_archive_assets_validates_format_sandbox_and_existing_file(tmp_path) -> None:
    source = tmp_path / "assets"
    write_file(source / "data.txt", 5)
    cleaner = make_cleaner(tmp_path)
    archive = tmp_path / "archives" / "assets.zip"

    assert cleaner._archive_assets_fallback(source, archive, "rar") is False
    assert cleaner._archive_assets_fallback(source, archive, "zip") is True
    assert archive.is_file()
    assert cleaner._archive_assets_fallback(
        source,
        Path("archives") / "assets.tar",
        "tar",
    )
    assert (tmp_path / "archives" / "assets.tar").is_file()
    original = archive.read_bytes()
    assert cleaner._archive_assets_fallback(source, archive, "zip") is False
    assert archive.read_bytes() == original
    assert (
        cleaner._archive_assets_fallback(
            source,
            source / "nested.zip",
            "zip",
        )
        is False
    )
    assert (
        cleaner._archive_assets_fallback(
            source,
            tmp_path.parent / "outside.zip",
            "zip",
        )
        is False
    )


def test_archive_supports_rename_overwrite_and_failure(monkeypatch, tmp_path) -> None:
    source = tmp_path / "assets"
    write_file(source / "data.txt", 5)
    cleaner = make_cleaner(
        tmp_path,
        config=config_values(overwrite=True),
    )
    destination = tmp_path / "archives" / "custom.bundle"
    assert cleaner._archive_assets_fallback(source, destination, "zip") is True
    assert destination.is_file()
    assert cleaner._archive_assets_fallback(source, destination, "zip") is True

    monkeypatch.setattr(
        cleaner_module.shutil,
        "make_archive",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("archive")),
    )
    assert (
        cleaner._archive_assets_fallback(
            source,
            tmp_path / "archives" / "failed.zip",
            "zip",
        )
        is False
    )


def test_statistics_reset_and_factory(tmp_path) -> None:
    cleaner = create_asset_cleaner(
        FakeLogger(),
        config=config_values(),
        base_dir=tmp_path,
    )
    assert isinstance(cleaner, AssetCleaner)
    cleaner.reset_statistics()
    assert all(value == 0 for value in cleaner.get_statistics().values())
