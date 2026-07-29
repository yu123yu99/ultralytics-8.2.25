from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from yolov8.utils.data import asset_deduplicator as module
from yolov8.utils.data import asset_deduplicator_storage as storage_module
from yolov8.utils.data.asset_deduplicator import (
    AssetDeduplicator,
    DuplicateGroup,
    create_asset_deduplicator,
)
from yolov8.utils.data.asset_deduplicator_config import AssetDeduplicatorSettings
from yolov8.utils.data.asset_deduplicator_storage import (
    AssetQuarantine,
    QuarantineRecord,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
TOKEN = "CONFIRM_ASSET_QUARANTINE"


def _config(**overrides):
    section = {
        "project_root": ".",
        "quarantine_dir": "runs/quarantine",
        "confirmation_token": TOKEN,
        "chunk_size": 4,
        "max_files": 100,
        "keep_policy": "lexicographic",
        "model_extensions": [".pt", ".onnx"],
        "model_directories": ["models", "weights"],
        "data_directories": ["data/images"],
        "excluded_directories": [".git", "__pycache__", "quarantine"],
    }
    section.update(overrides)
    return {"asset_deduplicator": section}


def _deduplicator(root: Path, **overrides) -> AssetDeduplicator:
    return AssetDeduplicator(
        config=_config(**overrides),
        project_root=root,
    )


def _duplicate_project(
    root: Path,
    *,
    count: int = 2,
) -> tuple[AssetDeduplicator, list[DuplicateGroup], list[Path]]:
    assets = root / "assets"
    assets.mkdir(parents=True)
    paths = []
    for index in range(count):
        path = assets / f"{chr(ord('a') + index)}.bin"
        path.write_bytes(b"identical-content")
        paths.append(path)
    deduplicator = _deduplicator(root)
    groups = deduplicator.find_duplicates([assets], [".bin"])
    assert len(groups) == 1
    return deduplicator, groups, paths


def _manifest_case(root: Path):
    project = root / "project"
    run_dir = project / "runs" / "quarantine" / "quarantine-test"
    quarantined = run_dir / "files" / "assets" / "victim.bin"
    quarantined.parent.mkdir(parents=True)
    quarantined.write_bytes(b"asset")
    digest = storage_module.hash_file(quarantined, 4)
    payload = {
        "schema_version": 1,
        "files": [
            {
                "original": "assets/victim.bin",
                "quarantined": (
                    "runs/quarantine/quarantine-test/files/assets/victim.bin"
                ),
                "sha256": digest,
                "size": 5,
            }
        ],
    }
    manifest = run_dir / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    quarantine = AssetQuarantine(
        project,
        project / "runs" / "quarantine",
        TOKEN,
        4,
    )
    return quarantine, manifest, payload, quarantined, project / "assets" / "victim.bin"


def test_canonical_configuration_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["asset_deduplicator"])

    assert all(section == sections[0] for section in sections[1:])
    settings = AssetDeduplicatorSettings.from_config(
        {"asset_deduplicator": sections[0]}
    )
    assert settings.chunk_size == 1048576
    assert settings.max_files == 100000
    assert settings.keep_policy == "newest"
    assert settings.model_extensions == (".pt", ".onnx", ".engine", ".pth")


def test_configuration_supports_flat_and_keyword_only_getters() -> None:
    nested = _config()
    flat = {
        f"asset_deduplicator.{name}": value
        for name, value in nested["asset_deduplicator"].items()
    }

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert AssetDeduplicatorSettings.from_config(flat).chunk_size == 4
    assert AssetDeduplicatorSettings.from_config(KeywordOnlyGetter()).max_files == 100


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"project_root": r"C:\outside"}, "safe relative path"),
        ({"project_root": ".."}, "safe relative path"),
        ({"quarantine_dir": "."}, "safe relative path"),
        ({"confirmation_token": ""}, "non-empty string"),
        ({"chunk_size": True}, "positive integer"),
        ({"chunk_size": 1.5}, "positive integer"),
        ({"max_files": 0}, "positive integer"),
        ({"keep_policy": "largest"}, "keep_policy"),
        ({"model_extensions": []}, "at least one"),
        ({"model_extensions": [".pt", "bad ext"]}, "invalid file extension"),
        ({"model_directories": ["../models"]}, "safe relative path"),
        ({"data_directories": []}, "unique values"),
        ({"excluded_directories": [".git", ".GIT"]}, "unique values"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        AssetDeduplicatorSettings.from_config(_config(**overrides))


def test_configuration_rejects_missing_values_and_non_getter() -> None:
    missing = _config()
    del missing["asset_deduplicator"]["max_files"]
    with pytest.raises(ValueError, match="Missing asset deduplicator config"):
        AssetDeduplicatorSettings.from_config(missing)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        AssetDeduplicatorSettings.from_config(object())
    assert AssetDeduplicatorSettings.from_config().max_files == 100000


def test_configuration_rejects_non_sequences_and_deduplicates_extensions() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        AssetDeduplicatorSettings.from_config(_config(chunk_size="bad"))
    with pytest.raises(ValueError, match="must be a sequence"):
        AssetDeduplicatorSettings.from_config(_config(model_directories="models"))
    settings = AssetDeduplicatorSettings.from_config(
        _config(model_extensions=["PT", ".pt", "onnx"])
    )
    assert settings.model_extensions == (".pt", ".onnx")


@pytest.mark.parametrize("value", [0, -1, 1.2, True, "bad"])
def test_constructor_rejects_invalid_chunk_size(tmp_path, value) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        AssetDeduplicator(
            config=_config(),
            project_root=tmp_path,
            chunk_size=value,
        )


def test_scan_is_deterministic_resets_statistics_and_skips_hard_links(tmp_path) -> None:
    assets = tmp_path / "assets"
    excluded = assets / "__pycache__"
    excluded.mkdir(parents=True)
    first = assets / "a.BIN"
    newest = assets / "b.bin"
    unique = assets / "unique.bin"
    first.write_bytes(b"same")
    newest.write_bytes(b"same")
    unique.write_bytes(b"different")
    (excluded / "ignored.bin").write_bytes(b"same")
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newest, ns=(2_000_000_000, 2_000_000_000))
    hard_link = assets / "hard.bin"
    try:
        os.link(first, hard_link)
    except OSError:
        hard_link = None

    deduplicator = _deduplicator(tmp_path, keep_policy="newest")
    groups = deduplicator.find_duplicates([assets, assets], ["BIN"])

    assert len(groups) == 1
    assert groups[0].files == [first.resolve(), newest.resolve()]
    assert groups[0].keep_file == newest.resolve()
    assert groups[0].total_size == 8
    stats = deduplicator.get_statistics()
    assert stats["total_duplicates_found"] == 1
    assert stats["total_space_saved"] == 4
    assert stats["total_files_skipped"] >= 1
    assert stats["last_manifest"] is None
    if hard_link is not None:
        assert hard_link.resolve() not in groups[0].files

    empty = tmp_path / "empty"
    empty.mkdir()
    assert deduplicator.find_duplicates([empty], [".bin"]) == []
    assert deduplicator.get_statistics()["total_files_scanned"] == 0
    assert deduplicator.get_statistics()["total_duplicates_found"] == 0


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("newest", "b.bin"),
        ("oldest", "a.bin"),
        ("lexicographic", "a.bin"),
    ],
)
def test_keep_policy_is_applied_deterministically(tmp_path, policy, expected) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    first = assets / "a.bin"
    second = assets / "b.bin"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    os.utime(second, ns=(2_000_000_000, 2_000_000_000))

    group = _deduplicator(tmp_path, keep_policy=policy).find_duplicates(
        [assets],
        [".bin"],
    )[0]

    assert group.keep_file.name == expected


def test_empty_extensions_scan_all_files_and_default_extensions_are_models(
    tmp_path,
) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "a.txt").write_bytes(b"same")
    (assets / "b.txt").write_bytes(b"same")
    deduplicator = _deduplicator(tmp_path)

    assert deduplicator.find_duplicates([assets]) == []
    assert len(deduplicator.find_duplicates([assets], [])) == 1


def test_scan_handles_invalid_roots_hash_failures_and_candidate_limit(
    tmp_path,
) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    first = assets / "a.bin"
    second = assets / "b.bin"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    deduplicator = _deduplicator(tmp_path, max_files=1)

    assert deduplicator.calculate_file_hash(tmp_path / "missing.bin") == ""
    assert deduplicator.find_duplicates(
        [tmp_path / "missing", first],
        [".bin"],
    ) == []
    with pytest.raises(RuntimeError, match="max_files=1"):
        deduplicator.find_duplicates([assets], [".bin"])


def test_scan_handles_symlinks_overlapping_roots_and_snapshot_failures(
    monkeypatch,
    tmp_path,
) -> None:
    assets = tmp_path / "assets"
    nested = assets / "nested"
    nested.mkdir(parents=True)
    first = nested / "a.bin"
    second = nested / "b.bin"
    failed = nested / "failed.bin"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    failed.write_bytes(b"failed")
    symbolic = assets / "symbolic.bin"
    try:
        symbolic.symlink_to(first)
    except OSError:
        symbolic = None
    deduplicator = _deduplicator(tmp_path)
    original_snapshot = deduplicator._snapshot_file

    def controlled_snapshot(path):
        if Path(path) == failed.resolve():
            return None
        snapshot = original_snapshot(path)
        assert snapshot is not None
        return module._FileSnapshot(
            path=snapshot.path,
            sha256=snapshot.sha256,
            size=snapshot.size,
            mtime_ns=snapshot.mtime_ns,
            identity=None,
        )

    monkeypatch.setattr(deduplicator, "_snapshot_file", controlled_snapshot)
    groups = deduplicator.find_duplicates([assets, nested], [".bin"])

    assert len(groups) == 1
    assert {path.name for path in groups[0].files} == {"a.bin", "b.bin"}
    assert deduplicator.get_statistics()["total_scan_errors"] == 1
    if symbolic is not None:
        assert deduplicator.get_statistics()["total_files_skipped"] >= 1


def test_scan_contains_candidate_and_directory_errors(monkeypatch, tmp_path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    candidate = assets / "candidate.bin"
    candidate.write_bytes(b"asset")
    deduplicator = _deduplicator(tmp_path)
    original_is_file = Path.is_file

    def broken_is_file(path):
        if Path(path) == candidate:
            raise OSError("metadata failed")
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", broken_is_file)
    assert deduplicator.find_duplicates([assets], [".bin"]) == []
    assert deduplicator.get_statistics()["total_scan_errors"] == 1

    monkeypatch.undo()
    original_rglob = Path.rglob

    def broken_rglob(path, pattern):
        if Path(path) == assets:
            raise OSError("directory failed")
        return original_rglob(path, pattern)

    monkeypatch.setattr(Path, "rglob", broken_rglob)
    assert deduplicator.find_duplicates([assets], [".bin"]) == []
    assert deduplicator.get_statistics()["total_scan_errors"] == 1


def test_scan_rejects_outside_resolution_and_bad_directory_arguments(
    monkeypatch,
    tmp_path,
) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    candidate = assets / "candidate.bin"
    candidate.write_bytes(b"asset")
    outside = tmp_path.parent / "outside-resolved.bin"
    deduplicator = _deduplicator(tmp_path)
    original_resolve = Path.resolve

    def outside_resolve(path, *args, **kwargs):
        if Path(path) == candidate:
            return outside
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", outside_resolve)
    assert deduplicator.find_duplicates([assets], [".bin"]) == []
    assert deduplicator.get_statistics()["total_files_skipped"] == 1

    monkeypatch.undo()
    with pytest.raises(TypeError, match="directories"):
        deduplicator.find_duplicates("assets", [".bin"])
    assert deduplicator.find_duplicates([object()], [".bin"]) == []


def test_file_change_during_hash_is_rejected(monkeypatch, tmp_path) -> None:
    target = tmp_path / "changing.bin"
    target.write_bytes(b"first")
    deduplicator = _deduplicator(tmp_path)
    original_open = Path.open

    class MutatingReader:
        def __init__(self, stream):
            self.stream = stream
            self.changed = False

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, size=-1):
            chunk = self.stream.read(size)
            if chunk and not self.changed:
                self.changed = True
                with original_open(target, "wb") as writer:
                    writer.write(b"changed-content")
            return chunk

    def changing_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return MutatingReader(stream) if Path(path) == target else stream

    monkeypatch.setattr(Path, "open", changing_open)

    assert deduplicator.calculate_file_hash(target) == ""


def test_hash_rejects_symlink_and_directory_and_supports_empty_file(
    monkeypatch,
    tmp_path,
) -> None:
    deduplicator = _deduplicator(tmp_path)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert deduplicator.calculate_file_hash(empty) == (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )
    assert storage_module.hash_file(empty, 4) == (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )
    assert deduplicator.calculate_file_hash(tmp_path) == ""

    target = tmp_path / "target.bin"
    target.write_bytes(b"target")
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == target or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    assert deduplicator.calculate_file_hash(target) == ""


def test_symbolic_link_guards_are_deterministic(monkeypatch, tmp_path) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    original_is_symlink = Path.is_symlink
    victim = next(
        path.resolve() for path in paths if path.resolve() != groups[0].keep_file
    )

    def victim_is_symlink(path):
        return Path(path) == victim or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", victim_is_symlink)
    assert deduplicator.find_duplicates([victim.parent], [".bin"]) == []
    with pytest.raises(ValueError, match="contains a symbolic link"):
        deduplicator.remove_duplicates(groups)

    monkeypatch.undo()
    keep_alias = groups[0].keep_file.parent / ".." / "assets" / groups[0].keep_file.name

    def keep_alias_is_symlink(path):
        return Path(path) == keep_alias or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", keep_alias_is_symlink)
    alias_group = DuplicateGroup(
        groups[0].file_hash,
        list(groups[0].files),
        groups[0].total_size,
        keep_alias,
    )
    with pytest.raises(ValueError, match="keep_file is a symbolic link"):
        deduplicator.remove_duplicates([alias_group])


def test_default_model_and_data_directories_are_config_driven(
    monkeypatch,
    tmp_path,
) -> None:
    models = tmp_path / "models"
    images = tmp_path / "data" / "images"
    models.mkdir()
    images.mkdir(parents=True)
    (models / "a.pt").write_bytes(b"model")
    (models / "b.pt").write_bytes(b"model")
    (images / "a.rawimg").write_bytes(b"image")
    (images / "b.rawimg").write_bytes(b"image")
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    deduplicator = _deduplicator(tmp_path)

    assert len(deduplicator.find_model_duplicates()) == 1
    assert len(deduplicator.find_data_duplicates()) == 1


def test_dry_run_quarantine_and_restore_are_end_to_end_recoverable(tmp_path) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    keep_file = groups[0].keep_file
    victim = next(path.resolve() for path in paths if path.resolve() != keep_file)
    expected_size = victim.stat().st_size

    assert deduplicator.remove_duplicates(groups) == (1, expected_size)
    assert victim.exists()
    with pytest.raises(PermissionError, match="confirmation"):
        deduplicator.remove_duplicates(
            groups,
            dry_run=False,
            confirmation="wrong",
        )
    assert victim.exists()

    assert deduplicator.remove_duplicates(
        groups,
        dry_run=False,
        confirmation=TOKEN,
    ) == (1, expected_size)
    manifest = deduplicator.last_manifest
    assert manifest is not None and manifest.is_file()
    assert keep_file.exists()
    assert not victim.exists()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert len(payload["files"]) == 1
    quarantine_path = tmp_path / payload["files"][0]["quarantined"]
    assert quarantine_path.read_bytes() == b"identical-content"
    assert deduplicator.get_statistics()["last_manifest"] == str(manifest)

    with pytest.raises(PermissionError, match="confirmation"):
        deduplicator.restore_duplicates(confirmation="wrong")
    assert deduplicator.restore_duplicates(confirmation=TOKEN) == (1, expected_size)
    assert victim.read_bytes() == b"identical-content"
    assert deduplicator.last_manifest is None
    with pytest.raises(ValueError, match="No quarantine manifest"):
        deduplicator.restore_duplicates(confirmation=TOKEN)


def test_explicit_manifest_restore_does_not_clear_unrelated_last_manifest(
    tmp_path,
) -> None:
    owner, groups, paths = _duplicate_project(tmp_path)
    owner.remove_duplicates(groups, dry_run=False, confirmation=TOKEN)
    manifest = owner.last_manifest
    assert manifest is not None
    restorer = _deduplicator(tmp_path)
    unrelated_manifest = tmp_path / "unrelated-manifest.json"
    restorer._last_manifest = unrelated_manifest

    restored = restorer.restore_duplicates(manifest, confirmation=TOKEN)

    assert restored[0] == 1
    assert restorer.last_manifest == unrelated_manifest
    assert sum(path.exists() for path in paths) == 2


def test_remove_validation_rejects_state_drift_and_malformed_groups(tmp_path) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    victim = next(
        path for path in paths if path.resolve() != groups[0].keep_file
    )
    victim.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="content changed"):
        deduplicator.remove_duplicates(groups)

    valid_hash = "a" * 64
    single = DuplicateGroup(valid_hash, [paths[0]], paths[0].stat().st_size, paths[0])
    with pytest.raises(ValueError, match="must contain files"):
        deduplicator.remove_duplicates([single])
    with pytest.raises(ValueError, match="invalid SHA-256"):
        deduplicator.remove_duplicates(
            [DuplicateGroup("bad", list(paths), 1, paths[0])]
        )
    with pytest.raises(ValueError, match="invalid SHA-256"):
        deduplicator.remove_duplicates(
            [DuplicateGroup(None, list(paths), 1, paths[0])]
        )
    with pytest.raises(ValueError, match="invalid SHA-256"):
        deduplicator.remove_duplicates(
            [DuplicateGroup("g" * 64, list(paths), 1, paths[0])]
        )
    with pytest.raises(TypeError, match="files must be a sequence"):
        deduplicator.remove_duplicates(
            [DuplicateGroup(valid_hash, "bad", 1, paths[0])]
        )
    with pytest.raises(TypeError, match="DuplicateGroup"):
        deduplicator.remove_duplicates([object()])
    with pytest.raises(TypeError, match="sequence"):
        deduplicator.remove_duplicates("bad")
    with pytest.raises(TypeError, match="dry_run"):
        deduplicator.remove_duplicates([], dry_run=1)


def test_remove_rejects_duplicate_paths_missing_keep_and_unreadable_snapshot(
    monkeypatch,
    tmp_path,
) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    group = groups[0]
    with pytest.raises(ValueError, match="duplicate paths"):
        deduplicator.remove_duplicates(
            [
                DuplicateGroup(
                    group.file_hash,
                    [paths[0], paths[0]],
                    paths[0].stat().st_size * 2,
                    paths[0],
                )
            ]
        )
    with pytest.raises(ValueError, match="keep_file is not in"):
        deduplicator.remove_duplicates(
            [
                DuplicateGroup(
                    group.file_hash,
                    list(paths),
                    group.total_size,
                    tmp_path / "absent.bin",
                )
            ]
        )

    original_snapshot = deduplicator._snapshot_file
    failed = paths[0].resolve()

    def unreadable_snapshot(path):
        return None if Path(path) == failed else original_snapshot(path)

    monkeypatch.setattr(deduplicator, "_snapshot_file", unreadable_snapshot)
    with pytest.raises(RuntimeError, match="Unable to verify"):
        deduplicator.remove_duplicates(groups)


def test_remove_accepts_verified_snapshots_without_inode_identity(
    monkeypatch,
    tmp_path,
) -> None:
    deduplicator, groups, _paths = _duplicate_project(tmp_path)
    original_snapshot = deduplicator._snapshot_file

    def no_identity(path):
        snapshot = original_snapshot(path)
        assert snapshot is not None
        return module._FileSnapshot(
            path=snapshot.path,
            sha256=snapshot.sha256,
            size=snapshot.size,
            mtime_ns=snapshot.mtime_ns,
            identity=None,
        )

    monkeypatch.setattr(deduplicator, "_snapshot_file", no_identity)
    assert deduplicator.remove_duplicates(groups)[0] == 1


def test_remove_rejects_outside_paths_total_mismatch_and_reused_victims(
    tmp_path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    inside = project / "inside.bin"
    outside = tmp_path / "outside.bin"
    inside.write_bytes(b"same")
    outside.write_bytes(b"same")
    deduplicator = _deduplicator(project)
    digest = deduplicator.calculate_file_hash(inside)
    outside_group = DuplicateGroup(
        digest,
        [inside, outside],
        inside.stat().st_size + outside.stat().st_size,
        inside,
    )
    with pytest.raises(ValueError, match="project boundary"):
        deduplicator.remove_duplicates([outside_group])

    deduplicator, groups, _paths = _duplicate_project(project / "nested")
    groups[0].total_size += 1
    with pytest.raises(RuntimeError, match="total_size"):
        deduplicator.remove_duplicates(groups)

    deduplicator, groups, _paths = _duplicate_project(project / "other")
    duplicated_group = deepcopy(groups[0])
    with pytest.raises(ValueError, match="multiple groups"):
        deduplicator.remove_duplicates([groups[0], duplicated_group])


def test_remove_rejects_symlinks_and_hard_link_aliases(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    first = project / "a.bin"
    first.write_bytes(b"same")
    deduplicator = _deduplicator(project)
    digest = deduplicator.calculate_file_hash(first)

    hard_link = project / "hard.bin"
    try:
        os.link(first, hard_link)
    except OSError:
        pytest.skip("Hard links are unavailable on this filesystem")
    hard_group = DuplicateGroup(
        digest,
        [first, hard_link],
        first.stat().st_size + hard_link.stat().st_size,
        first,
    )
    with pytest.raises(ValueError, match="hard-link"):
        deduplicator.remove_duplicates([hard_group])

    symbolic = project / "symbolic.bin"
    try:
        symbolic.symlink_to(first)
    except OSError:
        return
    symbolic_group = DuplicateGroup(
        digest,
        [first, symbolic],
        first.stat().st_size * 2,
        first,
    )
    with pytest.raises(ValueError, match="symbolic link"):
        deduplicator.remove_duplicates([symbolic_group])


def test_quarantine_rolls_back_prior_moves_when_a_later_move_fails(
    monkeypatch,
    tmp_path,
) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path, count=3)
    original_replace = Path.replace
    failing_source = paths[2].resolve()

    def fail_later_move(path, target):
        if Path(path).resolve() == failing_source:
            raise OSError("move failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_later_move)

    with pytest.raises(RuntimeError, match="rolled back"):
        deduplicator.remove_duplicates(
            groups,
            dry_run=False,
            confirmation=TOKEN,
        )
    assert all(path.exists() for path in paths)


def test_quarantine_detects_post_move_change_and_incomplete_rollback(
    monkeypatch,
    tmp_path,
) -> None:
    changed, changed_groups, changed_paths = _duplicate_project(tmp_path / "changed")
    original_replace = Path.replace
    changed_victim = next(
        path.resolve()
        for path in changed_paths
        if path.resolve() != changed_groups[0].keep_file
    )

    def mutate_destination(path, target):
        result = original_replace(path, target)
        if Path(path) == changed_victim:
            Path(target).write_bytes(b"x" * len(b"identical-content"))
        return result

    monkeypatch.setattr(Path, "replace", mutate_destination)
    with pytest.raises(RuntimeError, match="rolled back"):
        changed.remove_duplicates(
            changed_groups,
            dry_run=False,
            confirmation=TOKEN,
        )
    assert changed_victim.exists()

    monkeypatch.undo()
    broken, broken_groups, broken_paths = _duplicate_project(
        tmp_path / "incomplete",
        count=3,
    )
    original_replace = Path.replace
    failing_source = broken_paths[2].resolve()
    first_victim = broken_paths[1].resolve()

    def fail_move_and_rollback(path, target):
        current = Path(path)
        if current.resolve() == failing_source:
            raise OSError("move failed")
        if current.name == first_victim.name and "files" in current.parts:
            raise OSError("rollback failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_move_and_rollback)
    with pytest.raises(RuntimeError, match="rollback was incomplete"):
        broken.remove_duplicates(
            broken_groups,
            dry_run=False,
            confirmation=TOKEN,
        )


def test_quarantine_manifest_tampering_is_rejected(tmp_path) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    deduplicator.remove_duplicates(groups, dry_run=False, confirmation=TOKEN)
    manifest = deduplicator.last_manifest
    assert manifest is not None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["files"][0]["original"] = "../outside.bin"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="safe relative path"):
        deduplicator.restore_duplicates(manifest, confirmation=TOKEN)
    assert sum(path.exists() for path in paths) == 1


def test_quarantine_rejects_unverified_direct_records(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    quarantine = AssetQuarantine(
        project,
        project / "runs" / "quarantine",
        TOKEN,
        4,
    )
    source = project / "asset.bin"
    source.write_bytes(b"asset")
    digest = module.AssetDeduplicator(
        config=_config(),
        project_root=project,
    ).calculate_file_hash(source)
    record = QuarantineRecord(source, digest, source.stat().st_size)

    with pytest.raises(PermissionError, match="confirmation"):
        quarantine.quarantine([record], confirmation="wrong")
    with pytest.raises(ValueError, match="At least one"):
        quarantine.quarantine([], confirmation=TOKEN)
    with pytest.raises(TypeError, match="QuarantineRecord"):
        quarantine.quarantine([object()], confirmation=TOKEN)
    with pytest.raises(ValueError, match="more than once"):
        quarantine.quarantine([record, record], confirmation=TOKEN)

    source.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="size changed"):
        quarantine.quarantine([record], confirmation=TOKEN)

    missing = project / "missing.bin"
    with pytest.raises(FileNotFoundError, match="not found"):
        quarantine.quarantine(
            [QuarantineRecord(missing, digest, 5)],
            confirmation=TOKEN,
        )
    same_size = project / "same-size.bin"
    same_size.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="content changed"):
        quarantine.quarantine(
            [QuarantineRecord(same_size, digest, 5)],
            confirmation=TOKEN,
        )


def test_quarantine_rejects_symbolic_source(monkeypatch, tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    source = project / "asset.bin"
    source.write_bytes(b"asset")
    quarantine = AssetQuarantine(
        project,
        project / "runs" / "quarantine",
        TOKEN,
        4,
    )
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == source or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        quarantine.quarantine(
            [QuarantineRecord(source, "0" * 64, 5)],
            confirmation=TOKEN,
        )


def test_restore_rejects_outside_invalid_and_existing_targets(tmp_path) -> None:
    deduplicator, groups, paths = _duplicate_project(tmp_path)
    deduplicator.remove_duplicates(groups, dry_run=False, confirmation=TOKEN)
    manifest = deduplicator.last_manifest
    assert manifest is not None
    victim = next(path for path in paths if not path.exists())

    with pytest.raises(ValueError, match="project boundary"):
        deduplicator.restore_duplicates(
            tmp_path / "outside.json",
            confirmation=TOKEN,
        )

    original_payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid quarantine manifest"):
        deduplicator.restore_duplicates(manifest, confirmation=TOKEN)

    manifest.write_text(json.dumps(original_payload), encoding="utf-8")
    victim.write_bytes(b"occupied")
    with pytest.raises(FileExistsError, match="already exists"):
        deduplicator.restore_duplicates(manifest, confirmation=TOKEN)


@pytest.mark.parametrize(
    "case",
    [
        "schema",
        "files-string",
        "record-type",
        "missing-original",
        "dot-original",
        "windows-original",
        "outside-quarantine",
        "duplicate-record",
        "missing-quarantine",
        "bad-digest-type",
        "bad-digest-length",
        "bad-digest-hex",
        "bad-size-type",
        "bad-size-bool",
        "bad-size-negative",
        "size-changed",
        "content-changed",
        "existing-original",
    ],
)
def test_restore_manifest_contract_rejections(tmp_path, case) -> None:
    quarantine, manifest, payload, quarantined, original = _manifest_case(
        tmp_path / case
    )
    record = payload["files"][0]
    if case == "schema":
        payload["schema_version"] = 2
    elif case == "files-string":
        payload["files"] = "bad"
    elif case == "record-type":
        payload["files"] = ["bad"]
    elif case == "missing-original":
        record["original"] = None
    elif case == "dot-original":
        record["original"] = "."
    elif case == "windows-original":
        record["original"] = r"C:\outside.bin"
    elif case == "outside-quarantine":
        record["quarantined"] = "runs/quarantine/outside.bin"
    elif case == "duplicate-record":
        payload["files"].append(dict(record))
    elif case == "missing-quarantine":
        quarantined.unlink()
    elif case == "bad-digest-type":
        record["sha256"] = None
    elif case == "bad-digest-length":
        record["sha256"] = "0"
    elif case == "bad-digest-hex":
        record["sha256"] = "g" * 64
    elif case == "bad-size-type":
        record["size"] = "5"
    elif case == "bad-size-bool":
        record["size"] = True
    elif case == "bad-size-negative":
        record["size"] = -1
    elif case == "size-changed":
        record["size"] = 6
    elif case == "content-changed":
        record["sha256"] = "0" * 64
    elif case == "existing-original":
        original.parent.mkdir(parents=True)
        original.write_bytes(b"occupied")
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        (
            ValueError,
            FileNotFoundError,
            FileExistsError,
            RuntimeError,
        )
    ):
        quarantine.restore(manifest, confirmation=TOKEN)


def test_restore_rejects_symlink_and_missing_manifest(monkeypatch, tmp_path) -> None:
    quarantine, manifest, _payload, _quarantined, _original = _manifest_case(
        tmp_path
    )
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == manifest or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        quarantine.restore(manifest, confirmation=TOKEN)

    monkeypatch.undo()
    with pytest.raises(FileNotFoundError, match="not found"):
        quarantine.restore(
            manifest.parent / "missing.json",
            confirmation=TOKEN,
        )


@pytest.mark.parametrize("incomplete", [False, True])
def test_restore_rolls_back_prior_moves_on_failure(
    monkeypatch,
    tmp_path,
    incomplete,
) -> None:
    root = tmp_path / str(incomplete)
    deduplicator, groups, paths = _duplicate_project(root, count=3)
    deduplicator.remove_duplicates(groups, dry_run=False, confirmation=TOKEN)
    manifest = deduplicator.last_manifest
    assert manifest is not None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    quarantined = [root / record["quarantined"] for record in payload["files"]]
    originals = [root / record["original"] for record in payload["files"]]
    original_replace = Path.replace

    def fail_restore(path, target):
        current = Path(path)
        if current == quarantined[1]:
            raise OSError("restore failed")
        if incomplete and current == originals[0]:
            raise OSError("rollback failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_restore)
    expected = "rollback was incomplete" if incomplete else "rolled back"
    with pytest.raises(RuntimeError, match=expected):
        deduplicator.restore_duplicates(manifest, confirmation=TOKEN)
    if not incomplete:
        assert all(not path.exists() for path in originals)
        assert all(path.exists() for path in quarantined)


def test_factory_preserves_configurable_constructor_contract(tmp_path) -> None:
    deduplicator = create_asset_deduplicator(
        chunk_size=8,
        config=_config(),
        project_root=tmp_path,
    )

    assert isinstance(deduplicator, AssetDeduplicator)
    assert deduplicator.chunk_size == 8
    assert deduplicator.remove_duplicates([]) == (0, 0)
    with pytest.raises(ValueError, match="project boundary"):
        AssetQuarantine(
            tmp_path,
            tmp_path.parent / "outside",
            TOKEN,
            4,
        )


def test_atomic_manifest_writer_removes_temporary_file_on_failure(
    monkeypatch,
    tmp_path,
) -> None:
    target = tmp_path / "manifest.json"

    def fail_replace(_self, _target):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        storage_module.AssetQuarantine._write_json_atomic(target, {"ok": True})
    assert list(tmp_path.iterdir()) == []
