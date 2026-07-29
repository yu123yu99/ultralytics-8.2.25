from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.utils.data import hard_example_mining as module
from yolov8.utils.data.hard_example_mining_config import (
    HardExampleMiningSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _config(**overrides):
    section = {
        "project_root": ".",
        "root_dir": "data/hard_examples",
        "confidence_min": 0.2,
        "confidence_max": 0.45,
        "max_samples_per_run": 10,
        "max_storage_mb": 10,
        "min_free_disk_ratio": 0.05,
        "image_extension": ".jpg",
        "jpeg_quality": 90,
    }
    section.update(overrides)
    return {"hard_example_mining": section}


def _miner(root: Path, **overrides):
    return module.HardExampleMiner(
        config=_config(**overrides),
        project_root=root,
    )


def _hard_detection(**overrides):
    detection = {
        "class_id": 1,
        "conf": 0.3,
        "box": [1, 2, 10, 12],
    }
    detection.update(overrides)
    return detection


def test_canonical_configuration_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["hard_example_mining"])

    assert all(section == sections[0] for section in sections[1:])
    settings = HardExampleMiningSettings.from_config(
        {"hard_example_mining": sections[0]}
    )
    assert settings.root_dir == "data/hard_examples"
    assert settings.max_samples_per_run == 100
    assert settings.max_storage_mb == 10240
    assert settings.min_free_disk_ratio == 0.05


def test_configuration_supports_flat_keyword_only_and_global_sources() -> None:
    nested = _config()
    flat = {
        f"hard_example_mining.{key}": value
        for key, value in nested["hard_example_mining"].items()
    }

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert HardExampleMiningSettings.from_config(flat).jpeg_quality == 90
    assert (
        HardExampleMiningSettings.from_config(KeywordOnlyGetter()).confidence_min
        == 0.2
    )
    assert HardExampleMiningSettings.from_config().max_samples_per_run == 100


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"project_root": r"C:\outside"}, "safe relative path"),
        ({"root_dir": ".."}, "safe relative path"),
        ({"confidence_min": True}, "finite probability"),
        ({"confidence_max": 1.1}, "finite probability"),
        (
            {"confidence_min": 0.6, "confidence_max": 0.4},
            "cannot exceed",
        ),
        ({"confidence_min": "bad"}, "finite probability"),
        ({"max_samples_per_run": True}, "positive integer"),
        ({"max_samples_per_run": "bad"}, "positive integer"),
        ({"max_samples_per_run": 0}, "positive integer"),
        ({"max_storage_mb": True}, "positive finite"),
        ({"max_storage_mb": "bad"}, "positive finite"),
        ({"max_storage_mb": float("nan")}, "positive finite"),
        ({"min_free_disk_ratio": 0}, "finite probability"),
        ({"image_extension": ""}, "non-empty string"),
        ({"image_extension": 1}, "non-empty string"),
        ({"image_extension": ".bmp"}, "Unsupported"),
        ({"jpeg_quality": 101}, "cannot exceed"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        HardExampleMiningSettings.from_config(_config(**overrides))


def test_configuration_rejects_missing_and_non_getter_sources() -> None:
    missing = _config()
    del missing["hard_example_mining"]["root_dir"]
    with pytest.raises(ValueError, match="Missing hard-example mining config"):
        HardExampleMiningSettings.from_config(missing)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        HardExampleMiningSettings.from_config(object())


def test_module_import_does_not_eagerly_create_default_archive(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    module._default_miner = None
    archive = tmp_path / "data" / "hard_examples"

    assert not archive.exists()
    first = module.get_hard_example_miner()
    second = module.hem_miner

    assert first is second
    assert archive.is_dir()
    assert "hem_miner" in dir(module)
    with pytest.raises(AttributeError, match="missing"):
        module.__getattr__("missing")
    module._default_miner = None


def test_constructor_enforces_boundary_directories_and_falsey_logger(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ValueError, match="project boundary"):
        module.HardExampleMiner(
            tmp_path / "outside",
            config=_config(),
            project_root=project,
        )

    blocked = project / "blocked"
    blocked.write_text("file", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        module.HardExampleMiner(
            blocked,
            config=_config(),
            project_root=project,
        )

    class FalseyLogger:
        def __init__(self):
            self.warnings = []
            self.infos = []

        def __bool__(self):
            return False

        def warning(self, message, *args):
            self.warnings.append(message % args)

        def info(self, message, *args):
            self.infos.append(message % args)

    logger = FalseyLogger()
    miner = module.HardExampleMiner(
        "archive",
        config=_config(),
        project_root=project,
        logger=logger,
    )
    assert miner.logger is logger
    assert miner.root_dir == (project / "archive").resolve()
    assert miner.max_storage_gb == pytest.approx(10 / 1024)


def test_constructor_and_runtime_reject_symbolic_directories(
    monkeypatch,
    tmp_path,
) -> None:
    root = tmp_path / "archive"
    original_is_symlink = Path.is_symlink

    def root_is_symlink(path):
        return Path(path) == root or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", root_is_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        module.HardExampleMiner(
            root,
            config=_config(),
            project_root=tmp_path,
        )

    monkeypatch.undo()
    miner = _miner(tmp_path / "runtime")
    image_dir = miner.img_dir

    def image_dir_is_symlink(path):
        return Path(path) == image_dir or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", image_dir_is_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        miner._ensure_dirs()


def test_process_frame_archives_one_atomic_pair_for_multiple_detections(
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.full((16, 20, 3), 127, dtype=np.uint8)
    detections = [
        _hard_detection(),
        _hard_detection(cls=2, class_id=None, bbox=[2, 3, 9, 11], box=None),
        _hard_detection(conf=0.9),
        "bad",
        _hard_detection(conf=np.nan),
        _hard_detection(class_id=-1),
        _hard_detection(box=[1, 2, 3]),
    ]
    detections[1] = {"cls": 2, "conf": 0.45, "bbox": [2, 3, 9, 11]}

    archived = miner.process_frame(frame, detections)

    assert isinstance(archived, module.ArchivedHardExample)
    assert archived.detection_count == 2
    assert archived.image_path.is_file()
    assert archived.metadata_path.is_file()
    assert cv2.imread(str(archived.image_path)).shape == frame.shape
    metadata = json.loads(archived.metadata_path.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["sample_id"] == archived.sample_id
    assert metadata["image"] == f"images/{archived.image_path.name}"
    assert len(metadata["detections"]) == 2
    assert metadata["detections"][1]["class_id"] == 2
    assert metadata["detections"][1]["box"] == [2.0, 3.0, 9.0, 11.0]
    assert len(list(miner.img_dir.iterdir())) == 1
    assert len(list(miner.meta_dir.iterdir())) == 1
    stats = miner.get_statistics()
    assert stats["frames_processed"] == 1
    assert stats["detections_rejected"] == 4
    assert stats["samples_archived"] == 1


def test_process_frame_validates_container_and_skips_non_hard_detections(
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    with pytest.raises(TypeError, match="sequence"):
        miner.process_frame(np.zeros((2, 2, 3), dtype=np.uint8), "bad")

    assert miner.process_frame(None, []) is None
    assert (
        miner.process_frame(
            None,
            [
                _hard_detection(conf=0.1),
                _hard_detection(conf=0.9),
            ],
        )
        is None
    )
    assert miner.get_statistics()["frames_processed"] == 2


def test_confidence_aliases_are_round_trip_safe_and_conflicts_are_rejected(
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    common = {"class_id": 1, "box": [1, 2, 3, 4]}

    selected = miner._select_hard_detections(
        [
            {**common, "confidence": 0.3},
            {**common, "conf": 0.3, "confidence": 0.3},
            {**common, "conf": 0.3, "confidence": 0.4},
            common,
        ]
    )

    assert [item["confidence"] for item in selected] == [0.3, 0.3]
    assert miner.get_statistics()["detections_rejected"] == 2


@pytest.mark.parametrize(
    "detection",
    [
        _hard_detection(conf=True),
        _hard_detection(conf=float("inf")),
        _hard_detection(conf="bad"),
        _hard_detection(class_id=1.5),
        _hard_detection(class_id=True),
        _hard_detection(box=None),
        _hard_detection(box=[1, 2, 3, float("nan")]),
        _hard_detection(box=["bad", 2, 3, 4]),
    ],
)
def test_malformed_hard_detections_are_rejected_without_writes(
    tmp_path,
    detection,
) -> None:
    miner = _miner(tmp_path)

    assert (
        miner.process_frame(
            np.zeros((2, 2, 3), dtype=np.uint8),
            [detection],
        )
        is None
    )
    assert miner.get_statistics()["detections_rejected"] == 1
    assert list(miner.img_dir.iterdir()) == []


def test_valid_hard_detection_still_validates_frame(tmp_path) -> None:
    with pytest.raises(TypeError, match="numpy array"):
        _miner(tmp_path).process_frame(None, [_hard_detection()])


def test_sample_limit_fuses_and_reset_run_allows_new_archive(tmp_path) -> None:
    miner = _miner(tmp_path, max_samples_per_run=1)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    assert miner.process_frame(frame, [_hard_detection()]) is not None
    assert miner.process_frame(frame, [_hard_detection()]) is None
    blocked = miner.get_statistics()
    assert blocked["samples_archived"] == 1
    assert blocked["quota_blocks"] == 1
    assert blocked["is_fused"]
    assert "maximum samples" in blocked["fuse_reason"]

    miner.reset_run()
    assert not miner.get_statistics()["is_fused"]
    assert miner.process_frame(frame, [_hard_detection()]) is not None


def test_concurrent_processing_cannot_exceed_sample_limit(tmp_path) -> None:
    miner = _miner(tmp_path, max_samples_per_run=4)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _index: miner.process_frame(frame, [_hard_detection()]),
                range(20),
            )
        )

    assert sum(result is not None for result in results) == 4
    assert len(list(miner.img_dir.glob("*.jpg"))) == 4
    assert len(list(miner.meta_dir.glob("*.json"))) == 4
    assert miner.get_statistics()["quota_blocks"] == 16


def test_quota_fails_closed_for_low_space_invalid_usage_and_errors(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(
        module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=100, free=1),
    )
    assert miner.process_frame(frame, [_hard_detection()]) is None
    assert "free disk ratio" in miner.get_statistics()["fuse_reason"]

    monkeypatch.setattr(
        module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=0, free=0),
    )
    assert not miner._check_storage_quota()
    assert "quota check failed" in miner.get_statistics()["fuse_reason"]

    def fail_usage(_path):
        raise OSError("disk unavailable")

    monkeypatch.setattr(module.shutil, "disk_usage", fail_usage)
    assert not miner._check_storage_quota()
    assert "disk unavailable" in miner.get_statistics()["fuse_reason"]


def test_storage_quota_counts_regular_files_and_recovers_fuse(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path, max_storage_mb=0.000001)
    (miner.root_dir / "existing.bin").write_bytes(b"large")
    monkeypatch.setattr(
        module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=100, free=100),
    )

    assert not miner._check_storage_quota()
    assert "storage quota" in miner.get_statistics()["fuse_reason"]

    (miner.root_dir / "existing.bin").unlink()
    assert miner._check_storage_quota()
    assert not miner.get_statistics()["is_fused"]
    assert miner.get_statistics()["fuse_reason"] is None


def test_directory_size_skips_symbolic_entries(monkeypatch, tmp_path) -> None:
    miner = _miner(tmp_path)
    payload = miner.root_dir / "payload.bin"
    payload.write_bytes(b"12345")
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == payload or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    assert miner._directory_size() == 0


def test_quota_fails_closed_when_archive_path_escapes_root(monkeypatch, tmp_path) -> None:
    miner = _miner(tmp_path)
    monkeypatch.setattr(
        module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=100, free=100),
    )
    monkeypatch.setattr(
        miner,
        "_directory_size",
        lambda: (_ for _ in ()).throw(ValueError("archive path escaped root")),
    )

    assert not miner._check_storage_quota()
    assert "archive path escaped root" in miner.get_statistics()["fuse_reason"]


def test_encoder_failures_do_not_create_partial_pairs(monkeypatch, tmp_path) -> None:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    miner = _miner(tmp_path / "false")
    monkeypatch.setattr(
        module.cv2,
        "imencode",
        lambda *_args: (False, np.array([], dtype=np.uint8)),
    )
    with pytest.raises(OSError, match="encode"):
        miner.process_frame(frame, [_hard_detection()])
    assert list(miner.img_dir.iterdir()) == []

    monkeypatch.undo()
    miner = _miner(tmp_path / "raise")

    def fail_encode(*_args):
        raise cv2.error("failed")

    monkeypatch.setattr(module.cv2, "imencode", fail_encode)
    with pytest.raises(OSError, match="encode"):
        miner.process_frame(frame, [_hard_detection()])
    assert list(miner.meta_dir.iterdir()) == []


def test_second_pair_commit_failure_rolls_back_first_file(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    original_replace = os.replace
    replacements = []

    def fail_metadata_replace(source, destination):
        replacements.append((Path(source), Path(destination)))
        if Path(destination).suffix == ".json":
            raise OSError("metadata replace failed")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_metadata_replace)

    with pytest.raises(OSError, match="metadata replace failed"):
        miner.process_frame(frame, [_hard_detection()])
    assert list(miner.img_dir.iterdir()) == []
    assert list(miner.meta_dir.iterdir()) == []
    assert len(replacements) == 2


def test_pair_rollback_failure_is_reported(monkeypatch, tmp_path) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    original_replace = os.replace
    original_unlink = Path.unlink

    def fail_metadata_replace(source, destination):
        if Path(destination).suffix == ".json":
            raise OSError("metadata replace failed")
        return original_replace(source, destination)

    def fail_image_rollback(path, *args, **kwargs):
        if Path(path).suffix == ".jpg" and not Path(path).name.startswith("."):
            raise OSError("rollback failed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(module.os, "replace", fail_metadata_replace)
    monkeypatch.setattr(Path, "unlink", fail_image_rollback)

    with pytest.raises(RuntimeError, match="rollback was incomplete"):
        miner.process_frame(frame, [_hard_detection()])


def test_post_write_verification_failure_rolls_back_pair(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    original_is_file = Path.is_file

    def hide_metadata(path):
        candidate = Path(path)
        if candidate.parent == miner.meta_dir and candidate.suffix == ".json":
            return False
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", hide_metadata)
    with pytest.raises(OSError, match="post-write verification"):
        miner.process_frame(frame, [_hard_detection()])
    assert list(miner.img_dir.iterdir()) == []
    assert list(miner.meta_dir.iterdir()) == []


def test_staging_cleanup_failure_is_logged_without_masking_original_error(
    monkeypatch,
    tmp_path,
) -> None:
    class Logger:
        def __init__(self):
            self.warnings = []

        def warning(self, message, *args):
            self.warnings.append(message % args)

        def info(self, *_args):
            return None

    logger = Logger()
    miner = module.HardExampleMiner(
        config=_config(),
        project_root=tmp_path,
        logger=logger,
    )
    original_unlink = Path.unlink

    def fail_replace(_source, _destination):
        raise OSError("replace failed")

    def fail_staging_cleanup(path, *args, **kwargs):
        if Path(path).name.startswith("."):
            raise OSError("cleanup failed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(module.os, "replace", fail_replace)
    monkeypatch.setattr(Path, "unlink", fail_staging_cleanup)

    with pytest.raises(OSError, match="replace failed"):
        miner.process_frame(
            np.zeros((2, 2, 3), dtype=np.uint8),
            [_hard_detection()],
        )
    assert len(logger.warnings) == 2
    assert all("staging file" in warning for warning in logger.warnings)


def test_png_archive_and_finite_number_boundaries(tmp_path) -> None:
    miner = _miner(tmp_path, image_extension="png")
    archived = miner.process_frame(
        np.zeros((2, 2, 4), dtype=np.uint8),
        [_hard_detection()],
    )

    assert archived is not None
    assert archived.image_path.suffix == ".png"
    assert cv2.imread(
        str(archived.image_path),
        cv2.IMREAD_UNCHANGED,
    ).shape == (2, 2, 4)
    assert miner._finite_number(True) is None
    assert miner._finite_number("bad") is None
    assert miner._finite_number(float("nan")) is None
    assert miner._finite_number("1.5") == 1.5
