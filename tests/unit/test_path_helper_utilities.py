import os
import time
from pathlib import Path

import pytest

from yolov8.utils.common.path import PathHelper, format_path_for_display


class _Config:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_path_helper_exposes_temp_cleanup_usage_and_md5(tmp_path):
    temp_root = tmp_path / "temp"
    stale_dir = temp_root / "stale"
    stale_dir.mkdir(parents=True)
    stale_file = stale_dir / "old.txt"
    stale_file.write_text("old", encoding="utf-8")
    old_time = time.time() - 3 * 24 * 3600
    os.utime(stale_file, (old_time, old_time))

    keep_file = temp_root / "keep.txt"
    keep_file.write_text("keep", encoding="utf-8")

    helper = PathHelper(
        _Config(
            {
                "paths.temp.root": str(temp_root),
                "paths.temp.cleanup_max_age_days": "1",
                "paths.logs.root": str(tmp_path / "logs"),
            }
        )
    )

    assert helper.calculate_md5(keep_file) == "18ccf61d533b600bbf5a963359223fe4"
    before = helper.get_path_usage("paths.temp.root")
    assert before["exists"] is True
    assert before["file_count"] == 2

    stats = helper.cleanup_temp_paths()

    assert stats["files_deleted"] == 1
    assert stale_file.exists() is False
    assert keep_file.exists() is True
    after = helper.get_path_usage("paths.temp.root")
    assert after["file_count"] == 1


def test_safe_path_join_rejects_absolute_escape(tmp_path):
    helper = PathHelper(_Config())
    helper.base_dir = tmp_path / "workspace"
    helper.project_root = helper.base_dir
    helper.base_dir.mkdir()
    outside = tmp_path / "outside" / "file.txt"

    with pytest.raises(ValueError, match="Unsafe path"):
        helper.safe_path_join(outside)


def test_root_weights_dir_uses_configured_path(tmp_path):
    configured_weights = tmp_path / "custom_weights"
    helper = PathHelper(_Config({"paths.weights": str(configured_weights)}))

    result = helper.get_root_weights_dir(create=True)

    assert result == configured_weights
    assert result.exists()


def test_model_dir_uses_repository_root_for_relative_config():
    helper = PathHelper(_Config({"model.dir": "yolov8/weights"}))

    assert helper.get_model_dir() == helper.base_dir / "yolov8" / "weights"


def test_format_path_for_display_uses_package_import():
    text = format_path_for_display(Path("some") / "very" / "long" / "path.txt", max_length=16)

    assert isinstance(text, str)
    assert text
