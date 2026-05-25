import os
from pathlib import Path

from yolov8.utils.common.runtime_paths import (
    build_runtime_root_candidates,
    split_config_path_list,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_legacy_runtime import discover_legacy_runtime


def test_split_config_path_list_supports_lists_pathsep_and_commas():
    assert split_config_path_list(["a", "b,c"]) == ["a", "b", "c"]
    assert split_config_path_list(f"a{os.pathsep}b,c") == ["a", "b", "c"]


def test_runtime_root_candidates_use_configured_search_roots(tmp_path):
    search_root = tmp_path / "runtime_pool"

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.search_roots":
                return [str(search_root)]
            return default

    candidates = build_runtime_root_candidates(
        "yolov7",
        config=_Config(),
        config_search_key="legacy_runtime.search_roots",
        env_search_key="YOLO_LEGACY_RUNTIME_SEARCH_ROOTS",
        default_parent_dirs=("legacy_runtimes",),
        aliases=("yolo7",),
    )

    assert search_root in candidates
    assert search_root / "yolov7" in candidates
    assert search_root / "yolo7" in candidates


def test_discover_legacy_runtime_from_search_roots(tmp_path):
    runtime_dir = tmp_path / "runtime_pool" / "yolov7"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.search_roots":
                return str(tmp_path / "runtime_pool")
            return default

    info = discover_legacy_runtime("yolov7", config=_Config())

    assert info.available is True
    assert Path(info.root_dir) == runtime_dir.resolve()


def test_discover_ecosystem_runtime_from_env_search_root(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    monkeypatch.setenv("YOLO_ECOSYSTEM_RUNTIME_SEARCH_ROOTS", str(runtime_dir))

    class _Config:
        def get(self, key: str, default=None):
            return default

    info = discover_ecosystem_runtime("yolox", config=_Config())

    assert info.available is True
    assert Path(info.root_dir) == runtime_dir.resolve()
