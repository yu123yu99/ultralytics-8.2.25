from __future__ import annotations

from pathlib import Path

import yaml


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise AssertionError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def test_evaluation_center_defaults_are_complete_and_synchronized():
    paths = [
        Path("config.yaml"),
        Path("config.example.yaml"),
        Path("config.yaml.stable"),
        Path("yolov8/config.yaml"),
        Path("yolov8/config/default_config.yaml"),
    ]
    snapshots = []
    for path in paths:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        defaults = data["gui"]["defaults"]
        snapshots.append(
            {
                "compare_eval_page": defaults["compare_eval_page"],
                "profiler": defaults["profiler"],
            }
        )

    assert all(snapshot == snapshots[0] for snapshot in snapshots[1:])
    compare = snapshots[0]["compare_eval_page"]
    profiler = snapshots[0]["profiler"]
    assert compare["max_models"] >= 2
    assert compare["default_imgsz"] in compare["image_sizes"]
    assert compare["batch_min"] <= compare["batch_size"] <= compare["batch_max"]
    assert compare["workers_min"] <= compare["workers"] <= compare["workers_max"]
    assert 0.0 <= compare["conf_threshold"] <= 1.0
    assert 0.0 <= compare["iou_threshold"] <= 1.0
    assert compare["results_table_min_height"] > 0
    assert compare["support_panel_max_height"] > compare["results_table_min_height"]
    assert profiler["default_imgsz"] in profiler["image_sizes"]
    assert profiler["repeat_min"] <= profiler["repeat_count"] <= profiler["repeat_max"]
    assert profiler["warmup_count"] >= 0
