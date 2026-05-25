from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_smoke_dataset_configs_are_portable_relative_paths():
    data_yamls = sorted(path for path in (ROOT / "data").rglob("data.yaml") if "smoke" in path.as_posix())

    assert data_yamls
    for data_yaml in data_yamls:
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        assert config["path"] == ".", data_yaml
        assert config["train"] == "images/train", data_yaml
        assert config["val"] == "images/val", data_yaml
