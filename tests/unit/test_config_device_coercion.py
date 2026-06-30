from pathlib import Path

from yolov8.utils.config import get_config


def test_numeric_gpu_device_values_are_loaded_as_strings(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
model:
  device: 0
prediction:
  device: 0
training:
  device: 0
validation:
  device: 0
""".strip(),
        encoding="utf-8",
    )

    cfg = get_config(str(config_path))

    assert cfg.get("model.device") == "0"
    assert cfg.get("prediction.device") == "0"
    assert cfg.get("training.device") == "0"
    assert cfg.get("validation.device") == "0"
