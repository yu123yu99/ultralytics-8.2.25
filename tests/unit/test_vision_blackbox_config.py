from pathlib import Path

from yolov8.utils.vision.vision_blackbox import VisionBlackbox


class _DictCfg:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_vision_blackbox_uses_canonical_blackbox_config(tmp_path):
    output_dir = tmp_path / "canonical"
    cfg = _DictCfg(
        {
            "blackbox.capacity": 3,
            "blackbox.output_dir": str(output_dir),
            "blackbox.max_files": 4,
            "blackbox.max_size_mb": 5.5,
        }
    )

    blackbox = VisionBlackbox(cfg=cfg)

    assert blackbox.buffer.maxlen == 3
    assert blackbox.output_dir == output_dir
    assert blackbox.max_files == 4
    assert blackbox.max_size_mb == 5.5
    assert output_dir.exists()


def test_vision_blackbox_keeps_legacy_vision_blackbox_config_compatibility(tmp_path):
    output_dir = tmp_path / "legacy"
    cfg = _DictCfg(
        {
            "vision.blackbox.capacity": 6,
            "vision.blackbox.output_dir": str(output_dir),
            "vision.blackbox.max_files": 7,
            "vision.blackbox.max_size_mb": 8.5,
        }
    )

    blackbox = VisionBlackbox(cfg=cfg)

    assert blackbox.buffer.maxlen == 6
    assert blackbox.output_dir == output_dir
    assert blackbox.max_files == 7
    assert blackbox.max_size_mb == 8.5
    assert output_dir.exists()
