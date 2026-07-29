from yolov8.utils.config_manager import ConfigManager


def test_config_manager_import() -> None:
    assert ConfigManager is not None
