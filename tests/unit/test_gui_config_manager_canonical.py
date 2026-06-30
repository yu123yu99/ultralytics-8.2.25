from yolov8.utils.config_migration import canonicalize_config_key


class _DummyConfigManager:
    def __init__(self, data: dict):
        self.data = data
        self.saved = False

    def get(self, key: str, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value if value is not None else default

    def set(self, key: str, value):
        canonical_key = canonicalize_config_key(key)
        cursor = self.data
        parts = canonical_key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value

    def save(self):
        self.saved = True


def test_gui_config_manager_prefers_canonical_prediction_helpers(monkeypatch):
    import yolov8.config.config_utils as config_utils

    dummy = _DummyConfigManager(
        {
            "model": {"type": "legacy.pt"},
            "detection": {
                "confidence_threshold": 0.66,
                "iou_threshold": 0.31,
                "max_detections": 88,
            },
            "inference": {
                "img_size": 896,
                "half_precision": True,
                "device": "cpu",
            },
        }
    )
    monkeypatch.setattr(config_utils, "get_config_manager", lambda: dummy)

    gui_cfg = config_utils.GUIConfigManager()
    params = gui_cfg.get_prediction_params()

    assert gui_cfg.get_model_path("fallback.pt") == "legacy.pt"
    assert gui_cfg.get_prediction_max_det() == 88
    assert params == {
        "conf": 0.66,
        "iou": 0.31,
        "device": "cpu",
        "imgsz": 896,
        "half": True,
    }


def test_gui_config_manager_sets_canonical_model_path(monkeypatch):
    import yolov8.config.config_utils as config_utils

    dummy = _DummyConfigManager({})
    monkeypatch.setattr(config_utils, "get_config_manager", lambda: dummy)

    gui_cfg = config_utils.GUIConfigManager()
    gui_cfg.set_model_path("weights/new.pt")

    assert dummy.data["prediction"]["model_path"] == "weights/new.pt"


def test_gui_config_manager_prefers_training_model_path_when_available(monkeypatch):
    import yolov8.config.config_utils as config_utils

    dummy = _DummyConfigManager(
        {
            "training": {"model_path": "weights/train.pt"},
            "prediction": {"model_path": "weights/predict.pt"},
        }
    )
    monkeypatch.setattr(config_utils, "get_config_manager", lambda: dummy)

    gui_cfg = config_utils.GUIConfigManager()

    assert gui_cfg.get_training_model_path("fallback.pt") == "weights/train.pt"


def test_gui_config_manager_uses_shared_default_model_path(monkeypatch):
    import yolov8.config.config_utils as config_utils

    dummy = _DummyConfigManager({})
    monkeypatch.setattr(config_utils, "get_config_manager", lambda: dummy)

    gui_cfg = config_utils.GUIConfigManager()

    assert gui_cfg.get_model_path() == config_utils.DEFAULT_MODEL_PATH
    assert gui_cfg.get_training_model_path() == config_utils.DEFAULT_MODEL_PATH
