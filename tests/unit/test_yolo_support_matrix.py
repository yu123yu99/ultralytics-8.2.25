from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix, support_matrix_model_specs


def test_support_matrix_specs_cover_key_families():
    specs = support_matrix_model_specs()
    families = {(family, task) for family, task, _ in specs}

    assert ("yolo26", "detect") in families
    assert ("yolo12", "segment") in families
    assert ("yolov4", "detect") in families
    assert ("yolov3", "detect") in families
    assert ("yolox", "detect") in families
    assert ("ppyoloe", "detect") in families
    assert ("yolov5", "classify") in families
    assert ("yolov5", "segment") in families
    assert ("yolov6", "classify") in families
    assert ("yolov6", "segment") in families
    assert ("yolov7", "classify") in families
    assert ("yolov7", "segment") in families
    assert ("yolov9", "classify") in families
    assert ("yolov9", "segment") in families


def test_build_yolo_support_matrix_returns_profiles():
    profiles = build_yolo_support_matrix()
    by_name = {(profile.family, profile.task_type): profile for profile in profiles}

    assert ("yolo26", "detect") in by_name
    assert ("yolov4", "detect") in by_name
    assert ("yolov5", "classify") in by_name
    assert ("yolov6", "classify") in by_name
    assert ("yolov7", "segment") in by_name
    assert ("yolov9", "segment") in by_name
    assert ("sam", "segment") in by_name
    assert by_name[("yolo26", "detect")].version == "YOLO26"
    assert by_name[("yolov4", "detect")].task_label
    assert by_name[("yolov5", "classify")].task_type == "classify"
    assert by_name[("yolov6", "classify")].capability_enabled("train") is False
    assert by_name[("yolov7", "segment")].capability_enabled("validate") is False
    assert by_name[("yolov9", "segment")].task_type == "segment"


def test_build_yolo_support_matrix_enables_yolov6_classify_when_compatible_layout_exists(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "cls").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (yolov6_dir / "cls" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (yolov6_dir / "cls" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (yolov6_dir / "cls" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (yolov6_dir / "cls" / "export.py").write_text("print('cls export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            return default

    profiles = build_yolo_support_matrix(config=_Config())
    by_name = {(profile.family, profile.task_type): profile for profile in profiles}
    yolov6_cls = by_name[("yolov6", "classify")]

    assert yolov6_cls.capability_enabled("train") is True
    assert yolov6_cls.capability_enabled("validate") is True
    assert yolov6_cls.capability_enabled("predict") is True
    assert yolov6_cls.capability_enabled("export") is True
    assert yolov6_cls.capability_enabled("ab_test") is True
    assert yolov6_cls.capability_enabled("release") is True


def test_build_yolo_support_matrix_enables_yolov6_and_yolov7_detect_export_when_export_scripts_exist(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (yolov6_dir / "export.py").write_text("print('export')\n", encoding="utf-8")

    yolov7_dir = tmp_path / "yolov7"
    yolov7_dir.mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "export.py").write_text("print('export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    profiles = build_yolo_support_matrix(config=_Config())
    by_name = {(item.family, item.task_type): item for item in profiles}

    assert by_name[("yolov6", "detect")].capability_enabled("export") is True
    assert by_name[("yolov7", "detect")].capability_enabled("export") is True
