from yolov8.utils.yolo_family_adapter import (
    build_capability_hint,
    build_model_profile,
    build_validation_metric_cards,
    capability_to_label,
    describe_loaded_model,
    extract_validation_metrics,
    infer_model_family,
    infer_model_task_type,
    infer_model_version,
    primary_metric_value_from_metrics,
    task_prefers_directory_dataset,
    task_type_to_label,
)
import yolov8.utils.yolo_ecosystem_runtime as ecosystem_runtime_module
import yolov8.utils.yolo_family_adapter as adapter_module


class _Branch:
    def __init__(self, map50=0.0, map_value=0.0, mp=0.0, mr=0.0):
        self.map50 = map50
        self.map = map_value
        self.mp = mp
        self.mr = mr


class _SegmentMetrics:
    def __init__(self):
        self.seg = _Branch(0.81, 0.63, 0.79, 0.77)
        self.box = _Branch(0.84, 0.66, 0.82, 0.80)


class _ClassifyMetrics:
    top1 = 0.91
    top5 = 0.98


def test_yolo_family_adapter_infers_family_version_and_task():
    assert infer_model_family("yolov8/weights/yolov8n-cls.pt") == "yolov8"
    assert infer_model_version("yolov8/weights/yolov8n-cls.pt") == "YOLOv8"
    assert infer_model_task_type("yolov8/weights/yolov8n-cls.pt") == "classify"
    assert infer_model_family("yolov8/weights/yolov10n.pt") == "yolo10"
    assert infer_model_version("yolov8/weights/yolov10n.pt") == "YOLO10"
    assert infer_model_family("yolov8/weights/yolo12n-seg.pt") == "yolo12"
    assert infer_model_version("yolov8/weights/yolo12n-seg.pt") == "YOLO12"
    assert infer_model_family("yolov8/weights/yolo26n-pose.pt") == "yolo26"
    assert infer_model_version("yolov8/weights/yolo26n-pose.pt") == "YOLO26"
    assert infer_model_family("yolov8/weights/rtdetr-l.pt") == "rtdetr"
    assert infer_model_family("weights/yolox_s.pth") == "yolox"
    assert infer_model_family("weights/yolor_csp.pt") == "yolor"
    assert infer_model_family("weights/yolov4.weights") == "yolov4"
    assert infer_model_task_type("yolov8/weights/FastSAM-s.pt") == "segment"
    assert capability_to_label("track")
    assert task_type_to_label("pose")
    assert task_prefers_directory_dataset("classify") is True
    assert task_prefers_directory_dataset("detect") is False


def test_yolo_family_adapter_builds_first_class_profile_for_yolo26():
    profile = build_model_profile("yolov8/weights/yolo26n-obb.pt")

    assert profile.family == "yolo26"
    assert profile.version == "YOLO26"
    assert profile.task_type == "obb"
    assert profile.supports_train is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("track") is True
    assert profile.loader_name == "YOLO"


def test_yolo_family_adapter_disables_track_for_classification():
    profile = build_model_profile("yolov8/weights/yolov8n-cls.pt")

    assert profile.supports_track is False
    assert profile.capability_enabled("track") is False
    assert profile.capability_reason("track")
    assert build_capability_hint(profile, "track")


def test_yolo_family_adapter_recovers_family_from_loaded_checkpoint_metadata():
    class _Head:
        pass

    class _LoadedModel:
        task = "detect"
        ckpt = {"train_args": {"model": "yolov8/weights/yolo26n.pt"}}
        model = type(
            "Inner",
            (),
            {
                "yaml": {"yaml_file": "yolo26n.yaml"},
                "model": [_Head()],
            },
        )()

        train = staticmethod(lambda *args, **kwargs: None)
        val = staticmethod(lambda *args, **kwargs: None)
        predict = staticmethod(lambda *args, **kwargs: None)
        export = staticmethod(lambda *args, **kwargs: None)
        track = staticmethod(lambda *args, **kwargs: None)

    profile = describe_loaded_model("runs/detect/exp/weights/best.pt", _LoadedModel(), loader_name="YOLO")

    assert profile.family == "yolo26"
    assert profile.version == "YOLO26"
    assert profile.task_type == "detect"
    assert profile.capability_enabled("export") is True


def test_yolo_family_adapter_extracts_segment_metrics():
    metrics = extract_validation_metrics(
        _SegmentMetrics(),
        task_type="segment",
        family="yolov8",
        version="YOLOv8",
    )

    assert metrics["task_type"] == "segment"
    assert metrics["mAP50"] == 0.81
    assert metrics["Box/mAP50"] == 0.84
    assert metrics["primary_metric_value"] == 0.81
    assert build_validation_metric_cards(metrics, "segment")[0] == ("Seg mAP50", 0.81)


def test_yolo_family_adapter_extracts_classification_metrics():
    metrics = extract_validation_metrics(
        _ClassifyMetrics(),
        task_type="classify",
        family="yolov8",
        version="YOLOv8",
    )

    assert metrics["task_type"] == "classify"
    assert metrics["Top1"] == 0.91
    assert metrics["Top5"] == 0.98
    assert metrics["mAP50"] == 0.91
    assert primary_metric_value_from_metrics(metrics) == 0.91
    cards = build_validation_metric_cards(metrics, "classify")
    assert cards[0] == ("Top1", 0.91)
    assert cards[1] == ("Top5", 0.98)
    assert cards[2][1] is None


def test_yolo_family_adapter_builds_legacy_profile_from_runtime_dir(tmp_path):
    runtime_dir = tmp_path / "yolov5"
    runtime_dir.mkdir()
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolov5s.pt", config=_Config())

    assert profile.family == "yolov5"
    assert profile.supports_train is True
    assert profile.supports_val is True
    assert profile.capability_enabled("export") is False
    assert profile.capability_reason("export")
    assert profile.loader_name == "LegacyRuntimeBridge"


def test_yolo_family_adapter_builds_legacy_classify_and_segment_profiles(tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "segment").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (runtime_dir / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (runtime_dir / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (runtime_dir / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    classify_profile = build_model_profile("weights/yolov5n-cls.pt", config=_Config())
    segment_profile = build_model_profile("weights/yolov5n-seg.pt", config=_Config())

    assert classify_profile.family == "yolov5"
    assert classify_profile.task_type == "classify"
    assert classify_profile.capability_enabled("train") is True
    assert classify_profile.capability_enabled("validate") is True
    assert classify_profile.capability_enabled("report") is True
    assert classify_profile.capability_enabled("predict") is True
    assert classify_profile.capability_enabled("track") is False
    assert classify_profile.capability_enabled("export") is True
    assert classify_profile.capability_enabled("ab_test") is True
    assert classify_profile.capability_enabled("release") is True
    assert any("classify" in note.lower() or "图像分类" in note for note in classify_profile.notes)

    assert segment_profile.family == "yolov5"
    assert segment_profile.task_type == "segment"
    assert segment_profile.capability_enabled("train") is True
    assert segment_profile.capability_enabled("validate") is True
    assert segment_profile.capability_enabled("leaderboard") is True
    assert segment_profile.capability_enabled("predict") is True
    assert segment_profile.capability_enabled("track") is True
    assert segment_profile.capability_enabled("export") is True
    assert segment_profile.capability_enabled("ab_test") is True
    assert segment_profile.capability_enabled("release") is True
    assert any("segment" in note.lower() or "实例分割" in note for note in segment_profile.notes)


def test_yolo_family_adapter_keeps_yolov6_and_yolov7_non_detect_honestly_disabled(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")

    yolov7_dir = tmp_path / "yolov7"
    yolov7_dir.mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    yolov6_cls = build_model_profile("weights/yolov6s-cls.pt", config=_Config())
    yolov7_seg = build_model_profile("weights/yolov7-seg.pt", config=_Config())

    assert yolov6_cls.family == "yolov6"
    assert yolov6_cls.task_type == "classify"
    assert yolov6_cls.capability_enabled("train") is False
    assert yolov6_cls.capability_enabled("validate") is False
    assert yolov6_cls.capability_enabled("predict") is False
    assert "兼容的 cls/classify 分类分支布局" in yolov6_cls.capability_reason("train")

    assert yolov7_seg.family == "yolov7"
    assert yolov7_seg.task_type == "segment"
    assert yolov7_seg.capability_enabled("train") is False
    assert yolov7_seg.capability_enabled("export") is False
    assert "mask 或 u7/seg 分支布局" in yolov7_seg.capability_reason("validate")


def test_yolo_family_adapter_enables_official_yolov6_seg_and_yolov7_mask_layouts(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "configs").mkdir(parents=True)
    (yolov6_dir / "yolov6" / "models" / "heads").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (yolov6_dir / "configs" / "yolov6s_seg.py").write_text("model = dict(pretrained='')\n", encoding="utf-8")
    (yolov6_dir / "yolov6" / "models" / "heads" / "effidehead_fuseab_seg.py").write_text("# seg marker\n", encoding="utf-8")

    yolov7_dir = tmp_path / "yolov7"
    (yolov7_dir / "cfg").mkdir(parents=True)
    (yolov7_dir / "data").mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "detect.py").write_text("print('predict')\n", encoding="utf-8")
    (yolov7_dir / "cfg" / "yolov7-mask.yaml").write_text("mask: true\n", encoding="utf-8")
    (yolov7_dir / "data" / "hyp.scratch.mask.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    yolov6_seg = build_model_profile("weights/yolov6s-seg.pt", config=_Config())
    yolov7_seg = build_model_profile("weights/yolov7-seg.pt", config=_Config())

    assert yolov6_seg.capability_enabled("train") is True
    assert yolov6_seg.capability_enabled("validate") is True
    assert yolov6_seg.capability_enabled("predict") is True
    assert yolov6_seg.capability_enabled("track") is True
    assert yolov6_seg.capability_enabled("export") is False
    assert "统一导出桥" in yolov6_seg.capability_reason("export")

    assert yolov7_seg.capability_enabled("train") is True
    assert yolov7_seg.capability_enabled("validate") is True
    assert yolov7_seg.capability_enabled("predict") is True
    assert yolov7_seg.capability_enabled("track") is True
    assert yolov7_seg.capability_enabled("export") is False
    assert "mask / u7 seg 分支" in yolov7_seg.capability_reason("export")


def test_yolo_family_adapter_enables_official_yolov7_u7_classify_and_segment_layouts(tmp_path):
    yolov7_dir = tmp_path / "yolov7"
    (yolov7_dir / "cls" / "models").mkdir(parents=True)
    (yolov7_dir / "cls" / "data" / "hyps").mkdir(parents=True)
    (yolov7_dir / "seg" / "segment").mkdir(parents=True)
    (yolov7_dir / "seg" / "models" / "segment").mkdir(parents=True)
    (yolov7_dir / "seg" / "data" / "hyps").mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "cls" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (yolov7_dir / "cls" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (yolov7_dir / "cls" / "detect.py").write_text("print('cls detect')\n", encoding="utf-8")
    (yolov7_dir / "cls" / "export.py").write_text("print('cls export')\n", encoding="utf-8")
    (yolov7_dir / "cls" / "models" / "yolov7.yaml").write_text("nc: 1000\n", encoding="utf-8")
    (yolov7_dir / "cls" / "data" / "hyps" / "hyp.scratch-low.yaml").write_text("lr0: 0.01\n", encoding="utf-8")
    (yolov7_dir / "seg" / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (yolov7_dir / "seg" / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (yolov7_dir / "seg" / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")
    (yolov7_dir / "seg" / "export.py").write_text("print('seg export')\n", encoding="utf-8")
    (yolov7_dir / "seg" / "models" / "segment" / "yolov7-seg.yaml").write_text("nc: 80\n", encoding="utf-8")
    (yolov7_dir / "seg" / "data" / "hyps" / "hyp.scratch-low.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    yolov7_cls = build_model_profile("weights/yolov7-cls.pt", config=_Config())
    yolov7_seg = build_model_profile("weights/yolov7-seg.pt", config=_Config())

    assert yolov7_cls.capability_enabled("train") is True
    assert yolov7_cls.capability_enabled("validate") is True
    assert yolov7_cls.capability_enabled("predict") is True
    assert yolov7_cls.capability_enabled("export") is True
    assert yolov7_cls.capability_enabled("ab_test") is True
    assert yolov7_cls.capability_enabled("release") is True
    assert yolov7_cls.capability_enabled("track") is False

    assert yolov7_seg.capability_enabled("train") is True
    assert yolov7_seg.capability_enabled("validate") is True
    assert yolov7_seg.capability_enabled("predict") is True
    assert yolov7_seg.capability_enabled("track") is True
    assert yolov7_seg.capability_enabled("export") is True


def test_yolo_family_adapter_enables_compatible_yolov6_classify_layout(tmp_path):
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

    yolov6_cls = build_model_profile("weights/yolov6s-cls.pt", config=_Config())

    assert yolov6_cls.capability_enabled("train") is True
    assert yolov6_cls.capability_enabled("validate") is True
    assert yolov6_cls.capability_enabled("predict") is True
    assert yolov6_cls.capability_enabled("export") is True
    assert yolov6_cls.capability_enabled("ab_test") is True
    assert yolov6_cls.capability_enabled("release") is True
    assert yolov6_cls.capability_enabled("track") is False


def test_yolo_family_adapter_enables_alternative_yolov6_classification_layout(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "classification").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (yolov6_dir / "classification" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (yolov6_dir / "classification" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (yolov6_dir / "classification" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (yolov6_dir / "classification" / "export.py").write_text("print('cls export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            return default

    yolov6_cls = build_model_profile("weights/yolov6s-cls.pt", config=_Config())

    assert yolov6_cls.capability_enabled("train") is True
    assert yolov6_cls.capability_enabled("validate") is True
    assert yolov6_cls.capability_enabled("predict") is True
    assert yolov6_cls.capability_enabled("export") is True


def test_yolo_family_adapter_enables_nested_yolov7_u7_segment_layout(tmp_path):
    yolov7_dir = tmp_path / "yolov7"
    (yolov7_dir / "u7" / "seg" / "segment").mkdir(parents=True)
    (yolov7_dir / "u7" / "seg" / "models" / "segment").mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "u7" / "seg" / "segment" / "train.py").write_text("print('seg train')\n", encoding="utf-8")
    (yolov7_dir / "u7" / "seg" / "segment" / "val.py").write_text("print('seg val')\n", encoding="utf-8")
    (yolov7_dir / "u7" / "seg" / "segment" / "predict.py").write_text("print('seg predict')\n", encoding="utf-8")
    (yolov7_dir / "u7" / "seg" / "export.py").write_text("print('seg export')\n", encoding="utf-8")
    (yolov7_dir / "u7" / "seg" / "models" / "segment" / "yolov7-seg.yaml").write_text("nc: 80\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    yolov7_seg = build_model_profile("weights/yolov7-seg.pt", config=_Config())

    assert yolov7_seg.capability_enabled("train") is True
    assert yolov7_seg.capability_enabled("validate") is True
    assert yolov7_seg.capability_enabled("predict") is True
    assert yolov7_seg.capability_enabled("track") is True
    assert yolov7_seg.capability_enabled("export") is True


def test_yolo_family_adapter_enables_yolov6_detect_export_when_export_script_exists(tmp_path):
    yolov6_dir = tmp_path / "yolov6"
    (yolov6_dir / "tools").mkdir(parents=True)
    (yolov6_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov6_dir / "tools" / "eval.py").write_text("print('val')\n", encoding="utf-8")
    (yolov6_dir / "export.py").write_text("print('detect export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov6.root":
                return str(yolov6_dir)
            return default

    yolov6_detect = build_model_profile("weights/yolov6s.pt", config=_Config())

    assert yolov6_detect.capability_enabled("train") is True
    assert yolov6_detect.capability_enabled("validate") is True
    assert yolov6_detect.capability_enabled("export") is True
    assert "统一导出桥接" in " ".join(yolov6_detect.notes)


def test_yolo_family_adapter_enables_yolov7_detect_export_when_export_script_exists(tmp_path):
    yolov7_dir = tmp_path / "yolov7"
    yolov7_dir.mkdir(parents=True)
    (yolov7_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (yolov7_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (yolov7_dir / "export.py").write_text("print('detect export')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov7.root":
                return str(yolov7_dir)
            return default

    yolov7_detect = build_model_profile("weights/yolov7.pt", config=_Config())

    assert yolov7_detect.capability_enabled("train") is True
    assert yolov7_detect.capability_enabled("validate") is True
    assert yolov7_detect.capability_enabled("export") is True
    assert "统一导出桥接" in " ".join(yolov7_detect.notes)


def test_yolo_family_adapter_registers_external_ecosystem_family(tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolox_s.pth", config=_Config())

    assert profile.family == "yolox"
    assert profile.version == "YOLOX"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_yolov4_native_bundle_export(tmp_path):
    runtime_dir = tmp_path / "yolov4"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "darknet.exe").write_text("binary\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolov4.cfg").write_text("[net]\nwidth=416\nheight=416\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov4.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolov4.weights", config=_Config())

    assert profile.family == "yolov4"
    assert profile.capability_enabled("export") is True


def test_yolo_family_adapter_enables_ppyoloe_native_bundle_export_when_onnx_probe_fails(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text("_BASE_: []\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(
        adapter_module,
        "_probe_paddle2onnx_runtime",
        lambda *_args, **_kwargs: (False, "paddle2onnx unavailable"),
        raising=False,
    )
    monkeypatch.setattr(
        "yolov8.adapters.yolo_ecosystem_bridge._probe_paddle2onnx_runtime",
        lambda *_args, **_kwargs: (False, "paddle2onnx unavailable"),
    )

    profile = build_model_profile("weights/ppyoloe_plus_crn_s_80e_coco.pdparams", config=_Config())

    assert profile.family == "ppyoloe"
    assert profile.capability_enabled("export") is True


def test_yolo_family_adapter_enables_yolor_detect_bridge(tmp_path):
    runtime_dir = tmp_path / "yolor"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "detect.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolor_csp.cfg").write_text("# cfg\n", encoding="utf-8")
    (runtime_dir / "data" / "hyp.scratch.640.yaml").write_text("lr0: 0.01\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolor.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolor_csp.pt", config=_Config())

    assert profile.family == "yolor"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("report") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_darknet_detect_bridge(tmp_path):
    runtime_dir = tmp_path / "yolov4"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "darknet.exe").write_text("binary\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolov4.cfg").write_text("# cfg\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov4.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolov4.weights", config=_Config())

    assert profile.family == "yolov4"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("report") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("track") is True
    assert profile.capability_enabled("export") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_yolox_detect_bridge(tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export onnx')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolox_s.pth", config=_Config())

    assert profile.family == "yolox"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("report") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("track") is True
    assert profile.capability_enabled("export") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_ppyoloe_detect_bridge(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(adapter_module, "preferred_ecosystem_export_format", lambda *args, **kwargs: "native_bundle")
    monkeypatch.setattr(adapter_module, "build_ecosystem_export_reason", lambda *args, **kwargs: "")

    profile = build_model_profile("weights/ppyoloe_plus_crn_s_80e_coco.pdparams", config=_Config())

    assert profile.family == "ppyoloe"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("report") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("track") is True
    assert profile.capability_enabled("export") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_yolo_nas_detect_bridge(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolo_nas"
    runtime_dir.mkdir(parents=True)

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolo_nas.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(
        ecosystem_runtime_module,
        "find_spec",
        lambda name: object() if name == "super_gradients" else None,
    )

    profile = build_model_profile("weights/yolo_nas_s_coco.pth", config=_Config())

    assert profile.family == "yolo_nas"
    assert profile.loader_name == "EcosystemRuntimeRegistry"
    assert profile.capability_enabled("train") is True
    assert profile.capability_enabled("validate") is True
    assert profile.capability_enabled("report") is True
    assert profile.capability_enabled("predict") is True
    assert profile.capability_enabled("track") is True
    assert profile.capability_enabled("export") is True
    assert profile.capability_enabled("ab_test") is True
    assert profile.capability_enabled("release") is True


def test_yolo_family_adapter_enables_predict_when_external_predict_bridge_is_ready(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")

    class _Config:
        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    profile = build_model_profile("weights/yolox_s.pth", config=_Config())

    assert profile.capability_enabled("predict") is True
    assert profile.capability_reason("predict") == ""


def test_yolo_family_adapter_loads_external_predict_bridge_adapter(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    weights_path = tmp_path / "yolox_s.pth"
    weights_path.write_text("weights", encoding="utf-8")
    runtime = ecosystem_runtime_module.EcosystemRuntimeInfo(
        family="yolox",
        display_name="YOLOX",
        root_dir=str(runtime_dir),
        train_entry=str(runtime_dir / "tools" / "train.py"),
        val_entry=str(runtime_dir / "tools" / "eval.py"),
        available=True,
    )

    monkeypatch.setattr(adapter_module, "discover_ecosystem_runtime", lambda family, config=None: runtime)
    monkeypatch.setattr(adapter_module, "ecosystem_predict_bridge_ready", lambda *args, **kwargs: True)

    model, profile = adapter_module.load_yolo_family_model(weights_path)

    assert model.__class__.__name__ == "EcosystemPredictAdapter"
    assert profile.loader_name == "EcosystemPredictBridge"


def test_yolo_family_adapter_loads_legacy_predict_bridge_adapter(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    weights_path = tmp_path / "yolov5n-cls.pt"
    weights_path.write_text("weights", encoding="utf-8")

    runtime = adapter_module.discover_legacy_runtime(
        "yolov5",
        config=type(
            "_Config",
            (),
            {
                "get": staticmethod(
                    lambda key, default=None: str(runtime_dir) if key == "legacy_runtime.yolov5.root" else default
                )
            },
        )(),
    )
    monkeypatch.setattr(adapter_module, "discover_legacy_runtime", lambda family, config=None: runtime)
    monkeypatch.setattr(adapter_module, "legacy_predict_bridge_ready", lambda *args, **kwargs: True)

    model, profile = adapter_module.load_yolo_family_model(weights_path)

    assert model.__class__.__name__ == "LegacyPredictAdapter"
    assert callable(getattr(model, "export", None))
    assert profile.loader_name == "LegacyTaskBridge"


def test_yolo_family_adapter_loads_legacy_task_bridge_adapter_when_only_export_ready(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    weights_path = tmp_path / "yolov5n-cls.pt"
    weights_path.write_text("weights", encoding="utf-8")

    runtime = adapter_module.discover_legacy_runtime(
        "yolov5",
        config=type(
            "_Config",
            (),
            {
                "get": staticmethod(
                    lambda key, default=None: str(runtime_dir) if key == "legacy_runtime.yolov5.root" else default
                )
            },
        )(),
    )
    monkeypatch.setattr(adapter_module, "discover_legacy_runtime", lambda family, config=None: runtime)
    monkeypatch.setattr(adapter_module, "legacy_predict_bridge_ready", lambda *args, **kwargs: False)
    monkeypatch.setattr(adapter_module, "legacy_export_bridge_ready", lambda *args, **kwargs: True)

    model, profile = adapter_module.load_yolo_family_model(weights_path)

    assert model.__class__.__name__ == "LegacyPredictAdapter"
    assert callable(getattr(model, "export", None))
    assert profile.loader_name == "LegacyTaskBridge"


def test_yolo_family_adapter_loads_legacy_detect_bridge_adapter_when_only_export_ready(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "yolov7"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "test.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    weights_path = tmp_path / "yolov7.pt"
    weights_path.write_text("weights", encoding="utf-8")

    runtime = adapter_module.discover_legacy_runtime(
        "yolov7",
        config=type(
            "_Config",
            (),
            {
                "get": staticmethod(
                    lambda key, default=None: str(runtime_dir) if key == "legacy_runtime.yolov7.root" else default
                )
            },
        )(),
    )
    monkeypatch.setattr(adapter_module, "discover_legacy_runtime", lambda family, config=None: runtime)
    monkeypatch.setattr(adapter_module, "legacy_predict_bridge_ready", lambda *args, **kwargs: False)
    monkeypatch.setattr(adapter_module, "legacy_export_bridge_ready", lambda *args, **kwargs: True)

    model, profile = adapter_module.load_yolo_family_model(weights_path)

    assert model.__class__.__name__ == "LegacyPredictAdapter"
    assert callable(getattr(model, "export", None))
    assert profile.loader_name == "LegacyTaskBridge"
