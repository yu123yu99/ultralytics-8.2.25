from types import SimpleNamespace

import yaml
from PySide6.QtWidgets import QLabel, QScrollArea, QTabWidget, QWidget

from yolov8.gui.widgets import dataset_page as dataset_page_module
from yolov8.gui.widgets import dataset_page_generic_registry_tab as generic_tab_module
from yolov8.gui.widgets import dataset_page_industrial_experiment_tab as industrial_tab_module
from yolov8.gui.widgets import dataset_page_traffic_intersection_tab as traffic_tab_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default
from yolov8.utils.ops_feature_hub import DatasetQualityRecord, DatasetVersionSnapshot


def test_dataset_page_uses_extracted_worker_threads(qtbot):
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page is not None
    assert dataset_page_module._RemapThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._QualityThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AugThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._ConvertThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AutoLabelThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._AnalysisThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._PoissonThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._BlendThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._ClusterThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._SplitMergeThread.__module__.endswith("dataset_page_workers")
    assert dataset_page_module._DeduplicationThread.__module__.endswith("dataset_page_workers")
    assert page._build_ui.__module__.endswith("dataset_page_sections")
    assert page._build_quality_tab.__module__.endswith("dataset_page_sections")
    assert page._build_quality_rank_tab.__module__.endswith("dataset_page_sections")
    assert page._build_convert_tab.__module__.endswith("dataset_page_sections")
    assert page._build_factory_tab.__module__.endswith("dataset_page_sections")
    assert page._build_augment_tab.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._on_augment_run.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._build_cluster_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_poisson_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_blend_tab.__func__.__module__.endswith("dataset_page_data_ops_tabs")
    assert page._build_reorder_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_autolabel_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_analysis_tab.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_load_classes.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_al_start.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._on_an_start.__func__.__module__.endswith("dataset_page_curation_tabs")
    assert page._build_viewer_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_splitmerge_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_dedup_tab.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._on_vw_mark_hard.__func__.__module__.endswith("dataset_page_browse_tabs")
    assert page._build_advanced_analytics_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_pseudo_label_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_drift_tracker_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_remote_sync_tab.__func__.__module__.endswith("dataset_page_advanced_tabs")
    assert page._build_generic_dataset_tab.__func__.__module__.endswith(
        "dataset_page_generic_registry_tab"
    )
    assert page._build_traffic_intersection_tab.__func__.__module__.endswith(
        "dataset_page_traffic_intersection_tab"
    )
    assert page._build_industrial_experiment_tab.__func__.__module__.endswith(
        "dataset_page_industrial_experiment_tab"
    )
    assert page._al_conf.value() == get_gui_float_default("dataset_curation.autolabel_conf")

    tabs = page.findChild(QTabWidget, "DatasetPageTabs")
    assert tabs is not None
    assert tabs.count() == 25
    assert "generic_dataset" in page._dataset_tab_ids
    assert "industrial_experiment" in page._dataset_tab_ids
    assert "traffic_intersection" in page._dataset_tab_ids


def test_dataset_page_industrial_experiment_tab_uses_service(qtbot, tmp_path, monkeypatch):
    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=tmp_path / "reports",
        iou_threshold=0.55,
    )
    init_result = SimpleNamespace(
        dataset_root=tmp_path / "datasets" / "industrial_defect_v1",
        data_yaml=tmp_path / "datasets" / "industrial_defect_v1" / "data.yaml",
        manifest=tmp_path / "datasets" / "industrial_defect_v1" / "manifest.yaml",
    )
    calls = []

    class _Service:
        def __init__(self):
            self.settings = settings

        def init_dataset(self, name):
            calls.append(("init", name))
            return init_result

    monkeypatch.setattr(industrial_tab_module, "_industrial_service", _Service)
    monkeypatch.setattr(industrial_tab_module, "_configured_dataset_name", lambda: "industrial_defect_v1")
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_init_dataset()
    qtbot.waitUntil(lambda: calls == [("init", "industrial_defect_v1")], timeout=2000)

    assert calls == [("init", "industrial_defect_v1")]
    assert page._industrial_data_edit.text() == str(init_result.data_yaml)


def test_dataset_page_industrial_experiment_tab_exposes_workbench_controls(qtbot):
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._industrial_import_mvtec_button.text() == "导入 MVTec Smoke 数据"
    assert page._industrial_import_mvtec_button.width() >= 170
    assert page._industrial_send_train_button.text() == "发送到训练页"
    assert page._industrial_eval_button.text() == "执行评估"
    assert page._industrial_summarize_button.text() == "汇总实验"
    assert page._industrial_report_table.columnCount() == 8
    assert page._industrial_report_table.minimumHeight() >= 130
    assert page.findChild(QScrollArea, "IndustrialExperimentScrollArea") is not None


def test_dataset_page_industrial_experiment_actions_use_service(qtbot, tmp_path, monkeypatch):
    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=tmp_path / "reports",
        iou_threshold=0.5,
    )
    data_yaml = tmp_path / "datasets" / "mvtec_gui" / "data.yaml"
    model_path = tmp_path / "weights" / "best.pt"
    labels_dir = tmp_path / "runs" / "predict" / "labels"
    data_yaml.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    data_yaml.write_text("names: ['scratch']\n", encoding="utf-8")
    model_path.write_text("weights", encoding="utf-8")
    calls = []

    class _Validation:
        def to_dict(self):
            return {"usable": True, "total_images": 3}

    class _Record:
        def to_dict(self):
            return {"run_name": "run_a", "metrics": {"mAP50": 0.25}}

    class _Service:
        def __init__(self):
            self.settings = settings

        def init_dataset(self, name):
            calls.append(("init", name))
            return SimpleNamespace(data_yaml=data_yaml)

        def import_mvtec_dataset(self, *, dataset_name, source_root=None):
            calls.append(("import", dataset_name, source_root))
            return SimpleNamespace(to_dict=lambda: {"data_yaml": str(data_yaml)}, data_yaml=str(data_yaml))

        def validate_dataset(self, data_config):
            calls.append(("validate", data_config))
            return _Validation()

        def snapshot_dataset(self, data_config):
            calls.append(("snapshot", data_config))
            return {"version_id": "v1"}

        def evaluate_run(self, *, run_name, model_path, data_config, prediction_labels_dir=None):
            calls.append(("eval", run_name, model_path, data_config, prediction_labels_dir))
            return _Record()

        def summarize_runs(self, run_names, stem="industrial_summary"):
            calls.append(("summarize", tuple(run_names), stem))
            return SimpleNamespace(csv_path=str(settings.reports_dir / f"{stem}.csv"))

    monkeypatch.setattr(industrial_tab_module, "_industrial_service", _Service)
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_dataset_name_edit.setText("mvtec_gui")
    page._industrial_source_root_edit.setText(str(tmp_path / "mvtec_source"))
    page._industrial_data_edit.setText(str(data_yaml))
    page._industrial_run_edit.setText("run_a")
    page._industrial_model_edit.setText(str(model_path))
    page._industrial_pred_labels_edit.setText(str(labels_dir))
    page._industrial_summary_runs_edit.setText("run_a run_b")
    page._industrial_summary_stem_edit.setText("summary_gui")

    actions = [
        (page._industrial_init_dataset, "init"),
        (page._industrial_import_mvtec_dataset, "import"),
        (page._industrial_validate_dataset, "validate"),
        (page._industrial_snapshot_dataset, "snapshot"),
        (page._industrial_eval_run, "eval"),
        (page._industrial_summarize_runs, "summarize"),
    ]
    for action, expected_name in actions:
        action()
        qtbot.waitUntil(
            lambda name=expected_name: any(call[0] == name for call in calls)
            and getattr(page, "_industrial_worker", None) is None,
            timeout=2000,
        )

    assert calls == [
        ("init", "mvtec_gui"),
        ("import", "mvtec_gui", str(tmp_path / "mvtec_source")),
        ("validate", str(data_yaml)),
        ("snapshot", str(data_yaml)),
        ("eval", "run_a", str(model_path), str(data_yaml), str(labels_dir)),
        ("summarize", ("run_a", "run_b"), "summary_gui"),
    ]


def test_dataset_page_industrial_experiment_can_send_to_train_page(qtbot, tmp_path, monkeypatch):
    data_yaml = tmp_path / "datasets" / "industrial" / "data.yaml"
    model_path = tmp_path / "weights" / "best.pt"
    data_yaml.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    data_yaml.write_text("names: ['scratch']\n", encoding="utf-8")
    model_path.write_text("weights", encoding="utf-8")
    monkeypatch.setattr(industrial_tab_module.ToastNotification, "show_message", lambda *_args, **_kwargs: None)

    class _TrainPage:
        def __init__(self):
            self._data_yaml_path = ""
            self._model_pt_path = ""
            self._dataset_lbl = QLabel()
            self._model_lbl = QLabel()
            self.started = False

        def _start_train(self):
            self.started = True

    class _LayoutManager:
        def __init__(self, train_page):
            self.train_page = train_page
            self.switched = ""

        def _get_page(self, page_id):
            return self.train_page if page_id == "train" else None

        def switch_page(self, page_id):
            self.switched = page_id

    class _Nav:
        def __init__(self):
            self.current = ""

        def set_page(self, page_id):
            self.current = page_id

    train_page = _TrainPage()
    host = QWidget()
    qtbot.addWidget(host)
    host._layout_manager = _LayoutManager(train_page)
    host.nav_bar = _Nav()

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_data_edit.setText(str(data_yaml))
    page._industrial_model_edit.setText(str(model_path))

    page._industrial_send_to_train_page()

    assert train_page._data_yaml_path == str(data_yaml)
    assert train_page._model_pt_path == str(model_path)
    assert train_page._dataset_lbl.text() == "data.yaml"
    assert train_page._model_lbl.text() == "best.pt"
    assert host._layout_manager.switched == "train"
    assert host.nav_bar.current == "train"
    assert train_page.started is False


def test_dataset_page_industrial_experiment_previews_latest_summary(qtbot, tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    summary_csv = reports_dir / "industrial_summary.csv"
    summary_csv.write_text(
        "\n".join(
            [
                "run_name,Precision,Recall,mAP50,mAP50-95,false_positive,false_negative,fps",
                "baseline,0.1,0.2,0.3,0.4,5,6,7.8",
                "improved,0.2,0.3,0.4,0.5,3,4,9.1",
            ]
        ),
        encoding="utf-8",
    )

    settings = SimpleNamespace(
        dataset_root=tmp_path / "datasets",
        reports_dir=reports_dir,
        iou_threshold=0.5,
    )
    monkeypatch.setattr(industrial_tab_module, "_industrial_service", lambda: SimpleNamespace(settings=settings))

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._industrial_report_table.rowCount() == 2
    assert page._industrial_report_table.item(0, 0).text() == "baseline"
    assert page._industrial_report_table.item(1, 3).text() == "0.4"
    assert str(summary_csv) in page._industrial_report_status.text()


def test_dataset_page_generic_dataset_tab_registers_active_dataset(qtbot, tmp_path, monkeypatch):
    dataset_root = tmp_path / "factory"
    (dataset_root / "images" / "train").mkdir(parents=True)
    (dataset_root / "images" / "val").mkdir(parents=True)
    data_yaml = dataset_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["car"],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    registry = {"records": [], "active": ""}
    messages = []

    monkeypatch.setattr(generic_tab_module, "resolve_dataset_registry_path", lambda **kwargs: tmp_path / "registry.yaml")
    monkeypatch.setattr(generic_tab_module, "resolve_active_dataset_config", lambda **kwargs: registry["active"])
    monkeypatch.setattr(
        generic_tab_module,
        "list_dataset_registry",
        lambda **kwargs: list(registry["records"]),
    )

    def _register_dataset(**kwargs):
        record = generic_tab_module.DatasetRegistryRecord(
            name=kwargs["name"],
            data_config=str(data_yaml),
            task_type=kwargs["task_type"],
            valid=True,
            class_count=1,
        )
        registry["records"] = [record]
        if kwargs.get("set_active"):
            registry["active"] = str(data_yaml)
        return record

    monkeypatch.setattr(generic_tab_module, "register_dataset", _register_dataset)
    monkeypatch.setattr(generic_tab_module.ToastNotification, "show_message", lambda text, level="INFO": messages.append((text, level)))

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._generic_dataset_name_edit.setText("factory")
    page._generic_dataset_path_edit.setText(str(data_yaml))
    page._generic_dataset_register()

    assert registry["records"][0].name == "factory"
    assert registry["active"] == str(data_yaml)
    assert page._generic_dataset_table.rowCount() == 1
    assert messages[-1] == ("数据集已注册并设为默认：factory", "OK")


def test_dataset_page_traffic_intersection_tab_saves_source_config(qtbot, tmp_path, monkeypatch):
    config_path = tmp_path / "tools" / "traffic_intersection" / "intersection_dataset_config.yaml"
    source_root = tmp_path / "datasets" / "bdd100k_nuimages"
    source_root.mkdir(parents=True)
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "traffic_intersection_v1",
                "output_root": "datasets/traffic_intersection_v1",
                "target_classes": ["person", "car"],
                "sources": {
                    "bdd100k": {"enabled": False, "root": "datasets/bdd100k_nuimages"},
                    "dawn": {"enabled": False, "root": "../DAWN", "train_ratio": 0.85},
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    messages = []
    monkeypatch.setattr(traffic_tab_module, "resolve_traffic_config_path", lambda project_root=None: config_path)
    monkeypatch.setattr(
        traffic_tab_module.ToastNotification,
        "show_message",
        lambda text, level="INFO": messages.append((text, level)),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    row = page._traffic_source_rows["bdd100k"]
    assert row["status"].text() == "可用未启用"
    row["enabled"].setChecked(True)
    page._traffic_save_config()

    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["sources"]["bdd100k"]["enabled"] is True
    assert saved["sources"]["bdd100k"]["root"] == "datasets/bdd100k_nuimages"
    assert saved["sources"]["dawn"]["enabled"] is False
    assert messages[-1] == ("交通路口数据源配置已保存。", "OK")


def test_dataset_page_factory_list_scans_dataset_meta(qtbot, tmp_path, monkeypatch):
    script = tmp_path / "synthetic_factory.py"
    script.write_text(
        "DATASET_META = {'display_name': 'Synthetic Factory', "
        "'description': 'generates small smoke datasets'}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_page_module, "_SCRIPTS_DIR", tmp_path)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._factory_list.count() == 1
    assert "Synthetic Factory" in page._factory_list.item(0).text()


def test_dataset_page_quality_done_updates_summary(qtbot, monkeypatch):
    messages = []
    recorded = []
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO": messages.append((text, level)),
    )
    monkeypatch.setattr(
        dataset_page_module,
        "record_dataset_quality_result",
        lambda image_dir, label_dir, result: recorded.append((image_dir, label_dir, result)),
    )
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [])
    monkeypatch.setattr(
        dataset_page_module,
        "build_dataset_quality_leaderboard_text",
        lambda records, limit=5: "质量排行榜暂无记录。",
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._on_quality_done(
        {
            "overall_score": 88.25,
            "errors": ["missing label"],
            "warnings": ["small image"],
            "recommendations": ["补齐标签"],
        }
    )

    assert "88.2/100" in page._q_score_lbl.text()
    assert "补齐标签" in page._q_log.toPlainText()
    assert "质量排行榜" in page._q_log.toPlainText()
    assert recorded
    assert messages[-1] == ("质量检查完成，评分 88.2/100", "OK")


def test_dataset_page_quality_leaderboard_tab_populates_records(qtbot, monkeypatch):
    records = [
        DatasetQualityRecord(
            dataset_key="abc",
            image_dir="D:/datasets/factory/images",
            label_dir="D:/datasets/factory/labels",
            checked_at="2026-04-20 19:30:00",
            score=92.5,
            sample_count=120,
            label_count=118,
            class_distribution={"person": 90, "helmet": 8},
            bad_images=1,
            empty_labels=2,
            out_of_bounds_labels=3,
            long_tail_classes=["helmet"],
            errors=1,
            warnings=2,
            recommendations=["补充 helmet 类别样本", "修复越界标签"],
            history=[
                {
                    "checked_at": "2026-04-20 19:30:00",
                    "score": 92.5,
                    "errors": 1,
                    "warnings": 2,
                }
            ],
        )
    ]
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: records)

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._q_rank_table.rowCount() == 1
    assert page._q_rank_table.item(0, 1).text() == "images"
    assert page._q_rank_table.item(0, 2).text() == "92.5"
    assert "补充 helmet 类别样本" in page._q_rank_detail.toPlainText()
    assert "类别 helmet" in page._q_rank_detail.toPlainText()


def test_dataset_page_quality_done_records_snapshot(qtbot, monkeypatch):
    messages = []
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=88.2,
    )
    snapshot = DatasetVersionSnapshot(
        snapshot_id="snapshot_1",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-21 09:01:00",
        score=88.2,
    )
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO": messages.append((text, level)),
    )
    monkeypatch.setattr(dataset_page_module, "record_dataset_quality_result", lambda *_args, **_kwargs: record)
    monkeypatch.setattr(dataset_page_module, "record_dataset_version_snapshot", lambda *_args, **_kwargs: snapshot)
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "build_dataset_quality_leaderboard_text", lambda *_args, **_kwargs: "排行榜预览")

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_img_path = record.image_dir
    page._q_lbl_path = record.label_dir

    page._on_quality_done({"overall_score": 88.2, "errors": [], "warnings": [], "recommendations": []})

    assert "factory" in page._q_snapshot_status.text()
    assert "排行榜预览" in page._q_log.toPlainText()
    assert messages[-1] == ("质量检查完成，评分 88.2/100", "OK")


def test_dataset_page_can_compare_latest_snapshots(qtbot, monkeypatch):
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=88.2,
    )
    current = DatasetVersionSnapshot(
        snapshot_id="snapshot_2",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-21 10:00:00",
        score=92.0,
        sample_count=120,
        label_count=118,
        class_distribution={"person": 100},
        bad_images=1,
        empty_labels=0,
        out_of_bounds_labels=0,
        long_tail_classes=["helmet"],
    )
    previous = DatasetVersionSnapshot(
        snapshot_id="snapshot_1",
        dataset_key="factory",
        dataset_name="factory",
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at="2026-04-20 10:00:00",
        score=85.0,
        sample_count=100,
        label_count=98,
        class_distribution={"person": 90},
        bad_images=3,
        empty_labels=2,
        out_of_bounds_labels=1,
        long_tail_classes=["helmet", "vest"],
    )
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "list_dataset_version_snapshots", lambda dataset_key=None: [current, previous])

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_rank_table.selectRow(0)

    page._on_compare_latest_snapshot()

    assert "数据集版本快照对比" in page._q_rank_detail.toPlainText()
    assert "评分变化" in page._q_rank_detail.toPlainText()
    assert "factory" in page._q_snapshot_status.text()


def test_dataset_page_can_create_governance_tasks_from_quality_rank(qtbot, monkeypatch):
    record = DatasetQualityRecord(
        dataset_key="factory",
        image_dir="D:/datasets/factory/images",
        label_dir="D:/datasets/factory/labels",
        checked_at="2026-04-21 09:00:00",
        score=82.0,
        sample_count=120,
        bad_images=1,
        empty_labels=2,
        out_of_bounds_labels=1,
        long_tail_classes=["helmet"],
    )
    task = SimpleNamespace(
        task_id="governance_factory_001",
        dataset_key="factory",
        dataset_name="factory",
        priority="高",
        task_type="清理坏图",
        status="待处理",
        created_at="2026-04-21 09:10:00",
        updated_at="2026-04-21 09:10:00",
        suggestion="生成坏图清理清单并人工复核",
    )
    updated_task = SimpleNamespace(**{**task.__dict__, "status": "已完成", "updated_at": "2026-04-21 09:20:00"})
    notifications = []
    monkeypatch.setattr(dataset_page_module, "list_dataset_quality_rankings", lambda: [record])
    monkeypatch.setattr(dataset_page_module, "create_dataset_governance_tasks", lambda selected: [task])
    monkeypatch.setattr(dataset_page_module, "list_dataset_governance_tasks", lambda dataset_key=None: [task])
    monkeypatch.setattr(
        dataset_page_module,
        "summarize_dataset_governance_tasks",
        lambda dataset_key=None: {"待处理": 1, "处理中": 0, "已完成": 0, "已忽略": 0},
    )
    monkeypatch.setattr(
        dataset_page_module,
        "update_dataset_governance_task",
        lambda task_id, status="待处理": updated_task,
    )
    monkeypatch.setattr(
        dataset_page_module.ToastNotification,
        "show_message",
        lambda text, level="INFO": notifications.append((text, level)),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._q_rank_table.selectRow(0)
    page._on_create_governance_tasks()

    detail = page._q_rank_detail.toPlainText()
    assert "数据闭环自动治理任务" in detail
    assert "清理坏图" in detail
    assert page._governance_table.rowCount() == 1
    assert page._governance_table.item(0, 2).text() == "清理坏图"
    assert notifications[-1] == ("已生成 1 条数据治理任务", "OK")
    page._governance_table.selectRow(0)
    page._governance_status_combo.setCurrentText("已完成")
    page._on_update_governance_status()
    assert notifications[-1] == ("治理任务状态已更新为：已完成", "OK")
