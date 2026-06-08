from types import SimpleNamespace

import yaml
from PySide6.QtWidgets import QTabWidget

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

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._industrial_init_dataset()

    assert calls == [("init", "industrial_defect_v1")]
    assert page._industrial_data_edit.text() == str(init_result.data_yaml)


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
