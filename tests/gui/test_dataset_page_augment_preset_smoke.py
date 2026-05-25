from types import SimpleNamespace

from yolov8.gui.widgets import dataset_page as dataset_page_module
from yolov8.gui.widgets import dataset_page_augment_tabs as augment_module
from yolov8.gui.widgets.gui_defaults import get_gui_bool_default, get_gui_int_default


def test_dataset_page_augment_preset_center(qtbot, monkeypatch):
    preset_store = [
        SimpleNamespace(
            preset_id="preset_001",
            name="夜间巡检增强",
            task_type="detect",
            updated_at="2026-04-24 10:00:00",
            strategies={
                "flip_h": True,
                "flip_v": False,
                "rotate": True,
                "bright": True,
                "hsv": False,
                "noise": True,
                "blur": False,
                "scale": False,
                "cutout": True,
                "mosaic": False,
            },
            num_per_image=4,
            copy_original=False,
            note="phase16",
            summary="detect | 已启用 5 种增强，每图 4 次。",
        )
    ]

    def fake_list(task_type="", **_kwargs):
        if task_type and task_type not in {"detect", ""}:
            return []
        return list(preset_store)

    def fake_save(name, preset_id="", **kwargs):
        record = SimpleNamespace(
            preset_id=preset_id or "preset_saved",
            name=name,
            task_type=kwargs["task_type"],
            updated_at="2026-04-24 10:05:00",
            strategies=dict(kwargs["strategies"]),
            num_per_image=kwargs["num_per_image"],
            copy_original=kwargs["copy_original"],
            note=kwargs.get("note", ""),
            summary="已保存",
        )
        preset_store[:] = [record]
        return record

    monkeypatch.setattr(augment_module, "list_dataset_augmentation_presets", fake_list)
    monkeypatch.setattr(augment_module, "save_dataset_augmentation_preset", fake_save)
    monkeypatch.setattr(
        augment_module,
        "compare_dataset_augmentation_preset",
        lambda *_args, **_kwargs: SimpleNamespace(
            preset_id="preset_001",
            preset_name="夜间巡检增强",
            task_type="detect",
            enabled_only_in_preset=["rotate"],
            enabled_only_in_current=["mosaic"],
            changed_values=["每图增强次数：4 -> 2"],
            summary="当前增强配置与预设存在差异。",
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._build_augment_tab.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._a_preset_combo.count() >= 2
    assert page._a_num.value() == get_gui_int_default(
        "dataset_augmentation.copies_per_image"
    )
    assert page._a_copy_orig.isChecked() == get_gui_bool_default(
        "dataset_augmentation.copy_original"
    )
    assert page._aug_flip_h.isChecked() == get_gui_bool_default(
        "dataset_augmentation.flip_h_enabled"
    )
    assert page._aug_flip_v.isChecked() == get_gui_bool_default(
        "dataset_augmentation.flip_v_enabled"
    )
    assert page._aug_mosaic.isChecked() == get_gui_bool_default(
        "dataset_augmentation.mosaic_enabled"
    )

    page._a_preset_name_edit.setText("白天巡检增强")
    page._aug_flip_h.setChecked(True)
    page._aug_rotate.setChecked(False)
    page._aug_mosaic.setChecked(True)
    page._a_num.setValue(2)
    page._a_copy_orig.setChecked(True)
    page._save_augmentation_preset()

    assert page._a_preset_status.text().startswith("预设已保存")

    page._a_preset_combo.setCurrentIndex(1)
    page._apply_augmentation_preset()
    assert page._a_num.value() == 2
    assert page._aug_mosaic.isChecked()

    page._compare_augmentation_preset()
    text = page._a_log.toPlainText()
    assert "增强策略预设对比" in text
    assert "仅预设开启" in text
