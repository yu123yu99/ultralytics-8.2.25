from yolov8.gui.widgets import dataset_mix_page as dataset_mix_page_module
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_float_default


def test_dataset_mix_page_uses_extracted_helpers_and_sections(qtbot):
    page = dataset_mix_page_module.DatasetMixPage()
    qtbot.addWidget(page)

    assert page is not None
    assert dataset_mix_page_module._MixThread.__module__.endswith(
        "dataset_mix_page_helpers"
    )
    assert dataset_mix_page_module._SourceRow.__module__.endswith(
        "dataset_mix_page_helpers"
    )
    assert page._build_ui.__module__.endswith("dataset_mix_page_sections")
    assert len(page._rows) == 2
    assert [row._weight_spin.value() for row in page._rows] == [
        float(value) for value in get_gui_default("dataset_mix.initial_source_weights")
    ]
    assert page._rows[0]._weight_spin.singleStep() == get_gui_float_default(
        "dataset_mix.weight_step"
    )


def test_dataset_mix_page_done_updates_summary_and_enables_train_action(
    qtbot, monkeypatch
):
    page = dataset_mix_page_module.DatasetMixPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        dataset_mix_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._rows[0]._yaml_path = r"D:\datasets\a.yaml"
    page._rows[1]._yaml_path = r"D:\datasets\b.yaml"
    page._rows[0]._weight_spin.setValue(0.8)
    page._rows[1]._weight_spin.setValue(0.2)

    page._on_done(r"D:\mixed\mix.yaml", r"D:\mixed", 1234)

    assert page._last_yaml == r"D:\mixed\mix.yaml"
    assert page._btn_use.isEnabled() is True
    assert "1234" in page._summary_lbl.text()
    assert notifications[-1][1] == "OK"
