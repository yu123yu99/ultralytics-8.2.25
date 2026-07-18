from types import SimpleNamespace

from yolov8.gui.widgets import train_subprocess_entry as entry


def test_callback_epoch_supports_validator_with_trainer_fallback():
    trainer = SimpleNamespace(epoch=4)
    validator = SimpleNamespace(trainer=trainer)

    assert entry._callback_epoch(validator, {"epoch": 0}) == 5


def test_callback_epoch_falls_back_to_progress_epoch():
    validator = SimpleNamespace()

    assert entry._callback_epoch(validator, {"epoch": 3}) == 3


def test_lr_snapshot_supports_validator_with_trainer_fallback():
    trainer = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr": 0.00125}]))
    validator = SimpleNamespace(trainer=trainer)

    assert entry._lr_snapshot(validator) == 0.00125


def test_optional_stop_flag_path_does_not_treat_empty_value_as_current_directory(tmp_path):
    assert entry._optional_path(None) is None
    assert entry._optional_path("") is None
    assert entry._optional_path("   ") is None
    assert entry._optional_path(str(tmp_path / "stop.flag")) == tmp_path / "stop.flag"
