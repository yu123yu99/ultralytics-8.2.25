from yolov8.gui.widgets import hardware_card as hardware_card_module


def test_hardware_card_cuda_empty_state_is_clear(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()

    assert card._status_chip.text() == "监控中"
    assert card._gpu_count == 0
    assert card._gpu_empty_title.text() == "CUDA 未就绪"
    assert "CPU 推理" in card._gpu_empty_hint.text()


def test_hardware_card_alert_chip_tracks_pulse_state(qtbot, monkeypatch):
    monkeypatch.setattr(hardware_card_module, "_TORCH_OK", False)

    card = hardware_card_module.HardwareCard()
    qtbot.addWidget(card)
    card.stop()

    card._start_alert_pulse()
    assert card._status_chip.text() == "高负载"
    assert not card._alert_dot.isHidden()

    card._stop_alert_pulse()
    assert card._status_chip.text() == "监控中"
    assert card._alert_dot.isHidden()
