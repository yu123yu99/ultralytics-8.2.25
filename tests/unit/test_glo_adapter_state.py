from yolov8.utils.glo_adapter import get_glo


def test_get_glo_preserves_existing_global_state() -> None:
    glo = get_glo(reset=True)
    glo.set_value("codex-key", "codex-value")

    same_store = get_glo()

    assert same_store.get_value("codex-key") == "codex-value"
