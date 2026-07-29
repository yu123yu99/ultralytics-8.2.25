from __future__ import annotations

import threading
import time
from collections import UserDict

import pytest

from yolov8.core.alert_popup_bridge import AlertPopupBridge


def test_alert_popup_bridge_singleton_is_thread_safe(qapp):
    del qapp

    class SlowBridge(AlertPopupBridge):
        _inst = None
        _instance_lock = threading.Lock()
        created = 0

        def __init__(self) -> None:
            time.sleep(0.01)
            type(self).created += 1
            super().__init__()

    instances = []
    threads = [
        threading.Thread(target=lambda: instances.append(SlowBridge.instance()))
        for _ in range(16)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert SlowBridge.created == 1
    assert len({id(instance) for instance in instances}) == 1
    assert SlowBridge.instance() is instances[0]


def test_alert_popup_bridge_reuses_instance_created_while_waiting_for_lock(qapp):
    del qapp
    sentinel = object()

    class LateInitializedBridge(AlertPopupBridge):
        _inst = None

    class PopulateLock:
        def __enter__(self):
            LateInitializedBridge._inst = sentinel

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    LateInitializedBridge._instance_lock = PopulateLock()

    assert LateInitializedBridge.instance() is sentinel


def test_alert_popup_bridge_emits_an_independent_payload_snapshot(qapp):
    del qapp
    bridge = AlertPopupBridge()
    received = []
    bridge.alert_triggered.connect(received.append)
    payload = UserDict(
        {
            "rule_name": "restricted-area",
            "matched_classes": ("person", "forklift"),
        }
    )

    bridge.trigger(payload)

    assert received == [
        {
            "rule_name": "restricted-area",
            "matched_classes": ["person", "forklift"],
        }
    ]
    assert received[0] is not payload


@pytest.mark.parametrize("matched_classes", [None, "person", 3])
def test_alert_popup_bridge_preserves_non_collection_class_values(
    qapp,
    matched_classes,
):
    del qapp
    bridge = AlertPopupBridge()
    received = []
    bridge.alert_triggered.connect(received.append)

    bridge.trigger({"matched_classes": matched_classes})

    assert received[0]["matched_classes"] == matched_classes


def test_alert_popup_bridge_rejects_non_mapping_payload(qapp):
    del qapp
    bridge = AlertPopupBridge()

    with pytest.raises(TypeError, match="must be a mapping"):
        bridge.trigger(None)
