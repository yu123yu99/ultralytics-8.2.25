from types import SimpleNamespace

from runtime_safety import RUNTIME_SAFETY_GATES, apply_runtime_safety_gates


class _Item:
    def __init__(self, *markers: str) -> None:
        self.markers = set(markers)
        self.added = []

    def get_closest_marker(self, name: str):
        return SimpleNamespace(name=name) if name in self.markers else None

    def add_marker(self, marker) -> None:
        self.added.append(marker)


def test_runtime_safety_gates_skip_every_unapproved_side_effect() -> None:
    item = _Item("real_training", "real_export", "external_network")

    apply_runtime_safety_gates([item], environment={})

    reasons = [marker.mark.kwargs["reason"] for marker in item.added]
    assert len(reasons) == len(RUNTIME_SAFETY_GATES)
    assert all(marker.mark.name == "skip" for marker in item.added)
    assert "YOLOV8_RUN_REAL_TRAINING_TESTS=1" in reasons[0]
    assert "YOLOV8_RUN_REAL_EXPORT_TESTS=1" in reasons[1]
    assert "YOLOV8_RUN_NETWORK_TESTS=1" in reasons[2]


def test_runtime_safety_gates_allow_only_explicit_value_one() -> None:
    training = _Item("real_training")
    export = _Item("real_export")
    network = _Item("external_network")
    environment = {
        "YOLOV8_RUN_REAL_TRAINING_TESTS": "1",
        "YOLOV8_RUN_REAL_EXPORT_TESTS": "true",
        "YOLOV8_RUN_NETWORK_TESTS": "0",
    }

    apply_runtime_safety_gates(
        [training, export, network],
        environment=environment,
    )

    assert training.added == []
    assert len(export.added) == 1
    assert len(network.added) == 1


def test_runtime_safety_gates_ignore_unmarked_tests() -> None:
    item = _Item()

    apply_runtime_safety_gates([item], environment={})

    assert item.added == []
