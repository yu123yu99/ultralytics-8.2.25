from __future__ import annotations

import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from yolov8.core.experimental.agent_coordinator import AgentCoordinator
from yolov8.core.experimental.coordination_config import CoordinationSettings
from yolov8.core.experimental.cross_view_aligner import CrossViewAligner
from yolov8.core.experimental.hot_mirror_manager import HotMirrorManager
from yolov8.core.experimental.hpo_coordinator import HPOCoordinator


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class FlatConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class FakeBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict, str]] = []

    def publish(self, topic: str, payload: dict, sender: str = "system") -> None:
        self.events.append((topic, deepcopy(payload), sender))


class Clock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class FakeProcess:
    def __init__(self, pid: int = 4321, return_code=None, timeout_once: bool = False) -> None:
        self.pid = pid
        self.return_code = return_code
        self.timeout_once = timeout_once
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float] = []

    def poll(self):
        return self.return_code

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.return_code = -9

    def wait(self, timeout: float):
        self.wait_calls.append(timeout)
        if self.timeout_once:
            self.timeout_once = False
            raise subprocess.TimeoutExpired("mirror", timeout)
        self.return_code = 0
        return self.return_code


def coordination_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "experimental_coordination.agent.cluster_id": "cluster-test",
        "experimental_coordination.agent.state_ttl_seconds": 5.0,
        "experimental_coordination.agent.owner_confidence_threshold": 0.8,
        "experimental_coordination.agent.default_fps_limit": 30,
        "experimental_coordination.agent.conflict_fps_limit": 10,
        "experimental_coordination.agent.default_precision": "fp16",
        "experimental_coordination.agent.conflict_precision": "int8",
        "experimental_coordination.agent.max_action_history": 2,
        "experimental_coordination.hpo.task_timeout_seconds": 10.0,
        "experimental_coordination.hpo.max_result_history": 10,
        "experimental_coordination.cross_view.conflict_window_seconds": 2.0,
        "experimental_coordination.cross_view.target_ttl_seconds": 10.0,
        "experimental_coordination.cross_view.decision_fields": ["alert", "decision"],
        "experimental_coordination.cross_view.max_conflict_history": 2,
        "experimental_coordination.hot_mirror.heartbeat_timeout_seconds": 0.5,
        "experimental_coordination.hot_mirror.shutdown_timeout_seconds": 0.25,
        "experimental_coordination.hot_mirror.standby_command": ["python", "mirror.py"],
    }
    values.update(overrides)
    return values


def test_canonical_configs_share_experimental_coordination_contract() -> None:
    sections = []
    for path in CANONICAL_CONFIGS:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        sections.append(data["experimental_coordination"])
    assert all(section == sections[0] for section in sections[1:])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("experimental_coordination.agent.state_ttl_seconds", 0),
        ("experimental_coordination.agent.owner_confidence_threshold", 1.1),
        ("experimental_coordination.agent.default_fps_limit", 1.5),
        ("experimental_coordination.agent.conflict_fps_limit", 31),
        ("experimental_coordination.hpo.task_timeout_seconds", float("inf")),
        ("experimental_coordination.cross_view.decision_fields", []),
        ("experimental_coordination.hot_mirror.standby_command", "python mirror.py"),
    ],
)
def test_coordination_settings_reject_invalid_values(key: str, value: object) -> None:
    values = coordination_values(**{key: value})
    with pytest.raises((TypeError, ValueError)):
        CoordinationSettings.from_config(FlatConfig(values))


def test_coordination_settings_require_every_value() -> None:
    values = coordination_values()
    del values["experimental_coordination.hpo.max_result_history"]
    with pytest.raises(KeyError, match="max_result_history"):
        CoordinationSettings.from_config(FlatConfig(values))


def test_agent_arbitrates_duplicate_targets_without_mutating_input() -> None:
    clock = Clock()
    bus = FakeBus()
    coordinator = AgentCoordinator(cfg=FlatConfig(coordination_values()), bus=bus, clock=clock)
    first_state = {"target_id": "person-1", "confidence": 0.95, "nested": {"value": 1}}

    assert coordinator.broadcast_state("cam-a", first_state) == []
    first_state["nested"]["value"] = 99
    clock.value += 0.1
    actions = coordinator.broadcast_state("cam-b", {"target_id": "person-1", "confidence": 0.7})

    assert actions == [
        {
            "cluster_id": "cluster-test",
            "agent_id": "cam-b",
            "owner_agent_id": "cam-a",
            "target_id": "person-1",
            "action": "reduce_sampling",
            "fps_limit": 10,
            "precision": "int8",
            "timestamp": pytest.approx(100.1),
        }
    ]
    assert coordinator.agent_states["cam-a"]["nested"]["value"] == 1
    assert coordinator.get_optimal_config("cam-b") == {"fps_limit": 10, "precision": "int8"}
    assert coordinator.get_optimal_config("cam-a") == {"fps_limit": 30, "precision": "fp16"}
    assert [event[0] for event in bus.events].count("AGENT_ACTION_ASSIGN") == 1
    assert coordinator.broadcast_state("cam-b", {"target_id": "person-1", "confidence": 0.7}) == []


def test_agent_owner_change_history_limit_and_stale_pruning() -> None:
    clock = Clock()
    coordinator = AgentCoordinator(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        clock=clock,
    )
    coordinator.broadcast_state("a", {"target": "shared", "confidence": 0.6})
    coordinator.broadcast_state("b", {"target": "shared", "confidence": 0.5})
    clock.value += 0.1
    actions = coordinator.broadcast_state("b", {"target": "shared", "confidence": 0.9})
    assert actions[0]["agent_id"] == "a"
    assert actions[0]["owner_agent_id"] == "b"
    assert len(coordinator.action_history) == 2

    clock.value += 6.0
    assert coordinator.get_state_snapshot() == {}
    assert coordinator.get_optimal_config("a") == {"fps_limit": 30, "precision": "fp16"}


@pytest.mark.parametrize(
    ("agent_id", "state", "error"),
    [
        ("", {}, ValueError),
        ("a", [], TypeError),
        ("a", {"confidence": True}, ValueError),
        ("a", {"confidence": 2.0}, ValueError),
    ],
)
def test_agent_rejects_invalid_state(agent_id, state, error) -> None:
    coordinator = AgentCoordinator(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    with pytest.raises(error):
        coordinator.broadcast_state(agent_id, state)


def test_hpo_assigns_round_robin_and_completes_with_best_result() -> None:
    bus = FakeBus()
    dispatched: list[tuple[str, dict]] = []
    coordinator = HPOCoordinator(
        cfg=FlatConfig(coordination_values()),
        bus=bus,
        dispatcher=lambda node, task: dispatched.append((node, task)),
        clock=Clock(),
    )
    assignments = coordinator.distribute_search(
        ["node-a", "node-b"],
        [{"lr": 0.1}, {"lr": 0.2}, {"lr": 0.3}],
    )
    assert [assignment["node_id"] for assignment in assignments] == ["node-a", "node-b", "node-a"]
    assert [node for node, _ in dispatched] == ["node-a", "node-b", "node-a"]

    coordinator.on_node_result("node-a", 0.7, {"lr": 0.1})
    coordinator.on_node_result("node-b", 0.9, {"lr": 0.2})
    final = coordinator.on_node_result(
        "node-a",
        0.8,
        {"lr": 0.3},
        task_id=assignments[2]["task_id"],
    )
    assert final["status"] == "completed"
    assert coordinator.is_searching is False
    status = coordinator.get_status()
    assert status["best_result"]["score"] == 0.9
    completion = [payload for topic, payload, _ in bus.events if topic == "HPO_STATUS"][-1]
    assert completion["action"] == "search_completed"
    assert completion["completed_count"] == 3


def test_hpo_failure_timeout_stop_and_dispatch_failure_paths() -> None:
    clock = Clock()
    bus = FakeBus()
    coordinator = HPOCoordinator(cfg=FlatConfig(coordination_values()), bus=bus, clock=clock)
    assignments = coordinator.distribute_search(["node"], [{"x": 1}, {"x": 2}])
    failed = coordinator.on_node_failure("node", "worker offline", task_id=assignments[0]["task_id"])
    assert failed["status"] == "failed"
    clock.value += 11.0
    assert coordinator.expire_timed_out_tasks() == [assignments[1]["task_id"]]
    assert coordinator.is_searching is False

    assignments = coordinator.distribute_search(["node"], [{"x": 3}, {"x": 4}])
    assert coordinator.stop_search() == [item["task_id"] for item in assignments]
    assert coordinator.stop_search() == []

    failing = HPOCoordinator(
        cfg=FlatConfig(coordination_values()),
        bus=bus,
        dispatcher=lambda *_args: (_ for _ in ()).throw(RuntimeError("RPC down")),
    )
    assignment = failing.distribute_search(["node"], [{"x": 1}])[0]
    assert failing.tasks[assignment["task_id"]].status == "failed"
    assert failing.is_searching is False


@pytest.mark.parametrize(
    ("nodes", "batches", "error"),
    [
        ([], [{"x": 1}], ValueError),
        (["node", "node"], [{"x": 1}], ValueError),
        (["node"], [], ValueError),
        (["node"], [{}], ValueError),
        ("node", [{"x": 1}], TypeError),
    ],
)
def test_hpo_rejects_invalid_assignments(nodes, batches, error) -> None:
    coordinator = HPOCoordinator(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    with pytest.raises(error):
        coordinator.distribute_search(nodes, batches)


def test_hpo_rejects_overlap_unknown_results_and_invalid_scores() -> None:
    coordinator = HPOCoordinator(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    coordinator.distribute_search(["node"], [{"x": 1}])
    with pytest.raises(RuntimeError, match="already active"):
        coordinator.distribute_search(["node"], [{"x": 2}])
    with pytest.raises(KeyError, match="no assigned"):
        coordinator.on_node_result("other", 1.0, {})
    with pytest.raises(ValueError, match="finite"):
        coordinator.on_node_result("node", float("nan"), {})


def test_cross_view_projects_targets_reports_conflicts_once_and_resolves() -> None:
    clock = Clock()
    bus = FakeBus()
    aligner = CrossViewAligner(cfg=FlatConfig(coordination_values()), bus=bus, clock=clock)
    aligner.register_view("cam-a", np.eye(3))
    aligner.register_view("cam-b", np.array([[1, 0, 10], [0, 1, 20], [0, 0, 1]], dtype=float))

    assert aligner.sync_targets(
        "cam-a",
        [{"track_id": 7, "bbox": [0, 0, 10, 10], "alert": True}],
    ) == []
    conflicts = aligner.sync_targets(
        "cam-b",
        [{"track_id": 7, "bbox": [0, 0, 10, 10], "alert": False}],
    )
    assert len(conflicts) == 1
    assert conflicts[0]["camera_ids"] == ("cam-a", "cam-b")
    assert aligner.global_target_map["7"]["observations"]["cam-b"]["global_position"] == (15.0, 25.0)
    assert aligner._check_logic_conflicts() == []
    assert aligner.get_global_scene_state() == {
        "active_cameras": 2,
        "global_targets_count": 1,
        "cross_view_continuity": 1.0,
        "active_conflicts": 1,
    }

    aligner.sync_targets(
        "cam-b",
        [{"track_id": 7, "bbox": [0, 0, 10, 10], "alert": True}],
    )
    assert aligner.get_global_scene_state()["active_conflicts"] == 0
    aligner.sync_targets(
        "cam-b",
        [{"track_id": 7, "bbox": [0, 0, 10, 10], "alert": False}],
    )
    assert len(aligner.conflict_history) == 2


def test_cross_view_prunes_stale_targets_and_validates_inputs() -> None:
    clock = Clock()
    aligner = CrossViewAligner(cfg=FlatConfig(coordination_values()), bus=FakeBus(), clock=clock)
    with pytest.raises(ValueError, match="3x3"):
        aligner.register_view("bad", np.eye(2))
    with pytest.raises(ValueError, match="invertible"):
        aligner.register_view("bad", np.zeros((3, 3)))
    aligner.register_view("cam", np.eye(3))
    with pytest.raises(KeyError, match="not registered"):
        aligner.sync_targets("unknown", [])
    with pytest.raises(ValueError, match="positive area"):
        aligner.sync_targets("cam", [{"track_id": 1, "bbox": [1, 1, 0, 0]}])

    aligner.sync_targets("cam", [{"track_id": 1, "bbox": [0, 0, 2, 2]}])
    clock.value += 11.0
    assert aligner.get_global_scene_state()["global_targets_count"] == 0


def test_hot_mirror_real_process_contract_takeover_and_close() -> None:
    clock = Clock()
    bus = FakeBus()
    process = FakeProcess()
    launched: list[tuple[str, ...]] = []

    def launcher(command):
        launched.append(tuple(command))
        return process

    manager = HotMirrorManager(
        cfg=FlatConfig(coordination_values()),
        bus=bus,
        launcher=launcher,
        clock=clock,
    )
    assert manager.start_standby_mirror() == 4321
    assert manager.start_standby_mirror() == 4321
    assert launched == [("python", "mirror.py")]
    state = {"objects": [1]}
    manager.sync_state(state)
    state["objects"].append(2)
    assert manager.state_buffer == {"objects": [1]}
    assert manager.detect_and_switch() is False
    clock.value += 0.6
    assert manager.detect_and_switch() is True
    assert manager.detect_and_switch() is False
    assert manager.get_mirror_status()["takeover_completed"] is True
    manager.close()
    assert process.terminated is True
    assert manager.get_mirror_status()["mirror_ready"] is False


def test_hot_mirror_rejects_missing_or_dead_process_and_kills_on_timeout() -> None:
    empty_command = coordination_values(
        **{"experimental_coordination.hot_mirror.standby_command": []}
    )
    manager = HotMirrorManager(cfg=FlatConfig(empty_command), bus=FakeBus())
    with pytest.raises(ValueError, match="non-empty"):
        manager.start_standby_mirror()

    dead = HotMirrorManager(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        launcher=lambda _command: FakeProcess(return_code=1),
    )
    with pytest.raises(RuntimeError, match="exited"):
        dead.start_standby_mirror()

    invalid_pid = HotMirrorManager(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        launcher=lambda _command: SimpleNamespace(
            pid=None,
            poll=lambda: None,
            terminate=lambda: None,
            wait=lambda timeout: 0,
        ),
    )
    with pytest.raises(RuntimeError, match="valid process PID"):
        invalid_pid.start_standby_mirror()

    process = FakeProcess(timeout_once=True)
    manager = HotMirrorManager(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        launcher=lambda _command: process,
    )
    manager.start_standby_mirror()
    manager.close()
    assert process.killed is True


def test_hot_mirror_requires_active_process_for_sync_and_heartbeat() -> None:
    manager = HotMirrorManager(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    with pytest.raises(RuntimeError, match="not active"):
        manager.sync_state({})
    with pytest.raises(RuntimeError, match="not active"):
        manager.record_heartbeat()
    with pytest.raises(TypeError, match="mapping"):
        manager.sync_state([])


def test_coordination_settings_conversion_and_loader_edges(monkeypatch) -> None:
    class KeywordDefaultConfig(FlatConfig):
        def get(self, key: str, *, default=None):
            return self.values.get(key, default)

    settings = CoordinationSettings.from_config(KeywordDefaultConfig(coordination_values()))
    assert settings.agent.cluster_id == "cluster-test"

    invalid_cases = (
        ("experimental_coordination.agent.cluster_id", ""),
        ("experimental_coordination.agent.state_ttl_seconds", True),
        ("experimental_coordination.agent.state_ttl_seconds", object()),
        ("experimental_coordination.cross_view.decision_fields", ["alert", "alert"]),
        ("experimental_coordination.cross_view.decision_fields", [""]),
    )
    for key, value in invalid_cases:
        with pytest.raises(ValueError):
            CoordinationSettings.from_config(
                FlatConfig(coordination_values(**{key: value}))
            )

    from yolov8.core.experimental import coordination_config as module

    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: FlatConfig(coordination_values()),
    )
    assert module.load_coordination_settings().hpo.task_timeout_seconds == 10.0


def test_agent_covers_low_confidence_blank_targets_and_history_overflow() -> None:
    clock = Clock()
    coordinator = AgentCoordinator(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        clock=clock,
    )
    coordinator.broadcast_state("idle", {"confidence": 0.1})
    coordinator.broadcast_state("blank", {"target": "", "confidence": 0.1})
    assert coordinator.action_history == []

    coordinator.broadcast_state("a", {"target": "one", "confidence": 0.4})
    coordinator.broadcast_state("b", {"target": "one", "confidence": 0.3})
    assert coordinator.action_history[-1]["action"] == "switch_view"
    clock.value += 0.1
    coordinator.broadcast_state("b", {"target": "one", "confidence": 0.5})
    clock.value += 0.1
    coordinator.broadcast_state("a", {"target": "one", "confidence": 0.6})
    assert len(coordinator.action_history) == 2

    with pytest.raises(ValueError, match="cluster_id"):
        AgentCoordinator(" ", cfg=FlatConfig(coordination_values()))
    with pytest.raises(ValueError, match="finite"):
        coordinator.broadcast_state("bad", {"confidence": object()})
    with pytest.raises(ValueError, match="agent_id"):
        coordinator.get_optimal_config("")


def test_hpo_validates_task_identity_callbacks_and_trims_history() -> None:
    values = coordination_values(
        **{"experimental_coordination.hpo.max_result_history": 1}
    )
    coordinator = HPOCoordinator(cfg=FlatConfig(values), bus=FakeBus())
    assignments = coordinator.distribute_search(["a", "b"], [{"x": 1}, {"x": 2}])

    with pytest.raises(ValueError, match="node_id"):
        coordinator.on_node_result("", 1.0, {})
    with pytest.raises(KeyError, match="unknown HPO task"):
        coordinator.on_node_result("a", 1.0, {}, task_id="missing")
    with pytest.raises(ValueError, match="different node"):
        coordinator.on_node_result("b", 1.0, {}, task_id=assignments[0]["task_id"])
    with pytest.raises(TypeError, match="mapping"):
        coordinator.on_node_result("a", 1.0, [], task_id=assignments[0]["task_id"])
    with pytest.raises(ValueError, match="finite"):
        coordinator.on_node_result("a", True, {}, task_id=assignments[0]["task_id"])
    with pytest.raises(ValueError, match="finite"):
        coordinator.on_node_result("a", object(), {}, task_id=assignments[0]["task_id"])
    with pytest.raises(ValueError, match="error"):
        coordinator.on_node_failure("a", "", task_id=assignments[0]["task_id"])

    coordinator.on_node_result("a", 0.1, {}, task_id=assignments[0]["task_id"])
    with pytest.raises(RuntimeError, match="terminal"):
        coordinator.on_node_result("a", 0.2, {}, task_id=assignments[0]["task_id"])
    coordinator.on_node_result("b", 0.2, {}, task_id=assignments[1]["task_id"])
    assert len(coordinator.tasks) == 1
    assert coordinator.get_status()["best_result"]["score"] == 0.2

    with pytest.raises(TypeError, match="param_batches"):
        HPOCoordinator(cfg=FlatConfig(values), bus=FakeBus()).distribute_search(
            ["a"], "invalid"
        )


def test_hpo_defensive_missing_history_references_are_ignored() -> None:
    clock = Clock()
    coordinator = HPOCoordinator(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        clock=clock,
    )
    assignment = coordinator.distribute_search(["a"], [{"x": 1}])[0]
    del coordinator.tasks[assignment["task_id"]]
    clock.value += 11
    assert coordinator.expire_timed_out_tasks() == []
    assert coordinator.stop_search() == []


def test_cross_view_contract_edges_window_and_conflict_history_limit() -> None:
    clock = Clock()
    aligner = CrossViewAligner(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        clock=clock,
    )
    with pytest.raises(ValueError, match="cam_id"):
        aligner.register_view("", np.eye(3))
    aligner.register_view("a", np.eye(3))
    aligner.register_view("b", np.eye(3))
    with pytest.raises(ValueError, match="cam_id"):
        aligner.sync_targets("", [])
    with pytest.raises(TypeError, match="sequence"):
        aligner.sync_targets("a", "invalid")
    with pytest.raises(TypeError, match="mapping"):
        aligner.sync_targets("a", [object()])
    with pytest.raises(ValueError, match="four numeric"):
        aligner.sync_targets("a", [{"track_id": 1, "bbox": [1, 2]}])
    with pytest.raises(ValueError, match="four numeric"):
        aligner.sync_targets("a", [{"track_id": 1, "bbox": [0, 0, 1, object()]}])

    assert aligner.sync_targets("a", [{"bbox": [0, 0, 1, 1]}]) == []
    assert aligner.sync_targets("a", [{"target_id": 1, "alert": True}]) == []
    clock.value += 3.0
    assert aligner.sync_targets("b", [{"target_id": 1, "alert": False}]) == []

    infinity = CrossViewAligner(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    infinity.register_view("cam", np.array([[1, 0, 0], [0, 1, 0], [1, 0, -1]], dtype=float))
    with pytest.raises(ValueError, match="infinity"):
        infinity.sync_targets("cam", [{"track_id": 1, "bbox": [0, 0, 2, 2]}])

    limited = CrossViewAligner(cfg=FlatConfig(coordination_values()), bus=FakeBus())
    limited.register_view("a", np.eye(3))
    limited.register_view("b", np.eye(3))
    limited.sync_targets("a", [{"track_id": 1, "alert": True}])
    for value in (False, True, False, True, False):
        limited.sync_targets("b", [{"track_id": 1, "alert": value}])
    assert len(limited.conflict_history) == 2


def test_cross_view_stale_observation_clears_active_conflict() -> None:
    clock = Clock()
    values = coordination_values(
        **{"experimental_coordination.cross_view.target_ttl_seconds": 2.0}
    )
    aligner = CrossViewAligner(cfg=FlatConfig(values), bus=FakeBus(), clock=clock)
    aligner.register_view("a", np.eye(3))
    aligner.register_view("b", np.eye(3))
    aligner.sync_targets("a", [{"track_id": 1, "alert": True}])
    aligner.sync_targets("b", [{"track_id": 1, "alert": False}])
    assert aligner.get_global_scene_state()["active_conflicts"] == 1
    clock.value += 3.0
    assert aligner.get_global_scene_state()["active_conflicts"] == 0


def test_hot_mirror_real_default_launcher_context_and_edge_states() -> None:
    values = coordination_values(
        **{
            "experimental_coordination.hot_mirror.standby_command": [
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
            ]
        }
    )
    manager = HotMirrorManager(cfg=FlatConfig(values), bus=FakeBus())
    with manager as running:
        assert running.get_mirror_status()["mirror_ready"] is True
        running.record_heartbeat()
    assert manager.get_mirror_status()["mirror_ready"] is False

    process = FakeProcess()
    manual = HotMirrorManager(
        cfg=FlatConfig(coordination_values()),
        bus=FakeBus(),
        launcher=lambda _command: process,
        clock=Clock(),
    )
    with pytest.raises(TypeError, match="sequence"):
        manual.start_standby_mirror("python mirror.py")
    manual.start_standby_mirror(["custom", "mirror"])
    manual.last_heartbeat = None
    assert manual.detect_and_switch() is False
    manual.last_heartbeat = 0.0
    process.return_code = 1
    assert manual.detect_and_switch() is False
    assert manual._execute_takeover() is False
    manual.close()
    manual._terminate_process(None)
    manual._terminate_process(FakeProcess(return_code=0))
