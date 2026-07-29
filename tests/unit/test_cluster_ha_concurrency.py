import threading
from types import SimpleNamespace
from unittest.mock import Mock

from yolov8.core.cluster_ha_manager import ClusterHAController


class _RecoveringTaskRegistry(dict):
    def __init__(self, stale_task, current_task):
        super().__init__({"task-1": current_task})
        self._stale_task = stale_task

    def items(self):
        return [("task-1", self._stale_task)]


def test_ha_check_cancels_stale_failover_after_task_recovers():
    spec = SimpleNamespace(device="cpu")
    stale_task = {"spec": spec, "assigned_ip": "node-a", "is_active": False}
    current_task = {"spec": spec, "assigned_ip": "node-a", "is_active": True}
    controller = object.__new__(ClusterHAController)
    controller.discovery = SimpleNamespace(
        get_nodes=lambda: {"node-a": {"ip": "node-a", "status": "ONLINE"}}
    )
    controller._active_tasks = _RecoveringTaskRegistry(stale_task, current_task)
    controller._registry_lock = threading.Lock()
    controller._task_cooldowns = {}
    controller._reassign_cooldown = 0.0
    controller._find_best_node = Mock(return_value="node-a")

    controller._run_ha_checks()

    controller._find_best_node.assert_not_called()
