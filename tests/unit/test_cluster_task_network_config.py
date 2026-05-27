from yolov8.core.cluster_task_engine import (
    DEFAULT_TASK_BIND_HOST,
    DEFAULT_TASK_PORT,
    ClusterWorkerServer,
    load_cluster_task_network_config,
)


class _DummyConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_cluster_task_network_config_reads_unified_config():
    config = _DummyConfig(
        {
            "cluster.task_bind_host": "127.0.0.1",
            "cluster.task_port": "59001",
        }
    )

    assert load_cluster_task_network_config(config) == ("127.0.0.1", 59001)


def test_cluster_task_network_config_uses_safe_defaults_for_invalid_values():
    config = _DummyConfig(
        {
            "cluster.task_bind_host": "",
            "cluster.task_port": "not-a-port",
        }
    )

    assert load_cluster_task_network_config(config) == (
        DEFAULT_TASK_BIND_HOST,
        DEFAULT_TASK_PORT,
    )


def test_cluster_worker_server_stores_configured_bind_target():
    config = _DummyConfig(
        {
            "cluster.task_bind_host": "127.0.0.1",
            "cluster.task_port": 59002,
        }
    )

    server = ClusterWorkerServer(config=config)

    assert server._bind_host == "127.0.0.1"
    assert server._task_port == 59002

