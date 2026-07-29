from yolov8.utils.smart_load_balancer import GPULoadInfo, SmartLoadBalancer
from yolov8.utils.system.resource_manager import FileManager


def _load(gpu_id: int, score: float, *, memory_total_mb: float = 100.0):
    return GPULoadInfo(
        gpu_id=gpu_id,
        utilization=25.0,
        memory_used_mb=10.0,
        memory_total_mb=memory_total_mb,
        performance_score=score,
    )


def test_file_manager_tracks_duplicate_opens_and_force_closes_handles(tmp_path):
    path = tmp_path / "shared.txt"
    path.write_text("payload", encoding="utf-8")
    manager = FileManager()

    with manager.open_file(path, encoding="utf-8") as first:
        with manager.open_file(path, encoding="utf-8") as second:
            assert manager.get_open_files()[str(path)]["open_count"] == 2

            manager.force_close_all()

            assert first.closed
            assert second.closed
            assert manager.get_open_files() == {}

    assert manager.get_open_files() == {}


def test_batch_distribution_handles_zero_scores_and_small_batches():
    balancer = SmartLoadBalancer()
    for gpu_id in range(4):
        balancer.update_gpu_load(gpu_id, _load(gpu_id, 0.0))

    distribution = balancer.distribute_batch_sizes(2, [0, 1, 2, 3])

    assert distribution == {0: 1, 1: 1, 2: 0, 3: 0}
    assert sum(distribution.values()) == 2
    assert min(distribution.values()) >= 0


def test_batch_distribution_uses_largest_remainders_and_preserves_total():
    balancer = SmartLoadBalancer()
    balancer.update_gpu_load(0, _load(0, 0.75))
    balancer.update_gpu_load(1, _load(1, 0.25))

    distribution = balancer.distribute_batch_sizes(10, [0, 1])

    assert distribution == {0: 8, 1: 2}
    assert sum(distribution.values()) == 10


def test_round_robin_starts_with_first_gpu_and_cycles_in_order():
    balancer = SmartLoadBalancer()
    balancer.strategy = "round_robin"

    selected = [balancer.select_best_gpu([3, 5, 7]) for _ in range(4)]

    assert selected == [3, 5, 7, 3]


def test_load_history_repair_and_zero_capacity_selection_are_safe():
    balancer = SmartLoadBalancer()
    balancer.gpu_load_history[0] = balancer.gpu_load_history.setdefault(0, [])
    balancer.update_gpu_load(0, _load(0, 0.5, memory_total_mb=0.0))
    balancer.strategy = "least_loaded"

    assert balancer.select_best_gpu([0, 1]) in {0, 1}
    assert len(balancer.gpu_performance_history[0]) == 1
