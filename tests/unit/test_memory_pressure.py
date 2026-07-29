from yolov8.core.inference.memory_pressure import (
    MemoryPressureController,
    MemoryPressurePolicy,
)


def _policy() -> MemoryPressurePolicy:
    return MemoryPressurePolicy(
        sys_yellow_pct=80.0,
        sys_orange_pct=85.0,
        gpu_yellow_pct=70.0,
        gpu_orange_pct=90.0,
        hysteresis_pct=10.0,
        alert_log_cooldown_sec=30.0,
        cleanup_cooldown_sec=60.0,
        alert_recovery_cooldown_sec=5.0,
        degradation_cooldown_sec=4.0,
    )


def test_system_pressure_is_deduplicated_without_gpu_cleanup() -> None:
    controller = MemoryPressureController(_policy())

    started = controller.evaluate(sys_memory_pct=81.0, gpu_memory_pct=20.0, now=0.0)
    repeated = controller.evaluate(sys_memory_pct=82.0, gpu_memory_pct=20.0, now=1.0)
    sustained = controller.evaluate(sys_memory_pct=82.0, gpu_memory_pct=20.0, now=30.0)

    assert started.alert_started is True
    assert started.should_log_alert is True
    assert started.should_cleanup_gpu is False
    assert repeated.should_log_alert is False
    assert sustained.should_log_alert is True
    assert controller.snapshot()["episode_count"] == 1


def test_gpu_cleanup_respects_its_own_cooldown() -> None:
    controller = MemoryPressureController(_policy())

    first = controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=71.0, now=10.0)
    assert first.should_cleanup_gpu is True
    assert controller.claim_cleanup(10.0) is True
    controller.record_cleanup_result(succeeded=True)

    repeated = controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=72.0, now=20.0)
    elapsed = controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=72.0, now=70.0)

    assert repeated.should_cleanup_gpu is False
    assert elapsed.should_cleanup_gpu is True
    assert controller.snapshot()["cleanup_count"] == 1


def test_failed_gpu_cleanup_attempt_is_also_rate_limited() -> None:
    controller = MemoryPressureController(_policy())
    first = controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=71.0, now=0.0)
    assert first.should_cleanup_gpu is True
    assert controller.claim_cleanup(0.0) is True
    controller.record_cleanup_result(succeeded=False)

    repeated = controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=71.0, now=1.0)

    assert repeated.should_cleanup_gpu is False
    assert controller.snapshot()["cleanup_attempt_count"] == 1
    assert controller.snapshot()["cleanup_count"] == 0


def test_gpu_cleanup_claim_is_atomic_for_concurrent_decisions() -> None:
    controller = MemoryPressureController(_policy())
    controller.evaluate(sys_memory_pct=30.0, gpu_memory_pct=71.0, now=0.0)

    assert controller.claim_cleanup(0.0) is True
    assert controller.claim_cleanup(0.0) is False
    assert controller.snapshot()["cleanup_attempt_count"] == 1


def test_alert_and_degradation_recover_only_after_hysteresis_cooldowns() -> None:
    controller = MemoryPressureController(_policy())
    started = controller.evaluate(sys_memory_pct=86.0, gpu_memory_pct=None, now=0.0)

    first_low = controller.evaluate(sys_memory_pct=69.0, gpu_memory_pct=None, now=10.0)
    too_early = controller.evaluate(sys_memory_pct=69.0, gpu_memory_pct=None, now=13.0)
    recovered = controller.evaluate(sys_memory_pct=69.0, gpu_memory_pct=None, now=15.0)

    assert started.degradation_started is True
    assert first_low.alert_active is True
    assert too_early.degraded is True
    assert recovered.alert_recovered is True
    assert recovered.degradation_recovered is True
    assert recovered.alert_active is False
    assert recovered.degraded is False


def test_pressure_between_yellow_and_recovery_threshold_does_not_flap() -> None:
    controller = MemoryPressureController(_policy())
    controller.evaluate(sys_memory_pct=81.0, gpu_memory_pct=None, now=0.0)

    decision = controller.evaluate(sys_memory_pct=75.0, gpu_memory_pct=None, now=100.0)

    assert decision.alert_active is True
    assert decision.alert_recovered is False
