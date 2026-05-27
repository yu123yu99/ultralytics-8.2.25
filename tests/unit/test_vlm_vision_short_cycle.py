from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np


def test_vlm_action_filter_handles_missing_names_and_loitering_trigger() -> None:
    from yolov8.vlm.action_filter import VLMActionFilter

    action_filter = VLMActionFilter()
    assert action_filter.should_trigger_vlm([{"id": "x", "box": [1, 1, 2, 2]}], {}) is False

    crowd = [{"name": "person", "id": f"p{i}", "box": [i, 0, i + 1, 1]} for i in range(5)]
    assert action_filter.should_trigger_vlm(crowd, {}) is True

    loiter_filter = VLMActionFilter()
    detection = {"name": "person", "id": "tracked-person", "box": [10, 10, 30, 30]}
    for _ in range(loiter_filter.max_history - 1):
        assert loiter_filter.should_trigger_vlm([detection], {}) is False

    assert loiter_filter.should_trigger_vlm([detection], {}) is True
    assert len(loiter_filter.trajectory_cache["tracked-person"]) == loiter_filter.max_history


def test_affective_engine_publishes_report_and_formats_explanation(monkeypatch) -> None:
    from yolov8.vlm import affective_engine as module

    published: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(
        module,
        "event_bus",
        SimpleNamespace(publish=lambda topic, payload, sender="": published.append((topic, payload, sender))),
    )

    engine = module.AffectiveComputingEngine()
    report = engine.analyze_intent("operator is hesitating near the panel", "person-7")
    explanation = engine.explain_logic_to_human(["person near device", "device is moving"])

    assert report["person_id"] == "person-7"
    assert report["detected_state"] == "Hesitant"
    assert published == [("AFFECTIVE_AUDIT_REPORT", report, "AffectiveComputingEngine")]
    assert "person near device" in explanation
    assert "device is moving" in explanation


def test_batch_optimizers_cover_memory_parallel_scheduler_and_gpu_paths(monkeypatch) -> None:
    from yolov8.vlm.batch_optimizer import (
        DynamicBatchOptimizer,
        GPUBatchOptimizer,
        ParallelBatchProcessor,
        SmartBatchScheduler,
    )

    optimizer = DynamicBatchOptimizer(min_batch_size=2, max_batch_size=16, target_memory_mb=80.0)
    assert optimizer.estimate_batch_size(sample_memory_mb=5.0) == 16
    optimizer.update_memory_estimate(memory_mb=24.0, batch_size=3)
    assert optimizer.estimate_batch_size() == 10
    assert optimizer.split_into_batches(list(range(5)), batch_size=2) == [[0, 1], [2, 3], [4]]

    processor = ParallelBatchProcessor(num_workers=2)

    def process(batch, scale):
        if batch == ["bad"]:
            raise RuntimeError("boom")
        return [item * scale for item in batch]

    assert processor.process_batches_parallel([[1, 2], ["bad"], [3]], process, scale=10) == [10, 20, 30]

    scheduler = SmartBatchScheduler(initial_batch_size=2, adaptive=True)
    assert scheduler.schedule_batches(["a", "b", "c"], priority_scores=[0.1, 0.9, 0.3]) == [
        (0, ["b", "c"]),
        (1, ["a"]),
    ]
    for throughput in [10.0, 10.0, 10.0, 5.0, 5.0, 5.0]:
        scheduler.update_performance(batch_size=scheduler.batch_size, throughput=throughput)
    assert scheduler.batch_size == 1

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _index: SimpleNamespace(total_memory=1024 * 1024 * 1024),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    gpu_optimizer = GPUBatchOptimizer()
    assert gpu_optimizer.gpu_available is True
    assert gpu_optimizer.optimize_for_gpu(batch_size=256, image_size=(640, 640)) < 256

    fake_torch.cuda.get_device_properties = lambda _index: (_ for _ in ()).throw(RuntimeError("gpu gone"))
    assert gpu_optimizer.optimize_for_gpu(batch_size=8, image_size=(640, 640)) == 8


def test_collision_detector_treats_current_overlap_as_collision() -> None:
    from yolov8.vision.advanced.collision_detector import CollisionDetector, RiskLevel

    detector = CollisionDetector(safety_margin=1.0, ttc_threshold=3.0)
    pos1 = np.array([0.0, 0.0, 0.0])
    pos2 = np.array([0.5, 0.0, 0.0])
    zero = np.zeros(3)

    assert detector.compute_ttc(pos1, zero, pos2, zero) == 0.0
    assert detector.check_collision(pos1, zero, pos2, zero) == (True, 0.0)
    assert detector.assess_risk(pos1, zero, pos2, zero) == RiskLevel.CRITICAL
    np.testing.assert_allclose(detector.get_collision_point(pos1, zero, pos2, zero), np.array([0.25, 0.0, 0.0]))

    far_pos = np.array([10.0, 0.0, 0.0])
    assert detector.compute_ttc(pos1, zero, far_pos, zero) == np.inf
    assert detector.get_collision_point(pos1, zero, far_pos, zero) is None
    assert detector.check_trajectory_collision([pos1], [pos2], threshold=1.0) is True


def test_trajectory_predictor_estimates_velocity_and_prunes_history() -> None:
    from yolov8.vision.advanced.trajectory_predictor import TrajectoryPredictor

    predictor = TrajectoryPredictor(prediction_horizon=2.0, dt=1.0)
    predictor.max_history = 3
    predictor.update_target("car-1", np.array([0.0, 0.0, 0.0]), timestamp=1.0)
    predictor.update_target("car-1", np.array([1.0, 0.0, 0.0]), timestamp=2.0)

    velocity = predictor.get_velocity("car-1")
    assert velocity is not None
    assert velocity[0] > 0.0

    trajectory = predictor.predict_trajectory("car-1", num_steps=2)
    assert len(trajectory) == 2
    assert trajectory[-1][0] > trajectory[0][0]

    for i in range(5):
        predictor.update_target("car-1", np.array([float(i + 2), 0.0, 0.0]), timestamp=3.0 + i)
    assert len(predictor.history["car-1"]) == 3
    assert predictor.get_predicted_position("missing", 1.0) is None

    predictor.remove_target("car-1")
    assert predictor.get_velocity("car-1") is None
    predictor.clear_all()
    assert predictor.trackers == {}


def test_zone_alert_system_uses_state_transitions_without_duplicate_exit() -> None:
    from yolov8.vision.advanced.zone_alert import AlertType, Zone, ZoneAlertSystem

    system = ZoneAlertSystem()
    zone = Zone(
        zone_id="loading-bay",
        name="Loading Bay",
        points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
        alert_types=[AlertType.ENTRY, AlertType.EXIT, AlertType.LOITERING, AlertType.SPEEDING],
        max_speed=2.0,
        loitering_time=3.0,
    )
    system.add_zone(zone)

    first = system.check_target("person-1", (5.0, 5.0), velocity=(3.0, 0.0), timestamp=100.0)
    assert [alert.alert_type for alert in first] == [AlertType.ENTRY, AlertType.SPEEDING]

    second = system.check_target("person-1", (5.0, 5.0), velocity=(0.0, 0.0), timestamp=104.5)
    assert [alert.alert_type for alert in second] == [AlertType.LOITERING]

    exit_alerts = system.check_target("person-1", (12.0, 5.0), timestamp=105.0)
    assert [alert.alert_type for alert in exit_alerts] == [AlertType.EXIT]
    assert system.check_target("person-1", (12.0, 5.0), timestamp=106.0) == []

    assert system.point_in_polygon((1.0, 1.0), []) is False
    assert system.get_zone_info("loading-bay") is zone
    assert len(system.get_active_alerts(time_window=10**12)) >= 3

    system.clear_alerts()
    assert system.alerts == []
    system.remove_zone("loading-bay")
    assert system.get_zone_info("loading-bay") is None
