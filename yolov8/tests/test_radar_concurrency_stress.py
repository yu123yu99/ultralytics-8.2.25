#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thread-safety stress coverage for Radar3DTracker."""
from __future__ import annotations

import random
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.radar_filter import Radar3DTracker


class _StressConfig:
    values: ClassVar[dict[str, float]] = {
        "vision.radar.filter_dt": 0.033,
        "vision.radar.process_noise": 0.1,
        "vision.radar.measurement_noise": 0.3,
        "vision.radar.max_track_age": 10,
        "vision.radar.assoc_dist_m": 2.0,
        "vision.radar.measurement_depth_coeff": 0.0,
        "test.stress.duration_sec": 1.0,
        "test.stress.fps": 120,
        "test.stress.threads": 3,
    }

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def run_stress_test(
    duration_sec: float | None = None,
    fps: int | None = None,
    num_threads: int | None = None,
) -> bool:
    cfg = _StressConfig()
    tracker = Radar3DTracker(cfg)

    duration = duration_sec if duration_sec is not None else cfg.get("test.stress.duration_sec")
    frames_per_second = fps if fps is not None else cfg.get("test.stress.fps")
    threads_per_role = num_threads if num_threads is not None else cfg.get("test.stress.threads")
    delay = 1.0 / frames_per_second

    stop_event = threading.Event()
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def record_error(exc: BaseException) -> None:
        with errors_lock:
            errors.append(exc)
        stop_event.set()

    def writer_worker(thread_idx: int) -> None:
        rng = random.Random(1000 + thread_idx)  # noqa: S311 - deterministic stress data
        try:
            while not stop_event.is_set():
                detections = []
                for idx in range(rng.randint(1, 15)):
                    detections.append(
                        {
                            "track_id": idx + 1,
                            "class_name": "Person" if idx % 2 == 0 else "Car",
                            "position_3d": {
                                "x_m": rng.uniform(-5.0, 5.0),
                                "y_m": rng.uniform(0.0, 2.0),
                                "z_m": rng.uniform(1.0, 15.0),
                            },
                        }
                    )
                tracker.update(detections)
                time.sleep(delay)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion
            record_error(exc)

    def reader_worker() -> None:
        try:
            while not stop_event.is_set():
                for track in tracker.snapshot_tracks().values():
                    pos = track.get("last_seen_pos", {})
                    x = pos.get("x_m", 0.0)
                    y = pos.get("y_m", 0.0)
                    z = pos.get("z_m", 0.0)
                    _ = (x**2 + y**2 + z**2) ** 0.5
                time.sleep(delay * 0.5)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion
            record_error(exc)

    threads: list[threading.Thread] = []
    for idx in range(threads_per_role):
        threads.append(threading.Thread(target=writer_worker, args=(idx,), daemon=True))
        threads.append(threading.Thread(target=reader_worker, daemon=True))

    for thread in threads:
        thread.start()

    time.sleep(duration)
    stop_event.set()

    for thread in threads:
        thread.join(timeout=1.0)

    return not errors


def test_radar_tracker_concurrent_update_and_snapshot_read_is_thread_safe() -> None:
    assert run_stress_test(duration_sec=0.3, fps=180, num_threads=3)


def main() -> int:
    if run_stress_test():
        print("[PASS] Radar3DTracker concurrent update/snapshot stress check passed.")
        return 0
    print("[FAIL] Radar3DTracker concurrent update/snapshot stress check failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
