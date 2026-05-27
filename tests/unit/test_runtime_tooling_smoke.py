from __future__ import annotations

import numpy as np

from yolov8.utils import performance_benchmark, shadow_trainer


def test_performance_benchmark_records_caught_failures() -> None:
    benchmark = performance_benchmark.PerformanceBenchmark()

    @benchmark.measure("boom")
    def broken():
        raise RuntimeError("expected failure")

    assert broken() is None
    assert benchmark.results[-1]["success"] is False
    assert benchmark.results[-1]["error"] == "expected failure"


def test_standard_benchmark_model_load_is_guarded_by_cuda(monkeypatch) -> None:
    benchmark = performance_benchmark.create_standard_benchmark()
    monkeypatch.setattr(
        performance_benchmark.torch.cuda,
        "is_available",
        lambda: False,
    )

    assert len(benchmark.tests) == 3
    assert benchmark.tests[-1]["function"]() is None
    assert benchmark.results[-1]["success"] is True


def test_hard_example_miner_records_uncertain_frame(monkeypatch, tmp_path) -> None:
    written: list[tuple[str, tuple[int, ...]]] = []

    class ImmediateThread:
        def __init__(self, target):
            self._target = target
            self.daemon = False

        def start(self):
            self._target()

    monkeypatch.setattr(shadow_trainer.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(
        shadow_trainer.cv2,
        "imwrite",
        lambda path, frame: written.append((path, tuple(frame.shape))) or True,
    )

    miner = shadow_trainer.HardExampleMiner(
        mine_dir=str(tmp_path),
        cooldown_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    miner.process_frame_results(frame, [{"conf": 0.3}])

    assert len(written) == 1
    assert written[0][1] == (4, 4, 3)
    assert miner.frames_since_last_mine == 0


def test_shadow_trainer_pack_and_upload_removes_cached_images(tmp_path) -> None:
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"fake-image")

    trainer = shadow_trainer.ShadowTrainer(mine_dir=str(tmp_path))

    assert trainer.pack_and_upload("https://example.invalid/upload") == 1
    assert not image_path.exists()
