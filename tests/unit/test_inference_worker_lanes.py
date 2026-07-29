from __future__ import annotations

import threading
import time

import pytest

from yolov8.utils.inference_worker import (
    InferenceWorkerRetiredError,
    bind_model_inference_worker,
    build_inference_worker_key,
    get_active_inference_worker_keys,
    get_model_inference_worker_key,
    run_on_inference_worker,
    retire_inference_worker,
    shutdown_all_inference_workers,
    shutdown_inference_worker,
    unbind_model_inference_worker,
)


@pytest.fixture(autouse=True)
def _clean_workers():
    shutdown_all_inference_workers()
    yield
    shutdown_all_inference_workers()


def _measure_lane_overlap(worker_keys: tuple[str, str]) -> tuple[int, float]:
    state = {"active": 0, "maximum": 0}
    state_lock = threading.Lock()

    def work() -> None:
        with state_lock:
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        time.sleep(0.1)
        with state_lock:
            state["active"] -= 1

    threads = [
        threading.Thread(
            target=run_on_inference_worker,
            args=(work,),
            kwargs={"worker_key": worker_key},
        )
        for worker_key in worker_keys
    ]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    return state["maximum"], time.perf_counter() - started


def test_distinct_inference_lanes_run_in_parallel() -> None:
    maximum, _elapsed = _measure_lane_overlap(("cpu-model", "cuda-model"))

    assert maximum == 2


def test_same_inference_lane_remains_serial() -> None:
    maximum, _elapsed = _measure_lane_overlap(("shared-model", "shared-model"))

    assert maximum == 1


def test_inference_lane_is_reentrant_and_recreatable() -> None:
    result = run_on_inference_worker(
        lambda: run_on_inference_worker(
            lambda: "ok",
            worker_key="reentrant",
        ),
        worker_key="reentrant",
    )

    assert result == "ok"
    assert get_active_inference_worker_keys() == ("reentrant",)
    assert shutdown_inference_worker("reentrant") is True
    assert shutdown_inference_worker("reentrant") is False
    assert run_on_inference_worker(lambda: "again", worker_key="reentrant") == "again"


def test_model_worker_binding_and_hashed_key_do_not_expose_path(tmp_path) -> None:
    class Model:
        pass

    model = Model()
    model_path = tmp_path / "private-model-name.pt"
    worker_key = build_inference_worker_key(
        model_path,
        "cuda:0",
        owner_key="owner",
    )

    assert "private-model-name" not in str(worker_key)
    assert bind_model_inference_worker(model, worker_key) == worker_key
    assert get_model_inference_worker_key(model) == worker_key

    unbind_model_inference_worker(model, worker_key)

    assert get_model_inference_worker_key(model) is None


def test_retired_model_lane_rejects_late_calls_without_recreating_executor(
    tmp_path,
) -> None:
    worker_key = build_inference_worker_key(
        tmp_path / "model.pt",
        "cpu",
        owner_key="owner",
    )
    assert run_on_inference_worker(lambda: "ready", worker_key=worker_key) == "ready"

    assert retire_inference_worker(worker_key) is True

    with pytest.raises(InferenceWorkerRetiredError, match="retired"):
        run_on_inference_worker(lambda: "late", worker_key=worker_key)
    assert get_active_inference_worker_keys() == ()
