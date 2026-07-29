from __future__ import annotations

import logging
import subprocess

from yolov8.api.auxiliary_services import ApiAuxiliaryServices


def test_auxiliary_services_close_in_reverse_order_and_only_once() -> None:
    calls = []
    services = ApiAuxiliaryServices(
        logger=logging.getLogger("test.api.auxiliary"),
        process_shutdown_timeout_sec=0.1,
    )
    services.add("first", lambda: calls.append("first"))
    services.add("second", lambda: calls.append("second"))

    assert services.close() is True
    assert services.close() is True
    assert calls == ["second", "first"]


def test_auxiliary_process_terminates_then_waits() -> None:
    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.calls = []

        def poll(self):
            return self.returncode

        def terminate(self):
            self.calls.append("terminate")

        def wait(self, timeout):
            self.calls.append(("wait", timeout))
            self.returncode = 0
            return 0

    process = FakeProcess()
    services = ApiAuxiliaryServices(
        logger=logging.getLogger("test.api.auxiliary"),
        process_shutdown_timeout_sec=0.25,
    )
    services.add_process("process", process)

    assert services.close() is True
    assert process.calls == ["terminate", ("wait", 0.25)]


def test_auxiliary_process_kills_after_terminate_timeout() -> None:
    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.calls = []
            self.wait_count = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.calls.append("terminate")

        def kill(self):
            self.calls.append("kill")

        def wait(self, timeout):
            self.calls.append(("wait", timeout))
            self.wait_count += 1
            if self.wait_count == 1:
                raise subprocess.TimeoutExpired("fake", timeout)
            self.returncode = -9
            return self.returncode

    process = FakeProcess()
    services = ApiAuxiliaryServices(
        logger=logging.getLogger("test.api.auxiliary"),
        process_shutdown_timeout_sec=0.25,
    )
    services.add_process("process", process)

    assert services.close() is True
    assert process.calls == [
        "terminate",
        ("wait", 0.25),
        "kill",
        ("wait", 0.25),
    ]
