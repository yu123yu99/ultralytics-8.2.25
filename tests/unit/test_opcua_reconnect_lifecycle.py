import threading

from yolov8.core.protocols import opcua_client as opcua_client_module


def test_auto_reconnect_thread_start_is_idempotent_and_stoppable(monkeypatch):
    created_threads = []

    class FakeThread:
        def __init__(self, *, target, name, daemon):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False
            created_threads.append(self)

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    monkeypatch.setattr(opcua_client_module.threading, "Thread", FakeThread)
    client = opcua_client_module.OPCUAClient.__new__(opcua_client_module.OPCUAClient)
    client._stop_reconnect = threading.Event()
    client._reconnect_thread = None

    client.start_auto_reconnect()
    first_thread = client._reconnect_thread
    client.start_auto_reconnect()

    assert len(created_threads) == 1
    assert client._reconnect_thread is first_thread
    assert first_thread.started is True

    client.stop_auto_reconnect()
    assert client._stop_reconnect.is_set()
