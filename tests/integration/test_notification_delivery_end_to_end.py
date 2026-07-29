import json
import socketserver
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from yolov8.apps.notification_hub import NotificationHub
from yolov8.utils.ops_feature_hub import (
    link_runtime_guard_alerts,
    list_runtime_guard_alert_events,
    list_runtime_guard_notification_deliveries,
    requeue_runtime_guard_notification_dead_letter,
    retry_runtime_guard_alert_notification,
)

pytestmark = pytest.mark.integration


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        if key in self.values:
            return self.values[key]
        current = self.values
        for part in str(key).split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current


class _NotificationHandler(BaseHTTPRequestHandler):
    server_version = "NotificationTest/1.0"

    def log_message(self, *_args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length)
        self.server.requests.append((self.path, body))
        if self.path == "/slow":
            time.sleep(0.2)
            payload = b'{"errcode":0}'
        elif self.path == "/malformed":
            payload = b"{not-json"
        elif self.path == "/reject":
            payload = b'{"errcode":40013}'
        else:
            payload = b'{"errcode":0}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _LocalNotificationHttpServer:
    def __enter__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _NotificationHandler)
        self.server.requests = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)


class _SmtpHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"220 localhost test relay\r\n")
        self.wfile.flush()
        mailfrom = ""
        recipients = []
        while True:
            line = self.rfile.readline()
            if not line:
                return
            command = line.decode("utf-8", errors="replace").strip()
            upper = command.upper()
            if upper.startswith(("EHLO", "HELO")):
                self.wfile.write(b"250-localhost\r\n250 SIZE 10485760\r\n")
            elif upper.startswith("MAIL FROM:"):
                sender_value = command.split(":", 1)[1].strip()
                mailfrom = (
                    sender_value.split(">", 1)[0].lstrip("<")
                    if ">" in sender_value
                    else sender_value.split(" ", 1)[0].strip("<>")
                )
                self.wfile.write(b"250 sender accepted\r\n")
            elif upper.startswith("RCPT TO:"):
                recipients.append(command.split(":", 1)[1].strip().strip("<>"))
                self.wfile.write(b"250 recipient accepted\r\n")
            elif upper == "DATA":
                self.wfile.write(b"354 end with <CRLF>.<CRLF>\r\n")
                self.wfile.flush()
                chunks = []
                while True:
                    data_line = self.rfile.readline()
                    if data_line in {b".\r\n", b".\n", b""}:
                        break
                    chunks.append(data_line)
                self.server.messages.append(
                    (self.client_address, mailfrom, recipients, b"".join(chunks))
                )
                self.wfile.write(b"250 queued\r\n")
            elif upper == "QUIT":
                self.wfile.write(b"221 bye\r\n")
                self.wfile.flush()
                return
            else:
                self.wfile.write(b"250 ok\r\n")
            self.wfile.flush()


class _ThreadingSmtpServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _LocalSmtpServer:
    def __enter__(self):
        self.server = _ThreadingSmtpServer(("127.0.0.1", 0), _SmtpHandler)
        self.server.messages = []
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)


def _notification_config(base_url: str, *, timeout_sec: float = 0.5):
    return _Config(
        {
            "notification": {
                "timeout_sec": timeout_sec,
                "cooldown_min": 0.0,
                "wxwork": {
                    "enabled": True,
                    "webhook_url": f"{base_url}/success",
                },
                "dingtalk": {
                    "enabled": True,
                    "webhook_url": f"{base_url}/reject",
                    "at_mobiles": "",
                },
                "smtp": {"enabled": False},
            }
        }
    )


def _runtime_config(base_url: str):
    config = _notification_config(base_url)
    config.values["notification"]["wxwork"]["webhook_url"] = f"{base_url}/reject"
    config.values["notification"]["dingtalk"]["enabled"] = False
    config.values["runtime_guard"] = {
        "alert_sample_window": 3,
        "alert_memory_growth_mb": 1000.0,
        "alert_max_threads": 100,
        "alert_min_fps": 1.0,
        "alert_consecutive_samples": 3,
        "alert_gpu_memory_pct": 85.0,
        "alert_gpu_temperature_c": 100.0,
        "alert_pressure_samples": 3,
        "alert_cooldown_minutes": 30.0,
        "notification_retry_max_attempts": 1,
        "notification_retry_cooldown_sec": 0.0,
        "notification_delivery_history_limit": 100,
        "notification_delivery_sla_ms": 1000.0,
        "notification_dead_letter_escalation_enabled": True,
        "notification_dead_letter_routes": [
            {
                "min_cycle": 1,
                "escalation_level": 1,
                "assignee": "HTTP值班员",
                "channels": ["wxwork"],
                "severities": ["高"],
            }
        ],
    }
    return config


def _samples():
    return [
        SimpleNamespace(
            sampled_at=f"2026-07-10 10:0{index}:00",
            memory_mb=512.0,
            thread_count=8,
            fps=20.0,
            gpu_memory_pct=90.0,
            gpu_temperature_c=60.0,
            inference_memory_alert_active=False,
            inference_degraded=False,
        )
        for index in range(3)
    ]


def _wait_for_event(project_root, event_id, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events = list_runtime_guard_alert_events(project_root=project_root)
        event = next((item for item in events if item.event_id == event_id), None)
        if event is not None and predicate(event):
            return event
        time.sleep(0.02)
    raise AssertionError(f"event did not reach expected state: {event_id}")


def _wait_for_deliveries(project_root, event_id, config, count, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        records = list_runtime_guard_notification_deliveries(
            project_root=project_root,
            event_id=event_id,
            config=config,
        )
        if len(records) >= count:
            return records
        time.sleep(0.02)
    raise AssertionError(f"delivery history did not reach {count}: {event_id}")


def test_real_http_channels_report_success_failure_and_latency():
    with _LocalNotificationHttpServer() as endpoint:
        hub = NotificationHub(_notification_config(endpoint.base_url))
        completed = threading.Event()
        callbacks = []

        accepted = hub.send(
            rule_id="http_contract",
            on_complete=lambda results: (callbacks.append(results), completed.set()),
            rule_name="HTTP contract",
        )

        assert accepted is True
        assert completed.wait(timeout=3.0)
        results = callbacks[0]
        assert results == {"wxwork": True, "dingtalk": False}
        assert set(results.channel_latency_ms) == {"wxwork", "dingtalk"}
        assert all(value >= 0.0 for value in results.channel_latency_ms.values())
        assert sorted(path for path, _body in endpoint.server.requests) == [
            "/reject",
            "/success",
        ]
        assert json.loads(endpoint.server.requests[0][1])["msgtype"] == "text"
        assert hub.close()


def test_real_http_channels_handle_timeout_and_malformed_response():
    with _LocalNotificationHttpServer() as endpoint:
        config = _notification_config(endpoint.base_url, timeout_sec=0.05)
        config.values["notification"]["wxwork"]["webhook_url"] = (
            f"{endpoint.base_url}/slow"
        )
        config.values["notification"]["dingtalk"]["webhook_url"] = (
            f"{endpoint.base_url}/malformed"
        )
        hub = NotificationHub(config)
        started_at = time.monotonic()

        results = hub.test_send()

        assert results == {"wxwork": False, "dingtalk": False, "smtp": None}
        assert results.channel_latency_ms["wxwork"] >= 40.0
        assert time.monotonic() - started_at < 1.0
        assert hub.close()


def test_real_smtp_plain_relay_and_connection_failure():
    with _LocalSmtpServer() as endpoint:
        config = _Config(
            {
                "notification": {
                    "timeout_sec": 0.5,
                    "wxwork": {"enabled": False},
                    "dingtalk": {"enabled": False},
                    "smtp": {
                        "enabled": True,
                        "host": "127.0.0.1",
                        "port": endpoint.port,
                        "username": "sender@example.com",
                        "password": "",
                        "to": "receiver@example.com",
                        "security": "plain",
                        "auth_enabled": False,
                        "timeout_sec": 0.5,
                    },
                }
            }
        )
        hub = NotificationHub(config)

        results = hub.test_send()

        assert results == {"wxwork": None, "dingtalk": None, "smtp": True}
        assert results.channel_latency_ms["smtp"] >= 0.0
        assert len(endpoint.server.messages) == 1
        assert endpoint.server.messages[0][1] == "sender@example.com"
        assert endpoint.server.messages[0][2] == ["receiver@example.com"]
        closed_port = endpoint.port
        assert hub.close()

    config.values["notification"]["smtp"]["port"] = closed_port
    failure_hub = NotificationHub(config)
    try:
        assert failure_hub._send_smtp("connection failure") is False
    finally:
        assert failure_hub.close()


def test_real_http_runtime_guard_dead_letter_requeue_and_recovery(tmp_path):
    with _LocalNotificationHttpServer() as endpoint:
        config = _runtime_config(endpoint.base_url)
        hub = NotificationHub(config)
        event = link_runtime_guard_alerts(
            project_root=tmp_path,
            samples=_samples(),
            config=config,
            now=datetime(2026, 7, 10, 10, 3, 0),
            notification_hub=hub,
        )[0]
        dead = _wait_for_event(
            tmp_path,
            event.event_id,
            lambda item: (
                item.notification_dead_letter
                and bool(item.notification_escalation_ticket_id)
            ),
        )

        assert dead.notification_escalation_level == 1
        assert dead.notification_escalation_assignee == "HTTP值班员"
        config.values["notification"]["wxwork"]["webhook_url"] = (
            f"{endpoint.base_url}/success"
        )
        requeue_runtime_guard_notification_dead_letter(
            event.event_id,
            project_root=tmp_path,
            config=config,
            now=datetime(2026, 7, 10, 10, 3, 2),
        )
        retry_runtime_guard_alert_notification(
            event.event_id,
            project_root=tmp_path,
            config=config,
            notification_hub=hub,
            now=datetime(2026, 7, 10, 10, 3, 3),
        )
        recovered = _wait_for_event(
            tmp_path,
            event.event_id,
            lambda item: item.notification_sent,
        )
        deliveries = _wait_for_deliveries(
            tmp_path,
            event.event_id,
            config,
            2,
        )

        assert recovered.notification_escalation_recovered_at
        assert [record.status for record in deliveries] == ["success", "dead_letter"]
        assert all(record.channel_latency_ms["wxwork"] >= 0.0 for record in deliveries)
        assert [path for path, _body in endpoint.server.requests] == [
            "/reject",
            "/success",
        ]
        assert hub.close()
