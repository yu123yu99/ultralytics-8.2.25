from types import SimpleNamespace

from yolov8.gui.widgets.runtime_guard_delivery_trend import (
    RuntimeGuardDeliveryTrendPanel,
    build_runtime_guard_delivery_trend_points,
)


def _delivery(completed_at: str, **overrides):
    values = {
        "completed_at": completed_at,
        "status": "success",
        "sla_ms": 1000.0,
        "channel_results": {},
        "channel_latency_ms": {},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_delivery_trend_points_use_only_measured_channel_latency():
    points = build_runtime_guard_delivery_trend_points(
        [
            _delivery(
                "2026-07-10 12:02:00",
                channel_results={"wxwork": True},
                channel_latency_ms={"wxwork": "bad"},
            ),
            _delivery(
                "2026-07-10 12:00:00",
                channel_results={"wxwork": True, "dingtalk": False},
                channel_latency_ms={"wxwork": 120.0, "dingtalk": 1300.0},
            ),
            _delivery(
                "2026-07-10 12:01:00",
                channel_results={"wxwork": True},
                channel_latency_ms={"wxwork": 180.0},
            ),
        ],
        channel="wxwork",
        limit=1,
    )

    assert len(points) == 1
    assert points[0].completed_at == "2026-07-10 12:01:00"
    assert points[0].latency_ms == 180.0
    assert points[0].sla_breached is False


def test_delivery_trend_panel_filters_channel_and_renders_sla(qtbot, qapp):
    panel = RuntimeGuardDeliveryTrendPanel()
    qtbot.addWidget(panel)
    panel.resize(720, 260)
    panel.set_deliveries(
        [
            _delivery(
                "2026-07-10 12:00:00",
                status="partial",
                channel_results={"wxwork": True, "dingtalk": False},
                channel_latency_ms={"wxwork": 120.0, "dingtalk": 1300.0},
            ),
            _delivery(
                "2026-07-10 12:01:00",
                channel_results={"wxwork": True, "dingtalk": True},
                channel_latency_ms={"wxwork": 180.0, "dingtalk": 800.0},
            ),
        ]
    )
    panel.show()
    qapp.processEvents()

    assert panel.point_count == 4
    assert "超时 1" in panel._summary_label.text()
    dingtalk_index = panel._channel_combo.findData("dingtalk")
    panel._channel_combo.setCurrentIndex(dingtalk_index)
    qapp.processEvents()

    assert panel.point_count == 2
    assert {point.channel for point in panel.points} == {"dingtalk"}
    assert "P95 1300.0 ms" in panel._summary_label.text()
    assert "失败 1" in panel._summary_label.text()
    image = panel._canvas.grab().toImage()
    sampled_colors = {
        image.pixelColor(x, y).rgba()
        for x in range(0, image.width(), 8)
        for y in range(0, image.height(), 8)
    }
    assert len(sampled_colors) >= 4
