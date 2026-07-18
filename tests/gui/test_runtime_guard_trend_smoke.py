from types import SimpleNamespace

from yolov8.gui.widgets.runtime_guard_trend import (
    RuntimeGuardTrendPanel,
    build_runtime_trend_points,
)


def _sample(sampled_at: str, **overrides):
    values = {
        "sampled_at": sampled_at,
        "gpu_memory_pct": None,
        "gpu_temperature_c": None,
        "inference_memory_alert_active": False,
        "inference_degraded": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_runtime_trend_points_normalize_order_limit_and_legacy_values():
    points = build_runtime_trend_points(
        [
            _sample(
                "2026-07-10 12:02:00",
                gpu_memory_pct="bad",
                gpu_temperature_c=float("nan"),
                inference_memory_alert_active="false",
                inference_degraded="1",
            ),
            _sample(
                "2026-07-10 12:00:00",
                gpu_memory_pct="21.5",
                gpu_temperature_c=62,
            ),
            _sample(
                "2026-07-10 12:01:00",
                gpu_memory_pct=23,
                gpu_temperature_c=64,
                inference_memory_alert_active="true",
            ),
        ],
        limit=2,
    )

    assert [point.sampled_at for point in points] == [
        "2026-07-10 12:01:00",
        "2026-07-10 12:02:00",
    ]
    assert points[0].gpu_memory_pct == 23.0
    assert points[0].pressure_active is True
    assert points[1].gpu_memory_pct is None
    assert points[1].gpu_temperature_c is None
    assert points[1].pressure_active is False
    assert points[1].degraded is True


def test_runtime_trend_panel_renders_metrics_and_pressure_markers(qtbot, qapp):
    panel = RuntimeGuardTrendPanel()
    qtbot.addWidget(panel)
    panel.resize(720, 260)
    panel.set_samples(
        [
            _sample(
                "2026-07-10 12:00:00",
                gpu_memory_pct=20,
                gpu_temperature_c=60,
            ),
            _sample(
                "2026-07-10 12:01:00",
                gpu_memory_pct=30,
                gpu_temperature_c=65,
                inference_memory_alert_active=True,
            ),
            _sample(
                "2026-07-10 12:02:00",
                gpu_memory_pct=25,
                gpu_temperature_c=63,
                inference_memory_alert_active=True,
                inference_degraded=True,
            ),
        ]
    )
    panel.show()
    qapp.processEvents()

    assert panel.point_count == 3
    assert "显存 25.0%" in panel._summary_label.text()
    assert "温度 63.0°C" in panel._summary_label.text()
    assert "保护 2" in panel._summary_label.text()
    assert "降级 1" in panel._summary_label.text()

    image = panel._canvas.grab().toImage()
    sampled_colors = {
        image.pixelColor(x, y).rgba()
        for x in range(0, image.width(), 8)
        for y in range(0, image.height(), 8)
    }
    assert len(sampled_colors) >= 4
