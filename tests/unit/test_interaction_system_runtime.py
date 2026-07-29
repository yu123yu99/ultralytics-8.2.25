from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from yolov8.vision.rendering.interaction_config import InteractionSettings
from yolov8.vision.rendering import interaction_config as config_module
from yolov8.vision.rendering import interaction_geometry as geometry
from yolov8.vision.rendering.interaction_system import (
    InfoLabel,
    InteractionManager,
    MeasurementTool,
    ObjectPicker,
    SelectableObject,
)


CONFIG_FILES = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def _config(**overrides):
    values = {
        "ray_epsilon": 1e-9,
        "ground_parallel_epsilon": 1e-6,
        "ground_plane_z": 0.0,
        "label_offset": [0.0, 0.0, 1.0],
        "max_measurements": 2,
    }
    values.update(overrides)
    return {"interaction_system": values}


def _settings(**overrides):
    return InteractionSettings.from_config(_config(**overrides))


def _object(object_id="a", position=None, size=1.0, **kwargs):
    return SelectableObject(
        object_id,
        np.asarray([0.0, 0.0, 5.0] if position is None else position),
        size,
        kwargs.pop("label", object_id),
        **kwargs,
    )


def test_configuration_is_synchronized_and_defaults_load():
    sections = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["interaction_system"]
        for path in CONFIG_FILES
    ]
    assert all(section == sections[0] for section in sections[1:])
    settings = InteractionSettings.from_config()
    assert settings.label_offset == (0.0, 0.0, 1.0)
    assert settings.max_measurements == 1000


class _KeywordGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, *, default):
        return self.values.get(key, default)


def test_configuration_supports_flat_and_keyword_sources():
    nested = _config()["interaction_system"]
    flat = {f"interaction_system.{key}": value for key, value in nested.items()}
    assert InteractionSettings.from_config(flat).max_measurements == 2
    assert InteractionSettings.from_config(_KeywordGetter(flat)).ray_epsilon == 1e-9


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("ray_epsilon", True, "positive finite"),
        ("ray_epsilon", "bad", "positive finite"),
        ("ray_epsilon", 0, "positive finite"),
        ("ray_epsilon", float("inf"), "positive finite"),
        ("ground_plane_z", True, "finite number"),
        ("ground_plane_z", "bad", "finite number"),
        ("ground_plane_z", float("nan"), "finite number"),
        ("max_measurements", 1.5, "positive integer"),
        ("label_offset", "bad", "three"),
        ("label_offset", [1, 2], "three"),
        ("label_offset", [1, 2, float("inf")], "finite number"),
    ],
)
def test_configuration_rejects_invalid_values(key, value, message):
    with pytest.raises(ValueError, match=message):
        InteractionSettings.from_config(_config(**{key: value}))


def test_configuration_rejects_missing_and_invalid_sources(monkeypatch):
    with pytest.raises(ValueError, match="Missing interaction"):
        InteractionSettings.from_config({})
    with pytest.raises(TypeError, match="provide get"):
        InteractionSettings.from_config(object())
    sentinel = object()
    monkeypatch.setattr("yolov8.utils.config.get_config_manager", lambda: sentinel)
    assert config_module._source(None) is sentinel
    assert config_module._source({}) == {}


def test_vector_ray_and_radius_validation():
    vector = geometry.vector3(np.asarray([1, 2, 3]), "point")
    assert vector.dtype == np.float64
    origin, direction = geometry.normalized_ray(
        np.zeros(3),
        np.asarray([0.0, 0.0, 2.0]),
        epsilon=1e-9,
    )
    assert np.array_equal(origin, np.zeros(3))
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    assert geometry.positive_radius(2) == 2.0


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        ([1, 2, 3], TypeError, "numpy"),
        (np.ones(2), ValueError, "shape"),
        (np.ones(3, dtype=bool), TypeError, "numeric"),
        (np.asarray([1, 2, np.nan]), ValueError, "finite"),
    ],
)
def test_vector_validation_rejects_invalid_values(value, error, message):
    with pytest.raises(error, match=message):
        geometry.vector3(value, "point")


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), ("bad", TypeError), (0, ValueError), (-1, ValueError), (float("nan"), ValueError)],
)
def test_radius_validation_rejects_invalid_values(value, error):
    with pytest.raises(error, match="sphere_radius"):
        geometry.positive_radius(value)


def test_ray_sphere_intersection_handles_nearest_inside_tangent_and_miss():
    origin = np.zeros(3)
    direction = np.asarray([0.0, 0.0, 1.0])
    center = np.asarray([0.0, 0.0, 5.0])
    assert geometry.ray_sphere_intersection(
        origin, direction, center, 1, epsilon=1e-9
    ) == pytest.approx(4.0)
    assert geometry.ray_sphere_intersection(
        center, direction, center, 1, epsilon=1e-9
    ) == pytest.approx(1.0)
    assert geometry.ray_sphere_intersection(
        origin,
        direction,
        np.asarray([1.0, 0.0, 5.0]),
        1,
        epsilon=1e-9,
    ) == pytest.approx(5.0)
    assert geometry.ray_sphere_intersection(
        origin,
        direction,
        np.asarray([3.0, 0.0, 5.0]),
        1,
        epsilon=1e-9,
    ) is None
    assert geometry.ray_sphere_intersection(
        origin,
        -direction,
        center,
        1,
        epsilon=1e-9,
    ) is None
    with pytest.raises(ValueError, match="too small"):
        geometry.normalized_ray(origin, np.zeros(3), epsilon=1e-9)


def test_ray_plane_intersection_handles_forward_parallel_and_behind():
    origin = np.asarray([1.0, 2.0, 5.0])
    down = np.asarray([0.0, 0.0, -2.0])
    assert np.allclose(
        geometry.ray_plane_intersection(
            origin,
            down,
            plane_z=0,
            direction_epsilon=1e-9,
            parallel_epsilon=1e-6,
        ),
        [1, 2, 0],
    )
    assert geometry.ray_plane_intersection(
        origin,
        np.asarray([1.0, 0.0, 0.0]),
        plane_z=0,
        direction_epsilon=1e-9,
        parallel_epsilon=1e-6,
    ) is None
    assert geometry.ray_plane_intersection(
        origin,
        np.asarray([0.0, 0.0, 1.0]),
        plane_z=0,
        direction_epsilon=1e-9,
        parallel_epsilon=1e-6,
    ) is None


def test_matrix_and_viewport_validation():
    assert geometry.matrix4(np.eye(4), "matrix").shape == (4, 4)
    assert geometry.viewport4((1, 2, 100, 50)) == (1.0, 2.0, 100.0, 50.0)
    for value, error in (
        ([1], TypeError),
        (np.eye(3), ValueError),
        (np.ones((4, 4), dtype=bool), TypeError),
        (np.full((4, 4), np.nan), ValueError),
    ):
        with pytest.raises(error):
            geometry.matrix4(value, "matrix")
    for value, error in (
        ((1, 2, 3), ValueError),
        ((1, 2, True, 4), TypeError),
        ((1, 2, "bad", 4), TypeError),
        ((1, 2, float("nan"), 4), ValueError),
        ((1, 2, 0, 4), ValueError),
    ):
        with pytest.raises(error):
            geometry.viewport4(value)


def test_selectable_object_validates_and_copies_mutable_inputs():
    position = np.asarray([1.0, 2.0, 3.0])
    metadata = {"kind": "target"}
    obj = SelectableObject(" id ", position, 2, "label", metadata, True)
    position[:] = 0
    metadata["kind"] = "changed"
    assert obj.object_id == "id"
    assert obj.position.tolist() == [1, 2, 3]
    assert obj.metadata == {"kind": "target"}
    assert obj.selected is True
    assert _object("none", metadata=None).metadata == {}


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"object_id": ""}, ValueError, "object_id"),
        ({"label": 1}, TypeError, "label"),
        ({"metadata": []}, TypeError, "metadata"),
        ({"selected": 1}, TypeError, "selected"),
    ],
)
def test_selectable_object_rejects_invalid_fields(kwargs, error, message):
    values = dict(
        object_id="x",
        position=np.zeros(3),
        size=1,
        label="x",
    )
    values.update(kwargs)
    with pytest.raises(error, match=message):
        SelectableObject(**values)


def test_picker_selects_nearest_inside_and_manages_selection():
    picker = ObjectPicker(_settings())
    far = _object("far", [0, 0, 8])
    near = _object("near", [0, 0, 4])
    picker.add_object(far)
    picker.add_object(near)
    assert picker.pick_object(np.zeros(3), np.asarray([0, 0, 2])) == "near"
    assert picker._ray_sphere_intersection(
        near.position,
        np.asarray([0, 0, 1]),
        near.position,
        near.size,
    ) == pytest.approx(1)
    assert picker.select_object("near") is True
    assert picker.select_object("far", multi_select=True) is True
    assert [obj.object_id for obj in picker.get_selected_objects()] == ["near", "far"]
    assert picker.deselect_object("near") is True
    assert picker.deselect_object("near") is False
    picker.clear_selection()
    assert picker.get_selected_objects() == []
    assert picker.select_object("missing") is False
    assert picker.remove_object("far") is True
    assert picker.remove_object("far") is False


def test_picker_replacement_preserves_selection_and_validates_types():
    picker = ObjectPicker(_settings())
    picker.add_object(_object("a", selected=True))
    replacement = _object("a")
    picker.add_object(replacement)
    assert replacement.selected is True
    assert picker.selected_objects == ["a"]
    picker.add_object(_object("b"))
    assert picker.select_object("b") is True
    assert replacement.selected is False
    assert picker.select_object("b", multi_select=True) is True
    assert picker.selected_objects == ["b"]
    assert picker.remove_object("b") is True
    picker.selected_objects.append("ghost")
    assert picker.select_object("a") is True
    picker.selected_objects.append("ghost")
    assert picker.deselect_object("ghost") is True
    picker.selected_objects.append("ghost")
    picker.clear_selection()
    assert picker.get_selected_objects() == []
    with pytest.raises(TypeError, match="SelectableObject"):
        picker.add_object(object())
    with pytest.raises(TypeError, match="multi_select"):
        picker.select_object("a", 1)


def test_info_label_projects_visible_points_and_rejects_hidden_positions():
    label = InfoLabel("x", np.zeros(3), "text", settings=_settings())
    assert label.get_screen_position(np.eye(4), np.eye(4), (0, 0, 100, 80)) == (50, 40)
    label.visible = False
    assert label.get_screen_position(np.eye(4), np.eye(4), (0, 0, 100, 80)) is None
    behind = InfoLabel(
        "x",
        np.zeros(3),
        "text",
        offset=np.zeros(3),
        settings=_settings(),
    )
    projection = np.eye(4)
    projection[3, 3] = -1
    assert behind.get_screen_position(np.eye(4), projection, (0, 0, 100, 80)) is None
    outside = InfoLabel(
        "x",
        np.asarray([2.0, 0, 0]),
        "text",
        offset=np.zeros(3),
        settings=_settings(),
    )
    assert outside.get_screen_position(np.eye(4), np.eye(4), (0, 0, 100, 80)) is None


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"object_id": ""}, ValueError, "object_id"),
        ({"text": 1}, TypeError, "text"),
        ({"visible": 1}, TypeError, "visible"),
        ({"offset": np.ones(2)}, ValueError, "offset"),
    ],
)
def test_info_label_rejects_invalid_fields(kwargs, error, message):
    values = dict(
        object_id="x",
        position=np.zeros(3),
        text="x",
        settings=_settings(),
    )
    values.update(kwargs)
    with pytest.raises(error, match=message):
        InfoLabel(**values)


def test_measurement_tool_bounds_history_and_returns_defensive_copies():
    tool = MeasurementTool(_settings(max_measurements=2))
    assert tool.update_measurement(np.ones(3)) is None
    assert tool.finish_measurement() is None
    for start in (0.0, 1.0, 2.0):
        tool.start_measurement(np.asarray([start, 0, 0]))
        assert tool.update_measurement(np.asarray([start + 3, 4, 0])) == 5
        completed = tool.finish_measurement()
        assert completed["distance"] == 5
    result = tool.get_all_measurements()
    assert len(result) == 2
    result[0]["start"][:] = 99
    assert tool.get_all_measurements()[0]["start"][0] == 1
    tool.start_measurement(np.zeros(3))
    assert tool.get_all_measurements()[-1]["end"] is None
    tool.cancel_measurement()
    tool.start_measurement(np.zeros(3))
    tool.clear_measurements()
    assert tool.get_all_measurements() == []


def test_interaction_manager_select_measure_modes_stats_and_lifecycle():
    manager = InteractionManager(_config())
    obj = _object("a", [0, 0, 5])
    label = InfoLabel("a", obj.position, "a", settings=manager.settings)
    manager.add_object(obj)
    manager.add_label(label)
    assert manager.handle_click(np.zeros(3), np.asarray([0, 0, 1])) == "a"
    assert manager.handle_click(np.zeros(3), np.asarray([1, 0, 0])) is None
    manager.set_mode("measure")
    assert manager.handle_click(
        np.asarray([0.0, 0.0, 5.0]),
        np.asarray([0.0, 0.0, -1.0]),
    ) is None
    assert manager.measurement_tool.current_measurement is not None
    manager.handle_click(
        np.asarray([3.0, 4.0, 5.0]),
        np.asarray([0.0, 0.0, -1.0]),
    )
    assert manager.measurement_tool.measurements[0]["distance"] == 5
    manager.handle_click(
        np.asarray([0.0, 0.0, 5.0]),
        np.asarray([1.0, 0.0, 0.0]),
    )
    manager.set_mode("none")
    assert manager.handle_click(np.zeros(3), np.asarray([0, 0, 1])) is None
    stats = manager.get_statistics()
    assert stats["selection_count"] == 1
    assert stats["measurement_count"] == 1
    assert stats["miss_count"] == 2
    assert manager.get_selected_objects() == []
    manager.clear_selection()
    assert manager.remove_object("a") is True
    assert "a" not in manager.labels
    manager.reset_statistics()
    assert manager.get_statistics()["interaction_count"] == 0
    manager.close()
    manager.close()
    assert manager.get_statistics()["closed"] is True
    with pytest.raises(RuntimeError, match="closed"):
        manager.add_object(obj)
    with pytest.raises(RuntimeError, match="closed"):
        manager.reset_statistics()
    with pytest.raises(RuntimeError, match="closed"):
        manager.__enter__()


def test_interaction_manager_validation_and_context():
    manager = InteractionManager(_config())
    with pytest.raises(ValueError, match="mode"):
        manager.set_mode("bad")
    with pytest.raises(TypeError, match="InfoLabel"):
        manager.add_label(object())
    with pytest.raises(TypeError, match="multi_select"):
        manager.handle_click(np.zeros(3), np.ones(3), 1)
    assert manager.handle_click(
        np.zeros(3),
        np.asarray([1.0, 0.0, 0.0]),
        multi_select=True,
    ) is None
    assert manager.remove_label("missing") is False
    manager.set_mode("measure")
    manager.measurement_tool.start_measurement(np.zeros(3))
    manager.set_mode("select")
    assert manager.measurement_tool.current_measurement is None
    manager.set_mode("measure")
    manager.measurement_tool.start_measurement(np.zeros(3))
    manager.measurement_tool.finish_measurement = lambda: None
    manager.handle_click(
        np.asarray([0.0, 0.0, 5.0]),
        np.asarray([0.0, 0.0, -1.0]),
    )
    manager.close()

    with InteractionManager(_config()) as entered:
        assert entered.get_statistics()["closed"] is False
    assert entered.get_statistics()["closed"] is True
