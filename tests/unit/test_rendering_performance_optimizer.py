from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from yolov8.vision.rendering import performance_optimizer as public_module
from yolov8.vision.rendering.performance_optimizer import (
    BatchRenderer,
    InstancedRenderer,
    LODLevel,
    LODSystem,
    MeshData,
    OpenGLBackend,
    PerformanceOptimizer,
    VBOManager,
)
from yolov8.vision.rendering import rendering_buffers as buffer_module
from yolov8.vision.rendering import rendering_data as data_module


class _FakeGL:
    def __init__(self, ids=(1, 2, 3, 4)):
        self.ids = iter(ids)
        self.calls = []
        self.fail_on = None

    def _call(self, name, *args):
        self.calls.append((name, args))
        if self.fail_on == name:
            raise RuntimeError(name)

    def gen_buffers(self, count):
        self._call("gen_buffers", count)
        return next(self.ids)

    def bind_buffer(self, *args):
        self._call("bind_buffer", *args)

    def buffer_data(self, *args):
        self._call("buffer_data", *args)

    def delete_buffers(self, *args):
        self._call("delete_buffers", *args)

    def gen_vertex_arrays(self, count):
        self._call("gen_vertex_arrays", count)
        return next(self.ids)

    def bind_vertex_array(self, *args):
        self._call("bind_vertex_array", *args)

    def delete_vertex_arrays(self, *args):
        self._call("delete_vertex_arrays", *args)

    def backend(self, *, available=True):
        return OpenGLBackend(
            available=available,
            array_buffer=10,
            static_draw=20,
            gen_buffers=self.gen_buffers,
            bind_buffer=self.bind_buffer,
            buffer_data=self.buffer_data,
            delete_buffers=self.delete_buffers,
            gen_vertex_arrays=self.gen_vertex_arrays,
            bind_vertex_array=self.bind_vertex_array,
            delete_vertex_arrays=self.delete_vertex_arrays,
        )


def _mesh(
    offset=0.0,
    *,
    normals=True,
    colors=True,
    indices=True,
) -> MeshData:
    vertices = np.asarray(
        [
            [offset, 0.0, 0.0],
            [offset + 1.0, 0.0, 0.0],
            [offset, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return MeshData(
        vertices=vertices,
        normals=np.ones((3, 3), dtype=np.float32) if normals else None,
        colors=np.ones((3, 4), dtype=np.float32) if colors else None,
        indices=np.asarray([0, 1, 2], dtype=np.int32) if indices else None,
    )


def test_public_module_exports_legacy_names():
    assert public_module.OpenGL_available is buffer_module.OPENGL_AVAILABLE
    assert public_module.GL_ARRAY_BUFFER == buffer_module.GL_ARRAY_BUFFER
    assert public_module.GL_STATIC_DRAW == buffer_module.GL_STATIC_DRAW


def test_mesh_data_normalizes_copies_and_freezes_arrays():
    vertices = np.arange(18, dtype=np.float64).reshape(3, 6)[:, ::2]
    normals = np.ones((3, 3), dtype=np.float32)
    colors = np.ones((3, 4), dtype=np.float32)
    indices = np.asarray([[0, 1, 2]], dtype=np.int32)
    mesh = MeshData(vertices, normals, colors, indices)
    vertices[:] = -1
    assert mesh.vertices.flags.c_contiguous
    assert mesh.vertices[0, 0] == 0
    assert mesh.indices.dtype == np.int64
    assert mesh.indices.shape == (3,)
    with pytest.raises(ValueError):
        mesh.vertices[0, 0] = 1


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"vertices": []}, TypeError, "numpy"),
        ({"vertices": np.empty((0, 3))}, ValueError, "N > 0"),
        ({"vertices": np.ones((2, 2))}, ValueError, "shape"),
        ({"vertices": np.ones((2, 3), dtype=bool)}, TypeError, "numeric"),
        ({"vertices": np.full((2, 3), np.nan)}, ValueError, "finite"),
        (
            {
                "vertices": np.ones((2, 3)),
                "normals": np.ones((1, 3)),
            },
            ValueError,
            "row count",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "colors": np.ones((2, 2)),
            },
            ValueError,
            "shape",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": [0, 1],
            },
            TypeError,
            "numpy",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": np.asarray([]),
            },
            ValueError,
            "non-empty",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": np.zeros((1, 1, 1), dtype=np.int64),
            },
            ValueError,
            "one- or two",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": np.asarray([0.0, 1.0]),
            },
            TypeError,
            "integers",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": np.asarray([0, 2]),
            },
            ValueError,
            "existing vertices",
        ),
        (
            {
                "vertices": np.ones((2, 3)),
                "indices": np.asarray([-1, 0]),
            },
            ValueError,
            "existing vertices",
        ),
    ],
)
def test_mesh_data_rejects_invalid_contracts(kwargs, error, message):
    with pytest.raises(error, match=message):
        MeshData(**kwargs)


def test_lod_level_and_system_are_sorted_without_mutating_input():
    near = LODLevel(10, _mesh(), 3)
    far = LODLevel(30, _mesh(2), 3)
    levels = [far, near]
    system = LODSystem()
    system.add_lod_object("vehicle", levels)
    assert levels == [far, near]
    assert system.get_lod_level("vehicle", 0) is near
    assert system.get_lod_level("vehicle", 20) is far
    assert system.get_lod_level("vehicle", 100) is far
    assert system.get_lod_level("missing", 1) is None
    assert system.calculate_distance(
        np.asarray([3.0, 4.0]),
        np.asarray([0.0, 0.0]),
    ) == 5.0
    system.clear("vehicle")
    assert system.get_lod_level("vehicle", 1) is None
    system.add_lod_object("vehicle", [near])
    system.clear()
    assert system.lod_objects == {}


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        (("", [_mesh()]), ValueError, "object_name"),
        (("x", "bad"), TypeError, "sequence"),
        (("x", []), ValueError, "must not be empty"),
        (("x", [object()]), TypeError, "LODLevel"),
    ],
)
def test_lod_system_rejects_invalid_collections(args, error, message):
    system = LODSystem()
    with pytest.raises(error, match=message):
        system.add_lod_object(*args)


def test_lod_system_rejects_duplicate_distance_and_bad_positions():
    mesh = _mesh()
    level_a = LODLevel(10, mesh, 3)
    level_b = LODLevel(10, mesh, 3)
    system = LODSystem()
    with pytest.raises(ValueError, match="unique"):
        system.add_lod_object("x", [level_a, level_b])
    with pytest.raises(ValueError, match="matching"):
        system.calculate_distance(np.ones(2), np.ones(3))
    with pytest.raises(TypeError, match="numpy"):
        system.calculate_distance([1, 2], np.ones(2))


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        ((True, _mesh(), 3), TypeError, "distance"),
        ((-1, _mesh(), 3), ValueError, "distance"),
        ((float("nan"), _mesh(), 3), ValueError, "distance"),
        (("bad", _mesh(), 3), TypeError, "distance"),
        ((1, object(), 3), TypeError, "mesh_data"),
        ((1, _mesh(), True), TypeError, "vertex_count"),
        ((1, _mesh(), 0), ValueError, "positive"),
        ((1, _mesh(), 2), ValueError, "must match"),
    ],
)
def test_lod_level_rejects_invalid_values(args, error, message):
    with pytest.raises(error, match=message):
        LODLevel(*args)


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (np.ones((2, 2)), ValueError, "one-dimensional"),
        (np.asarray([], dtype=float), ValueError, "non-empty"),
        (np.asarray([True]), TypeError, "numeric"),
        (np.asarray([np.nan]), ValueError, "finite"),
    ],
)
def test_lod_position_validation(value, error, message):
    with pytest.raises(error, match=message):
        data_module._position(value, "position")


def test_instanced_renderer_validates_and_returns_defensive_copies():
    renderer = InstancedRenderer()
    transform = np.eye(4, dtype=np.float64)
    renderer.add_instance("mesh", transform)
    transform[:] = 0
    returned = renderer.get_instance_transforms("mesh")
    assert returned.shape == (1, 4, 4)
    assert returned.dtype == np.float32
    assert returned[0, 0, 0] == 1
    returned[:] = 5
    assert renderer.get_instance_transforms("mesh")[0, 0, 0] == 1
    assert renderer.get_instance_count("mesh") == 1
    assert renderer.get_instance_count("missing") == 0
    assert renderer.get_instance_transforms("missing").shape == (0, 4, 4)
    renderer.clear_instances("mesh")
    assert renderer.get_instance_count("mesh") == 0
    renderer.add_instance("mesh", np.eye(4))
    renderer.clear_instances()
    assert renderer.instance_data == {}


@pytest.mark.parametrize(
    ("name", "transform", "error", "message"),
    [
        ("", np.eye(4), ValueError, "mesh_name"),
        ("x", [[1]], TypeError, "numpy"),
        ("x", np.eye(3), ValueError, "shape"),
        ("x", np.ones((4, 4), dtype=bool), TypeError, "numeric"),
        ("x", np.full((4, 4), np.nan), ValueError, "finite"),
    ],
)
def test_instanced_renderer_rejects_invalid_values(name, transform, error, message):
    with pytest.raises(error, match=message):
        InstancedRenderer().add_instance(name, transform)


def test_batch_renderer_merges_attributes_and_offsets_indices():
    renderer = BatchRenderer()
    first, second = _mesh(), _mesh(5)
    renderer.add_to_batch("metal", first)
    renderer.add_to_batch("metal", second)
    merged = renderer.merge_batch("metal")
    assert merged.vertices.shape == (6, 3)
    assert merged.normals.shape == (6, 3)
    assert merged.colors.shape == (6, 4)
    assert merged.indices.tolist() == [0, 1, 2, 3, 4, 5]
    assert renderer.get_batch_size("metal") == 2
    renderer.clear_batch("metal")
    assert renderer.merge_batch("metal") is None
    renderer.add_to_batch("plain", _mesh(normals=False, colors=False, indices=False))
    plain = renderer.merge_batch("plain")
    assert plain.normals is None
    assert plain.colors is None
    assert plain.indices is None
    renderer.clear_batch()
    assert renderer.batches == {}


@pytest.mark.parametrize(
    ("meshes", "message"),
    [
        ((_mesh(), _mesh(normals=False)), "normals"),
        ((_mesh(), _mesh(colors=False)), "colors"),
        ((_mesh(), _mesh(indices=False)), "indices"),
    ],
)
def test_batch_renderer_rejects_inconsistent_optional_attributes(meshes, message):
    renderer = BatchRenderer()
    for mesh in meshes:
        renderer.add_to_batch("x", mesh)
    with pytest.raises(ValueError, match=message):
        renderer.merge_batch("x")


def test_batch_renderer_rejects_invalid_name_and_mesh():
    renderer = BatchRenderer()
    with pytest.raises(ValueError, match="material_name"):
        renderer.add_to_batch("", _mesh())
    with pytest.raises(TypeError, match="MeshData"):
        renderer.add_to_batch("x", object())
    with pytest.raises(ValueError, match="material_name"):
        renderer.merge_batch("")


def test_unavailable_vbo_manager_is_a_clean_noop():
    fake = _FakeGL()
    manager = VBOManager(fake.backend(available=False))
    assert manager.create_vbo("mesh", np.ones(3, dtype=np.float32)) == 0
    assert manager.create_vao("mesh") == 0
    assert manager.bind_vao("mesh") is False
    assert manager.unbind_vao() is False
    manager.vbos["stale"] = 1
    manager.vaos["stale"] = 2
    assert manager.delete_vbo("stale") is True
    assert manager.delete_vao("stale") is True
    assert manager.delete_vbo("missing") is False
    assert manager.delete_vao("missing") is False
    manager.vbos["stale"] = 1
    manager.vaos["stale"] = 2
    manager.cleanup()
    assert manager.vbos == {}
    assert manager.vaos == {}
    assert fake.calls == []


def test_vbo_manager_creates_replaces_binds_and_deletes_resources():
    fake = _FakeGL(ids=(11, 12, 21, 22))
    manager = VBOManager(fake.backend())
    source = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    assert manager.create_vbo(" mesh ", source) == 11
    assert manager.create_vbo("mesh", source, usage=99) == 12
    assert ("delete_buffers", (1, [11])) in fake.calls
    assert manager.create_vao("vao") == 21
    assert manager.create_vao("vao") == 22
    assert ("delete_vertex_arrays", (1, [21])) in fake.calls
    assert manager.bind_vao("vao") is True
    assert manager.bind_vao("missing") is False
    assert manager.unbind_vao() is True
    assert manager.delete_vbo("mesh") is True
    assert manager.delete_vao("vao") is True
    assert manager.vbos == {}
    assert manager.vaos == {}
    buffer_calls = [call for call in fake.calls if call[0] == "buffer_data"]
    assert buffer_calls[0][1][1] == source.nbytes
    assert buffer_calls[0][1][2].flags.c_contiguous
    assert buffer_calls[0][1][3] == 20
    assert buffer_calls[1][1][3] == 99


@pytest.mark.parametrize(
    ("name", "data", "error", "message"),
    [
        ("", np.ones(1), ValueError, "non-empty"),
        ("x", [1], TypeError, "numpy"),
        ("x", np.asarray([]), ValueError, "empty"),
        ("x", np.ones(2, dtype=bool), TypeError, "numeric"),
        ("x", np.asarray([np.nan]), ValueError, "finite"),
    ],
)
def test_vbo_manager_rejects_invalid_input(name, data, error, message):
    with pytest.raises(error, match=message):
        VBOManager(_FakeGL().backend()).create_vbo(name, data)


@pytest.mark.parametrize("generated", [0, -1, [1, 2], "bad"])
def test_vbo_manager_rejects_invalid_generated_ids(generated):
    fake = _FakeGL()
    backend = replace(fake.backend(), gen_buffers=lambda _count: generated)
    with pytest.raises(RuntimeError, match="invalid buffer"):
        VBOManager(backend).create_vbo("x", np.ones(1))


def test_vbo_manager_handles_backend_failures_and_incomplete_contract():
    fake = _FakeGL(ids=(4, 5, 6))
    incomplete = replace(fake.backend(), delete_buffers=None)
    with pytest.raises(RuntimeError, match="incomplete"):
        VBOManager(incomplete).create_vbo("x", np.ones(1))

    fake.fail_on = "buffer_data"
    with pytest.raises(RuntimeError, match="create VBO"):
        VBOManager(fake.backend()).create_vbo("x", np.ones(1))
    assert ("delete_buffers", (1, [4])) in fake.calls
    assert ("bind_buffer", (10, 0)) in fake.calls

    fake.fail_on = "gen_vertex_arrays"
    with pytest.raises(RuntimeError, match="create VAO"):
        VBOManager(fake.backend()).create_vao("x")

    fake.fail_on = "bind_buffer"
    with pytest.raises(RuntimeError, match="create VBO"):
        VBOManager(fake.backend()).create_vbo("x", np.ones(1))

    unbind = _FakeGL(ids=(8,))
    bind_count = 0

    def fail_second_bind(*args):
        nonlocal bind_count
        bind_count += 1
        if bind_count == 2:
            raise RuntimeError("unbind")
        unbind._call("bind_buffer", *args)

    unbind_backend = replace(unbind.backend(), bind_buffer=fail_second_bind)
    with pytest.raises(RuntimeError, match="create VBO"):
        VBOManager(unbind_backend).create_vbo("x", np.ones(1))
    assert ("delete_buffers", (1, [8])) in unbind.calls

    rollback = _FakeGL(ids=(9,))
    rollback.fail_on = "delete_buffers"
    backend = replace(
        rollback.backend(),
        buffer_data=lambda *_args: (_ for _ in ()).throw(RuntimeError("upload")),
    )
    with pytest.raises(RuntimeError, match="roll back"):
        VBOManager(backend).create_vbo("x", np.ones(1))


@pytest.mark.parametrize(
    ("operation", "failure", "message"),
    [
        ("bind", "bind_vertex_array", "bind VAO"),
        ("unbind", "bind_vertex_array", "unbind VAO"),
        ("delete_vbo", "delete_buffers", "delete VBO"),
        ("delete_vao", "delete_vertex_arrays", "delete VAO"),
    ],
)
def test_vbo_manager_wraps_operation_failures(operation, failure, message):
    fake = _FakeGL(ids=(1, 2))
    manager = VBOManager(fake.backend())
    manager.vbos["vbo"] = 1
    manager.vaos["vao"] = 2
    fake.fail_on = failure
    with pytest.raises(RuntimeError, match=message):
        if operation == "bind":
            manager.bind_vao("vao")
        elif operation == "unbind":
            manager.unbind_vao()
        elif operation == "delete_vbo":
            manager.delete_vbo("vbo")
        else:
            manager.delete_vao("vao")


def test_vbo_cleanup_attempts_all_resources_and_clears_state():
    fake = _FakeGL()
    manager = VBOManager(fake.backend())
    manager.vbos.update({"a": 1, "b": 2})
    manager.vaos["c"] = 3
    fake.fail_on = "delete_buffers"
    with pytest.raises(RuntimeError, match="2 OpenGL resources"):
        manager.cleanup()
    assert manager.vbos == {}
    assert manager.vaos == {}
    assert ("delete_vertex_arrays", (1, [3])) in fake.calls

    clean = _FakeGL()
    clean_manager = VBOManager(clean.backend())
    clean_manager.vbos["a"] = 1
    clean_manager.vaos["b"] = 2
    clean_manager.cleanup()
    assert clean_manager.vbos == {}
    assert clean_manager.vaos == {}

    vao_failure = _FakeGL()
    vao_manager = VBOManager(vao_failure.backend())
    vao_manager.vaos["a"] = 1
    vao_failure.fail_on = "delete_vertex_arrays"
    with pytest.raises(RuntimeError, match="1 OpenGL resources"):
        vao_manager.cleanup()


def test_performance_optimizer_records_resets_and_cleans_components():
    optimizer = PerformanceOptimizer(_FakeGL().backend(available=False))
    mesh = _mesh()
    optimizer.record_draw(3, instance_count=2, draw_calls=1)
    optimizer.record_batch(mesh, instance_count=4, draw_calls=2)
    stats = optimizer.get_stats()
    assert stats == {
        "draw_calls": 3,
        "vertices_rendered": 18,
        "instances_rendered": 6,
        "closed": False,
    }
    stats["draw_calls"] = 99
    assert optimizer.get_stats()["draw_calls"] == 3
    optimizer.instanced_renderer.add_instance("x", np.eye(4))
    optimizer.batch_renderer.add_to_batch("x", mesh)
    optimizer.lod_system.add_lod_object("x", [LODLevel(1, mesh, 3)])
    optimizer.cleanup()
    assert optimizer.instanced_renderer.instance_data == {}
    assert optimizer.batch_renderer.batches == {}
    assert optimizer.lod_system.lod_objects == {}
    optimizer.reset_stats()
    assert optimizer.get_stats()["draw_calls"] == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"vertex_count": True}, TypeError),
        ({"vertex_count": 1.5}, TypeError),
        ({"vertex_count": -1}, ValueError),
        ({"vertex_count": 1, "instance_count": -1}, ValueError),
        ({"vertex_count": 1, "draw_calls": -1}, ValueError),
    ],
)
def test_performance_optimizer_rejects_invalid_statistics(kwargs, error):
    optimizer = PerformanceOptimizer(_FakeGL().backend(available=False))
    with pytest.raises(error, match="non-negative integer"):
        optimizer.record_draw(**kwargs)
    with pytest.raises(TypeError, match="MeshData"):
        optimizer.record_batch(object())


def test_performance_optimizer_context_close_and_cleanup_failure():
    fake = _FakeGL()
    optimizer = PerformanceOptimizer(fake.backend())
    optimizer.vbo_manager.vbos["x"] = 1
    fake.fail_on = "delete_buffers"
    with pytest.raises(RuntimeError, match="cleanup failed"):
        optimizer.close()
    assert optimizer.get_stats()["closed"] is True
    optimizer.close()
    with pytest.raises(RuntimeError, match="closed"):
        optimizer.record_draw(1)
    with pytest.raises(RuntimeError, match="closed"):
        optimizer.reset_stats()
    with pytest.raises(RuntimeError, match="closed"):
        optimizer.__enter__()

    clean = PerformanceOptimizer(_FakeGL().backend(available=False))
    with clean as entered:
        assert entered is clean
    assert clean.get_stats()["closed"] is True


def test_default_backend_shape_matches_availability():
    backend = OpenGLBackend.default()
    assert backend.available is buffer_module.OPENGL_AVAILABLE
    if backend.available:
        assert callable(backend.gen_buffers)
    else:
        assert backend.gen_buffers is None


def test_opengl_module_loader_and_symbol_fallback(monkeypatch):
    sentinel = SimpleNamespace(answer=42)
    monkeypatch.setattr(buffer_module.importlib, "import_module", lambda _name: sentinel)
    assert buffer_module._load_opengl_module() is sentinel
    assert buffer_module._module_symbol(sentinel, "answer", 0) == 42
    monkeypatch.setattr(
        buffer_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    assert buffer_module._load_opengl_module() is None
    assert buffer_module._module_symbol(None, "answer", 0) == 0
