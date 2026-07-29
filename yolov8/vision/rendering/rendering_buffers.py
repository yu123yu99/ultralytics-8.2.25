"""Thread-safe OpenGL buffer and vertex-array lifecycle management."""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

def _load_opengl_module() -> Any:
    try:
        return importlib.import_module("OpenGL.GL")
    except ImportError:
        return None


def _module_symbol(module: Any, name: str, default: Any) -> Any:
    return default if module is None else getattr(module, name)


_OPENGL_MODULE = _load_opengl_module()
OPENGL_AVAILABLE = _OPENGL_MODULE is not None
GL_ARRAY_BUFFER = _module_symbol(_OPENGL_MODULE, "GL_ARRAY_BUFFER", 0)
GL_STATIC_DRAW = _module_symbol(_OPENGL_MODULE, "GL_STATIC_DRAW", 0)
glBindBuffer = _module_symbol(_OPENGL_MODULE, "glBindBuffer", None)
glBindVertexArray = _module_symbol(_OPENGL_MODULE, "glBindVertexArray", None)
glBufferData = _module_symbol(_OPENGL_MODULE, "glBufferData", None)
glDeleteBuffers = _module_symbol(_OPENGL_MODULE, "glDeleteBuffers", None)
glDeleteVertexArrays = _module_symbol(
    _OPENGL_MODULE,
    "glDeleteVertexArrays",
    None,
)
glGenBuffers = _module_symbol(_OPENGL_MODULE, "glGenBuffers", None)
glGenVertexArrays = _module_symbol(_OPENGL_MODULE, "glGenVertexArrays", None)


@dataclass(frozen=True, slots=True)
class OpenGLBackend:
    available: bool
    array_buffer: int
    static_draw: int
    gen_buffers: Optional[Callable[[int], Any]]
    bind_buffer: Optional[Callable[..., Any]]
    buffer_data: Optional[Callable[..., Any]]
    delete_buffers: Optional[Callable[..., Any]]
    gen_vertex_arrays: Optional[Callable[[int], Any]]
    bind_vertex_array: Optional[Callable[..., Any]]
    delete_vertex_arrays: Optional[Callable[..., Any]]

    @classmethod
    def default(cls) -> "OpenGLBackend":
        return cls(
            available=OPENGL_AVAILABLE,
            array_buffer=GL_ARRAY_BUFFER,
            static_draw=GL_STATIC_DRAW,
            gen_buffers=glGenBuffers,
            bind_buffer=glBindBuffer,
            buffer_data=glBufferData,
            delete_buffers=glDeleteBuffers,
            gen_vertex_arrays=glGenVertexArrays,
            bind_vertex_array=glBindVertexArray,
            delete_vertex_arrays=glDeleteVertexArrays,
        )


class VBOManager:
    """Own named OpenGL buffers and vertex arrays without leaking replacements."""

    def __init__(self, backend: Optional[OpenGLBackend] = None) -> None:
        self._backend = backend if backend is not None else OpenGLBackend.default()
        self._lock = threading.RLock()
        self.vbos: dict[str, int] = {}
        self.vaos: dict[str, int] = {}

    def create_vbo(
        self,
        name: str,
        data: np.ndarray,
        usage: Optional[int] = None,
    ) -> int:
        normalized_name = _resource_name(name)
        normalized_data = _buffer_data(data)
        with self._lock:
            if not self._backend.available:
                return 0
            backend = self._required_backend()
            buffer_id = _resource_id(backend.gen_buffers(1), "buffer")
            upload_error: Optional[Exception] = None
            try:
                backend.bind_buffer(backend.array_buffer, buffer_id)
                backend.buffer_data(
                    backend.array_buffer,
                    normalized_data.nbytes,
                    normalized_data,
                    backend.static_draw if usage is None else usage,
                )
            except Exception as exc:
                upload_error = exc
            try:
                backend.bind_buffer(backend.array_buffer, 0)
            except Exception as exc:
                if upload_error is None:
                    upload_error = exc
            if upload_error is not None:
                rollback_error: Optional[Exception] = None
                try:
                    self._delete_buffer_id(buffer_id)
                except Exception as exc:
                    rollback_error = exc
                if rollback_error is not None:
                    raise RuntimeError(
                        f"Failed to create VBO '{normalized_name}' and roll back buffer {buffer_id}"
                    ) from upload_error
                raise RuntimeError(
                    f"Failed to create VBO '{normalized_name}'"
                ) from upload_error
            previous = self.vbos.get(normalized_name)
            self.vbos[normalized_name] = buffer_id
            if previous is not None and previous != buffer_id:
                self._delete_buffer_id(previous)
            return buffer_id

    def create_vao(self, name: str) -> int:
        normalized_name = _resource_name(name)
        with self._lock:
            if not self._backend.available:
                return 0
            backend = self._required_backend()
            try:
                array_id = _resource_id(backend.gen_vertex_arrays(1), "vertex array")
            except Exception as exc:
                raise RuntimeError(f"Failed to create VAO '{normalized_name}'") from exc
            previous = self.vaos.get(normalized_name)
            self.vaos[normalized_name] = array_id
            if previous is not None and previous != array_id:
                self._delete_vertex_array_id(previous)
            return array_id

    def bind_vao(self, name: str) -> bool:
        normalized_name = _resource_name(name)
        with self._lock:
            array_id = self.vaos.get(normalized_name)
            if not self._backend.available or array_id is None:
                return False
            try:
                self._required_backend().bind_vertex_array(array_id)
            except Exception as exc:
                raise RuntimeError(f"Failed to bind VAO '{normalized_name}'") from exc
            return True

    def unbind_vao(self) -> bool:
        with self._lock:
            if not self._backend.available:
                return False
            try:
                self._required_backend().bind_vertex_array(0)
            except Exception as exc:
                raise RuntimeError("Failed to unbind VAO") from exc
            return True

    def delete_vbo(self, name: str) -> bool:
        normalized_name = _resource_name(name)
        with self._lock:
            buffer_id = self.vbos.pop(normalized_name, None)
            if buffer_id is None:
                return False
            if self._backend.available:
                self._delete_buffer_id(buffer_id)
            return True

    def delete_vao(self, name: str) -> bool:
        normalized_name = _resource_name(name)
        with self._lock:
            array_id = self.vaos.pop(normalized_name, None)
            if array_id is None:
                return False
            if self._backend.available:
                self._delete_vertex_array_id(array_id)
            return True

    def cleanup(self) -> None:
        with self._lock:
            buffer_ids = tuple(self.vbos.values())
            array_ids = tuple(self.vaos.values())
            self.vbos.clear()
            self.vaos.clear()
            if not self._backend.available:
                return
            errors: list[Exception] = []
            for buffer_id in buffer_ids:
                try:
                    self._delete_buffer_id(buffer_id)
                except Exception as exc:
                    errors.append(exc)
            for array_id in array_ids:
                try:
                    self._delete_vertex_array_id(array_id)
                except Exception as exc:
                    errors.append(exc)
            if not errors:
                return
            raise RuntimeError(
                f"Failed to release {len(errors)} OpenGL resources"
            ) from errors[0]

    def _required_backend(self) -> OpenGLBackend:
        backend = self._backend
        required = (
            backend.gen_buffers,
            backend.bind_buffer,
            backend.buffer_data,
            backend.delete_buffers,
            backend.gen_vertex_arrays,
            backend.bind_vertex_array,
            backend.delete_vertex_arrays,
        )
        if not backend.available or any(function is None for function in required):
            raise RuntimeError("OpenGL backend is incomplete")
        return backend

    def _delete_buffer_id(self, buffer_id: int) -> None:
        try:
            self._required_backend().delete_buffers(1, [buffer_id])
        except Exception as exc:
            raise RuntimeError(f"Failed to delete VBO {buffer_id}") from exc

    def _delete_vertex_array_id(self, array_id: int) -> None:
        try:
            self._required_backend().delete_vertex_arrays(1, [array_id])
        except Exception as exc:
            raise RuntimeError(f"Failed to delete VAO {array_id}") from exc


def _resource_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("OpenGL resource name must be a non-empty string")
    return value.strip()


def _buffer_data(value: Any) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError("VBO data must be a numpy array")
    if value.size == 0:
        raise ValueError("VBO data must not be empty")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError("VBO data must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError("VBO data must contain only finite values")
    return np.ascontiguousarray(value)


def _resource_id(value: Any, kind: str) -> int:
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise RuntimeError(f"OpenGL returned an invalid {kind} id")
    try:
        resource_id = int(array[0])
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"OpenGL returned an invalid {kind} id") from exc
    if resource_id <= 0:
        raise RuntimeError(f"OpenGL returned an invalid {kind} id")
    return resource_id


__all__ = [
    "GL_ARRAY_BUFFER",
    "GL_STATIC_DRAW",
    "OPENGL_AVAILABLE",
    "OpenGLBackend",
    "VBOManager",
]
