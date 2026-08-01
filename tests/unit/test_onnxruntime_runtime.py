from __future__ import annotations

import os
from pathlib import Path

from yolov8.utils.system import onnxruntime_runtime


def test_prepare_onnxruntime_cuda_dependencies_discovers_environment_libraries(
    tmp_path: Path,
    monkeypatch,
) -> None:
    purelib = tmp_path / "Lib" / "site-packages"
    nvidia_root = purelib / "nvidia"
    cudnn_bin = nvidia_root / "cudnn" / "bin"
    cublas_bin = nvidia_root / "cublas" / "bin"
    conda_bin = tmp_path / "Library" / "bin"
    configured_bin = tmp_path / "custom-cuda"
    for directory in (cudnn_bin, cublas_bin, conda_bin, configured_bin):
        directory.mkdir(parents=True)

    handles: list[str] = []
    monkeypatch.setattr(onnxruntime_runtime.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        onnxruntime_runtime.sysconfig,
        "get_path",
        lambda _name: str(purelib),
    )
    monkeypatch.setattr(
        onnxruntime_runtime.os,
        "add_dll_directory",
        lambda path: handles.append(path) or path,
    )
    monkeypatch.setenv("PATH", "existing-path")
    monkeypatch.setenv(
        onnxruntime_runtime.ORT_DLL_DIRS_ENV,
        str(configured_bin),
    )
    monkeypatch.setattr(onnxruntime_runtime, "_PREPARED_DIRECTORIES", None)
    monkeypatch.setattr(onnxruntime_runtime, "_DLL_DIRECTORY_HANDLES", [])

    first = onnxruntime_runtime.prepare_onnxruntime_cuda_dependencies()
    second = onnxruntime_runtime.prepare_onnxruntime_cuda_dependencies()

    expected = {
        str(configured_bin.resolve()),
        str(conda_bin.resolve()),
        str(cublas_bin.resolve()),
        str(cudnn_bin.resolve()),
    }
    assert set(first) == expected
    assert second == first
    assert set(handles) == expected
    path_entries = os.environ["PATH"].split(os.pathsep)
    assert all(path_entries.count(directory) == 1 for directory in expected)
