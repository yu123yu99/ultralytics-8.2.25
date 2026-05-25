#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download common YOLO weights into the configured model directory."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ultralytics import YOLO

from yolov8.utils.config import get_config_manager


DEFAULT_MODEL_DIR = "yolov8/weights"
DOWNLOAD_CONFIG = {
    "versions": ["yolov8", "yolov10", "yolo11", "yolo12", "yolo26"],
    "sizes": ["n", "s", "m", "l", "x"],
    "tasks": [""],
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _configured_model_dir() -> Path:
    env_value = os.environ.get("YOLO_MODEL_DOWNLOAD_DIR")
    if env_value:
        raw_path = Path(env_value)
    else:
        config = get_config_manager()
        raw_path = Path(
            config.get("model.download_dir")
            or config.get("paths.models")
            or config.get("model.dir")
            or DEFAULT_MODEL_DIR
        )
    return raw_path if raw_path.is_absolute() else _project_root() / raw_path


@contextmanager
def _pushd(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def download_models(target_dir: str | Path | None = None) -> tuple[int, int]:
    """Download or verify configured model weights.

    Returns:
        A ``(success_count, fail_count)`` tuple for scripts and smoke checks.
    """
    model_dir = Path(target_dir).expanduser() if target_dir is not None else _configured_model_dir()
    if not model_dir.is_absolute():
        model_dir = _project_root() / model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"模型下载目录：{model_dir}")

    success_count = 0
    fail_count = 0
    with _pushd(model_dir):
        for version in DOWNLOAD_CONFIG["versions"]:
            for size in DOWNLOAD_CONFIG["sizes"]:
                for task in DOWNLOAD_CONFIG["tasks"]:
                    model_name = f"{version}{size}{task}.pt"
                    print(f"\n正在检查 {model_name} ...")
                    try:
                        model = YOLO(model_name)
                        del model
                        print(f"完成：{model_name}")
                        success_count += 1
                    except Exception as exc:
                        print(f"失败：{model_name}，原因：{exc}")
                        fail_count += 1

    print("-" * 50)
    print(f"全部完成：成功 {success_count}，失败 {fail_count}")
    print(f"模型文件目录：{model_dir}")
    return success_count, fail_count


if __name__ == "__main__":
    download_models()
