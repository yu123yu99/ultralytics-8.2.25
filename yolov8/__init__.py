#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLOv8 工业级应用系统。"""

from yolov8.runtime_bootstrap import prime_torch_runtime

prime_torch_runtime()

# 版本信息
from yolov8.version import (  # noqa: E402
    __codename__,
    __release_date__,
    __version__,
    __version_info__,
    get_version,
    get_version_info,
)

__all__ = [
    "__version__",
    "__version_info__",
    "__release_date__",
    "__codename__",
    "get_version",
    "get_version_info",
]
