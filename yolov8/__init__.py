#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 宸ヤ笟绾у簲鐢ㄧ郴缁?
"""

from yolov8.utils.common.runtime_bootstrap import prime_torch_runtime

prime_torch_runtime()

# 瀵煎叆鐗堟湰淇℃伅
from yolov8.version import (
    __version__,
    __version_info__,
    __release_date__,
    __codename__,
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
