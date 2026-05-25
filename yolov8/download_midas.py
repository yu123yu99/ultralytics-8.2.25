#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download and initialize the MiDaS depth model on explicit execution."""

from __future__ import annotations

import logging
import sys
import traceback


class _MidasConfig:
    def get(self, key, default=None):
        if key == "vision.depth.model":
            return "midas"
        if key == "vision.depth.device":
            return "cpu"
        return default


def main() -> int:
    sys.path.append(".")
    try:
        from yolov8.vision.depth_learning.depth_estimator import DepthEstimator

        logging.basicConfig(level=logging.INFO)
        print("Starting MiDaS model download...")
        depth_estimator = DepthEstimator(_MidasConfig())
        depth_estimator.load()
        print("Done")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
