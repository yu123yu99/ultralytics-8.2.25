#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
命令模块包
提供所有命令的统一接口
"""

from .base import BaseCommand
from .train import TrainCommand
from .predict import PredictCommand
from .video import VideoCommand
from .webcam import WebcamCommand
from .deploy import DeployCommand

__all__ = [
    'BaseCommand',
    'TrainCommand',
    'PredictCommand',
    'VideoCommand',
    'WebcamCommand',
    'DeployCommand',
]
