#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向后兼容层
"""
from .model_utils import get_model_manager
def create_model_health_checker(logger=None):
    return get_model_manager()
