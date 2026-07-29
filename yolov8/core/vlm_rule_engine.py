# -*- coding: utf-8 -*-
"""Compatibility shim for relocated vlm_rule_engine module."""

from yolov8.apps.vlm_rule_engine import VLMEvalResult, VLMRule, VLMRuleEngine

__all__ = ["VLMRuleEngine", "VLMRule", "VLMEvalResult"]
