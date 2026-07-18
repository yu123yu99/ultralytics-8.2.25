"""Compatibility facade for the validated model A/B testing implementation."""

from yolov8.utils.ai.ab_testing_offline import ModelABTesting
from yolov8.utils.ai.ab_testing_runtime import ModelABTester, create_ab_tester
from yolov8.utils.ai.ab_testing_types import (
    ABTestConfig,
    ABTestResult,
    ModelVariant,
    TestMetrics,
    TestStatus,
)


__all__ = [
    "ABTestConfig",
    "ABTestResult",
    "ModelABTester",
    "ModelABTesting",
    "ModelVariant",
    "TestMetrics",
    "TestStatus",
    "create_ab_tester",
]
