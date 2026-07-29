from importlib import import_module
from pathlib import Path

import pytest


IMPLEMENTATION_EXPORTS = {
    "yolov8.utils.ops_policy_delivery_conflicts": (
        "_detect_ops_policy_conflicts_impl",
    ),
    "yolov8.utils.ops_policy_delivery_digest_schedule": (
        "_save_ops_policy_digest_schedule_impl",
        "_list_ops_policy_digest_schedules_impl",
        "_run_due_ops_policy_digest_schedules_impl",
    ),
    "yolov8.utils.ops_policy_delivery_drills": (
        "_run_ops_policy_inspection_drill_impl",
        "_list_ops_policy_inspection_drills_impl",
    ),
    "yolov8.utils.ops_policy_delivery_leaderboard": (
        "_build_ops_policy_effect_leaderboard_impl",
    ),
    "yolov8.utils.ops_policy_delivery_wizard": (
        "_run_field_delivery_wizard_impl",
        "_list_field_delivery_wizard_reports_impl",
    ),
}


@pytest.mark.parametrize(("module_name", "expected_exports"), IMPLEMENTATION_EXPORTS.items())
def test_policy_delivery_implementation_has_explicit_import_contract(
    module_name,
    expected_exports,
):
    module = import_module(module_name)

    assert tuple(module.__all__) == expected_exports
    assert all(callable(getattr(module, name)) for name in expected_exports)
    source = Path(module.__file__).read_text(encoding="utf-8")
    assert " import *" not in source


def test_policy_delivery_common_exports_are_stable_and_resolvable():
    common = import_module("yolov8.utils.ops_policy_delivery_common")

    assert "annotations" not in common.__all__
    assert "OpsPolicyExecutionRecord" in common.__all__
    assert len(common.__all__) == len(set(common.__all__))
    assert all(hasattr(common, name) for name in common.__all__)


def test_policy_delivery_execution_record_uses_authoritative_type():
    common = import_module("yolov8.utils.ops_policy_delivery_common")
    records = import_module("yolov8.utils.ops_feature_hub_records_policy")

    assert common.OpsPolicyExecutionRecord is records.OpsPolicyExecutionRecord
