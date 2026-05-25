"""Aggregated action mixin for the ops governance center page."""

from __future__ import annotations

from yolov8.gui.widgets.ops_governance_center_change_actions import OpsGovernanceChangeActionMixin
from yolov8.gui.widgets.ops_governance_center_recovery_actions import OpsGovernanceRecoveryActionMixin
from yolov8.gui.widgets.ops_governance_center_sync_actions import OpsGovernanceSyncActionMixin


class OpsGovernanceActionMixin(
    OpsGovernanceSyncActionMixin,
    OpsGovernanceRecoveryActionMixin,
    OpsGovernanceChangeActionMixin,
):
    """Compose governance center action groups behind the page-facing mixin."""


__all__ = ["OpsGovernanceActionMixin"]
