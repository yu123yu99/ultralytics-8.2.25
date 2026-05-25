"""Camera policy presentation helpers."""

from __future__ import annotations

from pathlib import Path

from yolov8.utils.ops_feature_hub_records import CameraInferencePolicy

__all__ = ["build_camera_policy_summary"]


def build_camera_policy_summary(policy: CameraInferencePolicy | None) -> str:
    if policy is None:
        return "未配置摄像头级推理策略，将使用全局默认模型与阈值。"
    model_name = Path(policy.model_path).name if policy.model_path else "默认模型"
    return (
        f"{policy.camera_label or policy.camera_id} | 模型 {model_name} | "
        f"置信度 {policy.confidence:.2f} | ROI {policy.roi or '全画面'} | "
        f"告警规则 {policy.alert_rule or '沿用全局规则'}"
    )
