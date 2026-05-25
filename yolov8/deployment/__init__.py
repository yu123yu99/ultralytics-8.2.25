"""
部署模块
包含边缘部署器、部署包、灰度发布、模型加密等功能
"""
# 2026-04-10 新增：灰度发布 / A-B 测试
from yolov8.deployment.canary_deployer import (
    CanaryDeployer,
    CanaryConfig,
    CanaryReport,
    CanaryDecision,
    CanaryStatus,
)
# 2026-04-10 新增：模型资产加密
from yolov8.deployment.model_encryption import (
    ModelEncryption,
    ModelEncryptionError,
    encrypt_model,
    load_encrypted_model,
)

__all__ = [
    "CanaryDeployer",
    "CanaryConfig",
    "CanaryReport",
    "CanaryDecision",
    "CanaryStatus",
    "ModelEncryption",
    "ModelEncryptionError",
    "encrypt_model",
    "load_encrypted_model",
]
