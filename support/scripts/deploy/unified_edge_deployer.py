"""
Compatibility shim for tests and legacy imports.

Some workflows/tests patch `unified_edge_deployer.UnifiedEdgeDeployer` as a top-level module.
The actual implementation lives in `yolov8.deployment.deployer`.
"""

from yolov8.deployment.deployer import UnifiedEdgeDeployer  # noqa: F401
