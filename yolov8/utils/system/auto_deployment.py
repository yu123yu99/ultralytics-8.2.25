#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动部署模块
提供完全自动化的边缘设备部署能力
"""

from typing import List
import logging
from typing import Dict, Optional, Any, Tuple
from pathlib import Path


class AutoDeployment:
    """
    自动部署器
    提供完全自动化的边缘设备部署
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化自动部署器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        # ✅ 新增：部署统计
        self._total_deployments = 0
        self._successful_deployments = 0
        self._failed_deployments = 0
        self._auto_detections = 0

    def deploy_to_edge_device(
        self,
        model_path: str,
        config_path: str = "config.yaml",
        auto_detect: bool = True,
        target_device: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        自动部署到边缘设备

        Args:
            model_path: 模型路径
            config_path: 配置文件路径
            auto_detect: 是否自动检测设备
            target_device: 目标设备类型（None则自动检测）

        Returns:
            (是否成功, 部署包路径)
        """
        self._total_deployments += 1

        try:
            from deployment.deployer import UnifiedEdgeDeployer

            # 如果指定了目标设备，使用手动配置
            if target_device:
                self.logger.info(f"使用指定的目标设备: {target_device}")
                auto_detect = False

            # 创建部署器（自动检测设备）
            deployer = UnifiedEdgeDeployer(config_path=config_path, auto_detect=auto_detect, validate_config=True)

            if auto_detect:
                self._auto_detections += 1

            # 创建部署包
            package_path = deployer.create_deployment_package()

            self._successful_deployments += 1
            self.logger.info(f"自动部署成功: {package_path}")

            return True, str(package_path)

        except Exception as e:
            self._failed_deployments += 1
            self.logger.error(f"自动部署失败: {e}")
            return False, str(e)

    def verify_deployment_package(self, package_path: str) -> Tuple[bool, List[str]]:
        """
        验证部署包完整性

        Args:
            package_path: 部署包路径

        Returns:
            (是否有效, 问题列表)
        """
        issues = []
        package = Path(package_path)

        if not package.exists():
            issues.append(f"部署包不存在: {package_path}")
            return False, issues

        # 检查必要文件
        required_files = ["model.onnx", "requirements.txt", "config.yaml", "scripts/run_deployment.py"]

        for file_path in required_files:
            full_path = package / file_path
            if not full_path.exists():
                issues.append(f"缺少必要文件: {file_path}")

        return len(issues) == 0, issues

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取部署统计信息

        Returns:
            统计字典
        """
        return {
            "total_deployments": self._total_deployments,
            "successful_deployments": self._successful_deployments,
            "failed_deployments": self._failed_deployments,
            "auto_detections": self._auto_detections,
            "success_rate": (
                self._successful_deployments / self._total_deployments if self._total_deployments > 0 else 0.0
            ),
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_deployments = 0
        self._successful_deployments = 0
        self._failed_deployments = 0
        self._auto_detections = 0
        self.logger.info("自动部署统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("自动部署器退出。")
        return False


def create_auto_deployment(logger: Optional[logging.Logger] = None) -> AutoDeployment:
    """
    创建自动部署器实例

    Args:
        logger: 日志记录器

    Returns:
        AutoDeployment实例
    """
    return AutoDeployment(logger)


# 移除了重复的 AutoDeployment 类定义及辅助函数
