#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
部署前验证工具
在模型部署前进行全面的验证检查
无需联网
"""

import logging
import os
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import json


@dataclass
class ValidationCheck:
    """验证检查项"""

    name: str
    status: str  # 'pass', 'fail', 'warning'
    message: str
    severity: str = "medium"  # 'critical', 'high', 'medium', 'low'


@dataclass
class DeploymentValidationResult:
    """部署验证结果"""

    model_path: str
    checks: List[ValidationCheck]
    overall_status: str  # 'ready', 'not_ready', 'warning'
    critical_issues: List[str]
    warnings: List[str]
    recommendations: List[str]


class DeploymentValidator:
    """
    部署前验证器
    检查模型是否准备好部署
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化验证器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

    @staticmethod
    def _not_ready_result(model_path: Any, message: str) -> DeploymentValidationResult:
        check = ValidationCheck(
            name="模型文件存在性",
            status="fail",
            message=message,
            severity="critical",
        )
        return DeploymentValidationResult(
            model_path=str(model_path),
            checks=[check],
            overall_status="not_ready",
            critical_issues=[message],
            warnings=[],
            recommendations=[],
        )

    def validate_for_deployment(
        self, model_path: str, target_platform: str = "auto", config: Optional[Dict[str, Any]] = None
    ) -> DeploymentValidationResult:
        """
        验证模型是否准备好部署

        Args:
            model_path: 模型文件路径
            target_platform: 目标平台 ('auto', 'cpu', 'gpu', 'edge', 'mobile')
            config: 部署配置（可选）

        Returns:
            验证结果
        """
        try:
            if isinstance(model_path, os.PathLike):
                model_path = os.fspath(model_path)
            if not isinstance(model_path, str) or not model_path.strip():
                raise ValueError("model_path must be a non-empty path")
            model_file = Path(model_path)
        except (TypeError, ValueError) as exc:
            return self._not_ready_result(
                model_path,
                f"模型路径无效: {exc}",
            )
        checks = []

        # 1. 检查模型文件是否存在
        if not model_file.exists():
            checks.append(
                ValidationCheck(
                    name="模型文件存在性", status="fail", message=f"模型文件不存在: {model_path}", severity="critical"
                )
            )
            return DeploymentValidationResult(
                model_path=model_path,
                checks=checks,
                overall_status="not_ready",
                critical_issues=[f"模型文件不存在: {model_path}"],
                warnings=[],
                recommendations=[],
            )
        else:
            checks.append(
                ValidationCheck(name="模型文件存在性", status="pass", message="模型文件存在", severity="critical")
            )

        # 2. 检查模型文件大小
        model_size_mb = model_file.stat().st_size / (1024 * 1024)
        if model_size_mb < 0.1:
            checks.append(
                ValidationCheck(
                    name="模型文件大小",
                    status="warning",
                    message=f"模型文件过小 ({model_size_mb:.2f}MB)，可能已损坏",
                    severity="high",
                )
            )
        elif model_size_mb > 1000:
            checks.append(
                ValidationCheck(
                    name="模型文件大小",
                    status="warning",
                    message=f"模型文件较大 ({model_size_mb:.2f}MB)，可能影响部署性能",
                    severity="medium",
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    name="模型文件大小",
                    status="pass",
                    message=f"模型文件大小正常 ({model_size_mb:.2f}MB)",
                    severity="medium",
                )
            )

        # 3. 检查模型格式
        model_ext = model_file.suffix.lower()
        # ✅ 性能优化：使用set替代list
        if model_ext not in {".pt", ".pth", ".onnx", ".engine", ".tflite"}:
            checks.append(
                ValidationCheck(
                    name="模型格式",
                    status="warning",
                    message=f"模型格式 {model_ext} 可能不是标准格式",
                    severity="medium",
                )
            )
        else:
            checks.append(
                ValidationCheck(name="模型格式", status="pass", message=f"模型格式: {model_ext}", severity="medium")
            )

        # 4. 尝试加载模型
        try:
            from ultralytics import YOLO

            model = YOLO(str(model_file))
            checks.append(
                ValidationCheck(name="模型可加载性", status="pass", message="模型可以成功加载", severity="critical")
            )

            # 5. 检查模型结构
            if hasattr(model, "model"):
                num_params = sum(p.numel() for p in model.model.parameters())
                checks.append(
                    ValidationCheck(
                        name="模型参数数量", status="pass", message=f"模型参数数量: {num_params:,}", severity="low"
                    )
                )

        except Exception as e:
            checks.append(
                ValidationCheck(name="模型可加载性", status="fail", message=f"模型加载失败: {e}", severity="critical")
            )

        # 6. 检查目标平台兼容性
        if target_platform != "auto":
            platform_check = self._check_platform_compatibility(model_path, target_platform)
            checks.append(platform_check)

        # 7. 检查配置文件
        if config:
            config_check = self._check_deployment_config(config)
            checks.extend(config_check)

        # 汇总结果
        critical_issues = [c.message for c in checks if c.status == "fail" and c.severity == "critical"]
        warnings = [c.message for c in checks if c.status in ["fail", "warning"] and c.severity != "critical"]

        # 确定总体状态
        if critical_issues:
            overall_status = "not_ready"
        elif warnings:
            overall_status = "warning"
        else:
            overall_status = "ready"

        # 生成建议
        recommendations = self._generate_recommendations(checks, target_platform)

        return DeploymentValidationResult(
            model_path=model_path,
            checks=checks,
            overall_status=overall_status,
            critical_issues=critical_issues,
            warnings=warnings,
            recommendations=recommendations,
        )

    def _check_platform_compatibility(self, model_path: str, target_platform: str) -> ValidationCheck:
        """检查平台兼容性"""
        model_ext = Path(model_path).suffix.lower()

        platform_formats = {
            "cpu": [".pt", ".pth", ".onnx"],
            "gpu": [".pt", ".pth", ".onnx", ".engine"],
            "edge": [".onnx", ".tflite", ".engine"],
            "mobile": [".tflite", ".onnx"],
        }

        if target_platform in platform_formats:
            if model_ext in platform_formats[target_platform]:
                return ValidationCheck(
                    name="平台兼容性",
                    status="pass",
                    message=f"模型格式 {model_ext} 兼容目标平台 {target_platform}",
                    severity="high",
                )
            else:
                return ValidationCheck(
                    name="平台兼容性",
                    status="warning",
                    message=f"模型格式 {model_ext} 可能不兼容目标平台 {target_platform}，建议转换为 {platform_formats[target_platform][0]}",
                    severity="high",
                )

        return ValidationCheck(name="平台兼容性", status="pass", message="平台兼容性检查跳过", severity="low")

    def _check_deployment_config(self, config: Dict[str, Any]) -> List[ValidationCheck]:
        """检查部署配置"""
        checks = []

        # 检查必要的配置项
        required_keys = ["model_path", "device"]
        for key in required_keys:
            if key not in config:
                checks.append(
                    ValidationCheck(
                        name=f"配置项: {key}", status="warning", message=f"缺少配置项: {key}", severity="medium"
                    )
                )

        return checks

    def _generate_recommendations(self, checks: List[ValidationCheck], target_platform: str) -> List[str]:
        """生成部署建议"""
        recommendations = []

        # 检查失败项
        failed_checks = [c for c in checks if c.status == "fail"]
        if failed_checks:
            recommendations.append("修复所有失败的检查项后再部署")

        # 平台特定建议
        if target_platform == "edge":
            recommendations.append("边缘设备部署建议使用量化模型以减小体积")
            recommendations.append("考虑使用TensorRT或ONNX Runtime优化推理速度")

        if target_platform == "mobile":
            recommendations.append("移动设备部署建议转换为TFLite格式")
            recommendations.append("使用INT8量化以减小模型大小")

        # 性能建议
        large_model_checks = [c for c in checks if "文件较大" in c.message]
        if large_model_checks:
            recommendations.append("考虑使用模型压缩技术减小模型大小")

        return recommendations

    def generate_validation_report(self, result: DeploymentValidationResult, output_path: Optional[str] = None) -> str:
        """生成验证报告"""
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("部署前验证报告")
        report_lines.append("=" * 60)
        report_lines.append("")

        status_icon = {"ready": "✅", "warning": "⚠️", "not_ready": "❌"}.get(result.overall_status, "❓")

        report_lines.append(f"总体状态: {status_icon} {result.overall_status.upper()}")
        report_lines.append(f"模型路径: {result.model_path}")
        report_lines.append("")

        report_lines.append("验证检查项:")
        for check in result.checks:
            status_icon = {"pass": "✅", "warning": "⚠️", "fail": "❌"}.get(check.status, "❓")

            report_lines.append(f"  {status_icon} [{check.severity.upper()}] {check.name}: {check.message}")
        report_lines.append("")

        if result.critical_issues:
            report_lines.append("关键问题:")
            for issue in result.critical_issues:
                report_lines.append(f"  ❌ {issue}")
            report_lines.append("")

        if result.warnings:
            report_lines.append("警告:")
            for warning in result.warnings:
                report_lines.append(f"  ⚠️  {warning}")
            report_lines.append("")

        if result.recommendations:
            report_lines.append("建议:")
            for rec in result.recommendations:
                report_lines.append(f"  💡 {rec}")
            report_lines.append("")

        report_text = "\n".join(report_lines)

        if output_path:
            try:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(report_text)
                self.logger.info(f"验证报告已保存: {output_path}")
            except Exception as exc:
                self.logger.error(
                    "Validation report write failed: %s",
                    exc,
                    exc_info=True,
                )

        return report_text


def create_deployment_validator(logger: Optional[logging.Logger] = None) -> DeploymentValidator:
    """
    创建部署验证器

    Args:
        logger: 日志记录器

    Returns:
        验证器实例
    """
    return DeploymentValidator(logger)
