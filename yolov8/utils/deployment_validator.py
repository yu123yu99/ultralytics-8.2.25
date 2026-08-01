#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
部署前验证工具
在模型部署前进行全面的验证检查
无需联网
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.deployment_validation_config import (
    load_deployment_preflight_config,
)


_SUPPORTED_FILE_FORMATS = frozenset(
    {".pt", ".pth", ".onnx", ".engine", ".tflite"}
)
_PLATFORM_FORMATS: dict[str, frozenset[str]] = {
    "cpu": frozenset({".pt", ".pth", ".onnx", ".openvino"}),
    "gpu": frozenset({".pt", ".pth", ".onnx", ".engine"}),
    "edge": frozenset({".onnx", ".tflite", ".engine", ".openvino"}),
    "mobile": frozenset({".tflite", ".onnx"}),
}
_PREFERRED_PLATFORM_FORMAT: dict[str, str] = {
    "cpu": ".onnx",
    "gpu": ".engine",
    "edge": ".onnx",
    "mobile": ".tflite",
}
_REQUIRED_DEPLOYMENT_CONFIG_KEYS = ("model_path", "device")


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

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        config_manager: Any = None,
        *,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ):
        """
        初始化验证器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.config_manager = config_manager
        self._runtime_factory = runtime_factory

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
        self,
        model_path: str,
        target_platform: str = "auto",
        config: Optional[Dict[str, Any]] = None,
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
        checks: list[ValidationCheck] = []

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
                ValidationCheck(
                    name="模型文件存在性",
                    status="pass",
                    message="模型文件存在",
                    severity="critical",
                )
            )

        # 2. 检查模型文件大小
        try:
            validation_config = load_deployment_preflight_config(
                self.config_manager
            )
            model_size_mb, model_ext = self._inspect_artifact(model_file)
        except (OSError, ValueError) as exc:
            message = f"模型产物不可用: {exc}"
            checks.append(
                ValidationCheck(
                    name="模型产物可访问性",
                    status="fail",
                    message=message,
                    severity="critical",
                )
            )
            return DeploymentValidationResult(
                model_path=model_path,
                checks=checks,
                overall_status="not_ready",
                critical_issues=[message],
                warnings=[],
                recommendations=["修复模型产物后再部署"],
            )

        if model_size_mb < validation_config.min_model_size_mb:
            checks.append(
                ValidationCheck(
                    name="模型文件大小",
                    status="warning",
                    message=f"模型文件过小 ({model_size_mb:.2f}MB)，可能已损坏",
                    severity="high",
                )
            )
        elif model_size_mb > validation_config.max_model_size_mb:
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
        if model_ext not in _SUPPORTED_FILE_FORMATS | {".openvino"}:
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
                ValidationCheck(
                    name="模型格式",
                    status="pass",
                    message=f"模型格式: {model_ext}",
                    severity="medium",
                )
            )

        # 4. 尝试加载模型
        model = None
        try:
            model = load_raw_inference_runtime(
                str(model_file),
                self.config_manager,
                runtime_factory=self._runtime_factory,
            )
            checks.append(
                ValidationCheck(
                    name="模型可加载性",
                    status="pass",
                    message="模型可以成功加载",
                    severity="critical",
                )
            )
        except Exception as exc:
            checks.append(
                ValidationCheck(
                    name="模型可加载性",
                    status="fail",
                    message=f"模型加载失败: {exc}",
                    severity="critical",
                )
            )
        else:
            # 5. 检查模型结构。导出后端不一定公开 PyTorch parameters。
            model_impl = getattr(model, "model", None)
            parameters = getattr(model_impl, "parameters", None)
            if not callable(parameters):
                model_impl = getattr(model_impl, "model", None)
                parameters = getattr(model_impl, "parameters", None)
            if callable(parameters):
                try:
                    num_params = sum(parameter.numel() for parameter in parameters())
                except Exception as exc:
                    checks.append(
                        ValidationCheck(
                            name="模型参数数量",
                            status="warning",
                            message=f"无法读取模型参数数量: {exc}",
                            severity="low",
                        )
                    )
                else:
                    checks.append(
                        ValidationCheck(
                            name="模型参数数量",
                            status="pass",
                            message=f"模型参数数量: {num_params:,}",
                            severity="low",
                        )
                    )
        finally:
            close = getattr(model, "close", None) or getattr(
                model,
                "release",
                None,
            )
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    self.logger.warning("模型验证运行时释放失败: %s", exc)

        normalized_platform = (
            target_platform.strip().lower()
            if isinstance(target_platform, str)
            else ""
        )
        # 6. 检查目标平台兼容性
        if normalized_platform != "auto":
            platform_check = self._check_platform_compatibility(
                model_ext,
                normalized_platform,
            )
            checks.append(platform_check)

        # 7. 检查配置文件
        if config is not None:
            config_checks = self._check_deployment_config(config)
            checks.extend(config_checks)

        # 汇总结果
        critical_issues = [
            check.message
            for check in checks
            if check.status == "fail" and check.severity == "critical"
        ]
        warnings = [
            check.message
            for check in checks
            if check.status in {"fail", "warning"}
            and check.severity != "critical"
        ]

        # 确定总体状态
        if critical_issues:
            overall_status = "not_ready"
        elif warnings:
            overall_status = "warning"
        else:
            overall_status = "ready"

        # 生成建议
        recommendations = self._generate_recommendations(
            checks,
            normalized_platform,
        )

        return DeploymentValidationResult(
            model_path=model_path,
            checks=checks,
            overall_status=overall_status,
            critical_issues=critical_issues,
            warnings=warnings,
            recommendations=recommendations,
        )

    @staticmethod
    def _inspect_artifact(model_path: Path) -> tuple[float, str]:
        if model_path.is_symlink():
            raise ValueError(f"模型产物不能是符号链接: {model_path}")
        if model_path.is_file():
            size = model_path.stat().st_size
            return size / (1024 * 1024), model_path.suffix.lower()
        if not model_path.is_dir():
            raise ValueError(f"路径不是常规文件或目录: {model_path}")

        files: list[Path] = []
        total_size = 0
        for child in model_path.rglob("*"):
            if child.is_symlink():
                raise ValueError(f"模型目录包含符号链接: {child}")
            if child.is_dir():
                continue
            if not child.is_file():
                raise ValueError(f"模型目录包含特殊文件: {child}")
            files.append(child)
            total_size += child.stat().st_size
        if not files:
            raise ValueError(f"模型目录为空: {model_path}")

        xml_files = [child for child in files if child.suffix.lower() == ".xml"]
        has_openvino_pair = any(
            xml_file.with_suffix(".bin").is_file()
            and xml_file.with_suffix(".bin").stat().st_size > 0
            for xml_file in xml_files
        )
        artifact_format = ".openvino" if has_openvino_pair else ".directory"
        return total_size / (1024 * 1024), artifact_format

    def _check_platform_compatibility(
        self,
        model_format: str,
        target_platform: str,
    ) -> ValidationCheck:
        """检查平台兼容性"""
        if target_platform not in _PLATFORM_FORMATS:
            displayed = target_platform or "<empty>"
            return ValidationCheck(
                name="平台兼容性",
                status="warning",
                message=f"未知目标平台: {displayed}",
                severity="high",
            )

        if model_format in _PLATFORM_FORMATS[target_platform]:
            return ValidationCheck(
                name="平台兼容性",
                status="pass",
                message=f"模型格式 {model_format} 兼容目标平台 {target_platform}",
                severity="high",
            )
        return ValidationCheck(
            name="平台兼容性",
            status="warning",
            message=(
                f"模型格式 {model_format} 可能不兼容目标平台 "
                f"{target_platform}，建议转换为 "
                f"{_PREFERRED_PLATFORM_FORMAT[target_platform]}"
            ),
            severity="high",
        )

    def _check_deployment_config(self, config: Any) -> List[ValidationCheck]:
        """检查部署配置"""
        if not isinstance(config, Mapping):
            return [
                ValidationCheck(
                    name="部署配置",
                    status="warning",
                    message="部署配置必须是键值映射",
                    severity="high",
                )
            ]

        checks: list[ValidationCheck] = []
        for key in _REQUIRED_DEPLOYMENT_CONFIG_KEYS:
            if key not in config:
                checks.append(
                    ValidationCheck(
                        name=f"配置项: {key}",
                        status="warning",
                        message=f"缺少配置项: {key}",
                        severity="medium",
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

        status_icon = {
            "ready": "[READY]",
            "warning": "[WARNING]",
            "not_ready": "[NOT READY]",
        }.get(result.overall_status, "[UNKNOWN]")

        report_lines.append(f"总体状态: {status_icon} {result.overall_status.upper()}")
        report_lines.append(f"模型路径: {result.model_path}")
        report_lines.append("")

        report_lines.append("验证检查项:")
        for check in result.checks:
            status_icon = {
                "pass": "[PASS]",
                "warning": "[WARNING]",
                "fail": "[FAIL]",
            }.get(check.status, "[UNKNOWN]")

            report_lines.append(f"  {status_icon} [{check.severity.upper()}] {check.name}: {check.message}")
        report_lines.append("")

        if result.critical_issues:
            report_lines.append("关键问题:")
            for issue in result.critical_issues:
                report_lines.append(f"  [FAIL] {issue}")
            report_lines.append("")

        if result.warnings:
            report_lines.append("警告:")
            for warning in result.warnings:
                report_lines.append(f"  [WARNING] {warning}")
            report_lines.append("")

        if result.recommendations:
            report_lines.append("建议:")
            for rec in result.recommendations:
                report_lines.append(f"  [RECOMMENDATION] {rec}")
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
