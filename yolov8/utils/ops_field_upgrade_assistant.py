"""Field delivery package upgrade checks."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.file import atomic_write
from yolov8.utils.model_artifacts import resolve_project_path
from yolov8.utils.ops_feature_hub_compat_common import (
    _get_project_root,
    _normalize_path_text,
    _now_text,
    _read_json,
)
from yolov8.utils.ops_feature_hub_records import DeploymentUpgradeCheck
from yolov8.utils.ops_field_upgrade_config import FieldUpgradeSettings

__all__ = ["run_field_upgrade_assistant"]


def _resolve_latest_field_delivery_package(root: Path) -> Path | None:
    package_root = root / "runs" / "deployment_packages"
    if not package_root.is_dir():
        return None
    directories = sorted(
        [
            item
            for item in package_root.iterdir()
            if item.is_dir() and not item.name.startswith(".")
        ],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return directories[0] if directories else None


def _resolve_manifest_sidecar(value: str, root: Path, package_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    package_dir = package_path if package_path.is_dir() else package_path.parent
    for candidate in (package_dir / path, root / path):
        if candidate.is_file():
            return candidate
    return package_dir / path


def _read_current_default_model(root: Path, current_model_path: str | Path | None) -> str:
    current_default_model = _normalize_path_text(current_model_path)
    if current_default_model:
        return current_default_model
    try:
        from yolov8.config.config_utils import GUIConfigManager

        return str(GUIConfigManager().get_model_path("") or "")
    except Exception:
        return ""


def run_field_upgrade_assistant(
    package_dir: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    current_model_path: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> DeploymentUpgradeCheck:
    root = _get_project_root(project_root)
    settings = FieldUpgradeSettings.from_config(root)
    package_path = Path(package_dir) if package_dir else _resolve_latest_field_delivery_package(root)
    if package_path is None:
        raise FileNotFoundError("尚未找到可用的现场交付包")
    if not package_path.is_absolute():
        package_path = root / package_path

    manifest_path = package_path if package_path.is_file() else package_path / "manifest.json"
    manifest = _read_json(manifest_path, {}) if manifest_path.is_file() else {}

    current_default_model = _read_current_default_model(root, current_model_path)
    issues: list[str] = []
    suggestions: list[str] = []
    config_diff: list[str] = []

    package_model = str(manifest.get("model", "") or "")
    package_config = str(manifest.get("config", "") or "")
    if not manifest_path.is_file():
        issues.append("交付包缺少 manifest.json，无法自动核对版本。")
    if package_model:
        resolved_package_model = _resolve_manifest_sidecar(package_model, root, package_path)
        if not resolved_package_model.is_file():
            issues.append("交付包中的模型文件不存在，请重新生成交付包。")
        elif current_default_model and Path(current_default_model).name != resolved_package_model.name:
            config_diff.append(
                f"交付包模型为 {resolved_package_model.name}，当前默认推理模型为 {Path(current_default_model).name}。"
            )
    else:
        issues.append("manifest 中缺少模型清单。")

    current_config = root / "config.yaml"
    if current_default_model:
        resolved_current_model = resolve_project_path(current_default_model, root)
        if not resolved_current_model.is_file():
            issues.append("当前默认推理模型不存在，请先同步模型库或回滚到稳定版本。")
    else:
        issues.append("当前项目尚未设置默认推理模型。")

    if package_config and current_config.is_file():
        resolved_package_config = _resolve_manifest_sidecar(package_config, root, package_path)
        if resolved_package_config.is_file():
            if resolved_package_config.read_text(encoding="utf-8", errors="ignore") != current_config.read_text(
                encoding="utf-8", errors="ignore"
            ):
                config_diff.append("交付包配置与当前 config.yaml 存在差异，建议先备份配置后再升级。")

    free_gb = shutil.disk_usage(root).free / (1024 ** 3)
    if free_gb < 2.0:
        issues.append(f"当前磁盘剩余仅 {free_gb:.1f} GB，建议先清理磁盘再升级。")
    else:
        suggestions.append(f"当前磁盘剩余 {free_gb:.1f} GB，可满足升级所需的基础空间。")

    try:
        import torch

        if torch.cuda.is_available():
            suggestions.append("已检测到 CUDA 环境，升级后可继续使用 GPU 推理。")
        else:
            issues.append("未检测到 CUDA 环境，升级后可能退回 CPU 推理。")
    except Exception:
        suggestions.append("当前环境无法读取 CUDA 状态，建议升级前在健康中心再执行一次实机自检。")

    if not issues:
        suggestions.append("升级检查通过，可继续执行交付包应用和现场复核。")

    resolved_report_dir = (
        Path(report_dir).expanduser()
        if report_dir is not None
        else settings.report_dir
    )
    if not resolved_report_dir.is_absolute():
        resolved_report_dir = root / resolved_report_dir
    resolved_report_dir = resolved_report_dir.resolve()
    resolved_report_dir.mkdir(parents=True, exist_ok=True)
    now_text = _now_text()
    timestamp = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:12]}"
    )
    report_path = resolved_report_dir / f"upgrade_assistant_{timestamp}.md"
    lines = [
        "# 现场部署升级助手报告",
        "",
        f"- 检查时间：{now_text}",
        f"- 交付包目录：{package_path}",
        f"- 当前默认模型：{current_default_model or '未设置'}",
        f"- 交付包模型：{package_model or '未登记'}",
        "",
        "## 风险项",
    ]
    lines.extend(f"- {item}" for item in issues) if issues else lines.append("- 未发现阻塞升级的风险项。")
    lines.extend(["", "## 配置差异"])
    lines.extend(f"- {item}" for item in config_diff) if config_diff else lines.append("- 未发现配置差异。")
    lines.extend(["", "## 建议"])
    lines.extend(f"- {item}" for item in suggestions) if suggestions else lines.append("- 暂无额外建议。")
    if not atomic_write(
        report_path,
        "\n".join(lines) + "\n",
        encoding="utf-8",
        filesystem_retry_settings=settings.retry,
    ):
        raise OSError(f"failed to publish field upgrade report: {report_path}")

    return DeploymentUpgradeCheck(
        check_id=f"upgrade_{timestamp}",
        checked_at=now_text,
        package_dir=str(package_path),
        manifest_path=str(manifest_path),
        package_model=package_model,
        current_default_model=current_default_model,
        issues=issues,
        suggestions=suggestions,
        config_diff=config_diff,
        is_ready=not issues,
        report_path=str(report_path),
    )
