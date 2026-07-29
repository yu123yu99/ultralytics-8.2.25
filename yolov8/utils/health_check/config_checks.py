#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Config path and config consistency checks."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.common.runtime_paths import (
    get_package_root,
    is_source_checkout,
    resolve_runtime_path,
)
from yolov8.utils.health_check.check_models import (
    CONFIG_PATH_ENTRIES,
    OPTIONAL_CONFIG_PATH_KEYS,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    ConfigPathIssue,
    HealthCheckResult,
    get_project_root,
)
from yolov8.utils.inference_config import get_inference_model_path

def find_missing_config_paths(
    project_root: Path | None = None,
    include_ignored: bool = False,
) -> list[ConfigPathIssue]:
    """返回 config.yaml 中当前不存在的模型/数据路径。"""
    root = (project_root or get_project_root()).resolve()
    try:
        cfg, _sources = _load_effective_health_config(root)
    except (OSError, ValueError):
        return []

    ignored = set(_get_nested(cfg, "project_health.ignored_config_paths") or [])
    issues: list[ConfigPathIssue] = []
    seen_keys: set[str] = set()

    for label, dotted_key in CONFIG_PATH_ENTRIES:
        if dotted_key in seen_keys:
            continue
        seen_keys.add(dotted_key)
        if dotted_key in ignored and not include_ignored:
            continue

        raw_path = _get_nested(cfg, dotted_key)
        if raw_path in (None, "", "null"):
            continue

        resolved = _resolve_config_path(root, str(raw_path))
        if not resolved.exists():
            issues.append(
                ConfigPathIssue(
                    label=label,
                    dotted_key=dotted_key,
                    raw_path=str(raw_path),
                    resolved_path=resolved,
                )
            )

    return issues

def repair_config_path(
    dotted_key: str,
    new_path: str | Path,
    project_root: Path | None = None,
 ) -> str:
    """将用户选择的新路径写回 config.yaml，并返回保存到配置中的值。"""
    root = (project_root or get_project_root()).resolve()
    cfg_path = root / "config.yaml"
    cfg = _load_yaml_file(cfg_path) if cfg_path.exists() else {}
    stored_path = _to_config_path(root, Path(new_path))

    _set_nested(cfg, dotted_key, stored_path)
    ignored = list(_get_nested(cfg, "project_health.ignored_config_paths") or [])
    if dotted_key in ignored:
        ignored = [key for key in ignored if key != dotted_key]
        _set_nested(cfg, "project_health.ignored_config_paths", ignored)

    _save_yaml_file(cfg_path, cfg)
    return stored_path

def ignore_config_path_issue(
    dotted_key: str,
    project_root: Path | None = None,
) -> list[str]:
    """将某个缺失路径项加入健康检查忽略列表。"""
    root = (project_root or get_project_root()).resolve()
    cfg_path = root / "config.yaml"
    cfg = _load_yaml_file(cfg_path) if cfg_path.exists() else {}
    ignored = list(_get_nested(cfg, "project_health.ignored_config_paths") or [])
    if dotted_key not in ignored:
        ignored.append(dotted_key)
    _set_nested(cfg, "project_health.ignored_config_paths", ignored)
    _save_yaml_file(cfg_path, cfg)
    return ignored

def _check_config_file(root: Path) -> HealthCheckResult:
    sources = _health_config_sources(root)
    if not sources:
        return HealthCheckResult(
            "配置文件",
            STATUS_FAIL,
            "未找到 config.yaml",
            "请从 config.example.yaml 复制并按需填写配置。",
        )
    try:
        data, sources = _load_effective_health_config(root)
    except Exception as exc:
        return HealthCheckResult(
            "配置文件",
            STATUS_FAIL,
            f"config.yaml 解析失败: {exc}",
            "请检查 YAML 缩进、冒号和中文编码。",
        )
    top_keys = ", ".join(sorted(str(key) for key in data.keys())[:8]) or "空配置"
    source_text = " + ".join(str(path) for path in sources)
    return HealthCheckResult(
        "配置文件",
        STATUS_OK,
        f"配置可读取，顶层键: {top_keys}；来源: {source_text}",
    )

def _check_config_paths(root: Path) -> HealthCheckResult:
    if not _health_config_sources(root):
        return HealthCheckResult(
            "配置路径",
            STATUS_WARN,
            "缺少 config.yaml，无法检查模型与数据路径",
            "请先恢复配置文件。",
        )

    try:
        cfg, _sources = _load_effective_health_config(root)
    except Exception as exc:
        return HealthCheckResult(
            "配置路径",
            STATUS_WARN,
            f"配置文件解析失败，跳过路径检查: {exc}",
            "请先修复 config.yaml。",
        )

    valid_required: list[str] = []
    valid_optional: list[str] = []
    skipped: list[str] = []
    missing_issues = find_missing_config_paths(root)
    missing_required = [
        issue
        for issue in missing_issues
        if issue.dotted_key not in OPTIONAL_CONFIG_PATH_KEYS
    ]
    missing_optional = [
        issue
        for issue in missing_issues
        if issue.dotted_key in OPTIONAL_CONFIG_PATH_KEYS
    ]
    ignored = set(_get_nested(cfg, "project_health.ignored_config_paths") or [])

    for label, dotted_key in CONFIG_PATH_ENTRIES:
        raw_path = _get_nested(cfg, dotted_key)
        if raw_path in (None, "", "null"):
            skipped.append(label)
            continue
        if dotted_key in ignored:
            skipped.append(f"{label}(已忽略)")
            continue
        resolved = _resolve_config_path(root, str(raw_path))
        if resolved.exists():
            if dotted_key in OPTIONAL_CONFIG_PATH_KEYS:
                valid_optional.append(label)
            else:
                valid_required.append(f"{label}={raw_path}")

    if not valid_required:
        runtime_model_path = _resolve_config_path(
            root,
            get_inference_model_path(cfg),
        )
        if runtime_model_path.is_file():
            valid_required.append(f"运行时默认模型={runtime_model_path}")

    optional_note = ""
    if missing_optional:
        optional_labels = "、".join(issue.label for issue in missing_optional)
        optional_note = (
            f"；可选能力未启用：{optional_labels}"
            "（不影响目标检测、训练与评估）"
        )
    optional_ready_note = ""
    if valid_optional:
        optional_ready_note = (
            f"；已启用可选能力："
            f"{'、'.join(valid_optional)}"
        )

    if missing_required:
        missing = [
            f"{issue.label}={issue.raw_path}" for issue in missing_required
        ]
        detail = "；".join(missing[:5])
        if len(missing) > 5:
            detail += f"；另有 {len(missing) - 5} 项"
        detail += optional_note
        return HealthCheckResult(
            "配置路径",
            STATUS_WARN,
            detail,
            "请确认 config.yaml 中的模型、数据集或深度模型路径是否仍然有效。",
        )

    if valid_required:
        return HealthCheckResult(
            "配置路径",
            STATUS_OK,
            (
                f"已验证 {len(valid_required)} 项核心配置路径有效"
                f"{optional_ready_note}{optional_note}"
            ),
        )

    return HealthCheckResult(
        "配置路径",
        STATUS_WARN,
        (
            f"未发现可验证的配置路径，已跳过: "
            f"{', '.join(skipped) or '无'}{optional_ready_note}{optional_note}"
        ),
        "建议至少配置默认模型路径和数据集 YAML 路径。",
    )

def _check_config_consistency(root: Path) -> HealthCheckResult:
    if not _health_config_sources(root):
        return HealthCheckResult(
            "配置一致性",
            STATUS_WARN,
            "缺少 config.yaml，无法检查配置一致性",
            "请先恢复配置文件。",
        )

    try:
        cfg, _sources = _load_effective_health_config(root)
    except Exception as exc:
        return HealthCheckResult(
            "配置一致性",
            STATUS_WARN,
            f"配置文件解析失败，跳过一致性检查: {exc}",
            "请先修复 config.yaml。",
        )

    issues: list[str] = []
    language = _get_nested(cfg, "gui.language")
    if language and language != "zh_CN":
        issues.append(f"界面语言为 {language}，不是 zh_CN")

    conf = _get_nested(cfg, "prediction.conf")
    if conf is not None and not (0.0 < float(conf) < 1.0):
        issues.append(f"prediction.conf={conf} 超出 0-1 范围")

    iou = _get_nested(cfg, "prediction.iou")
    if iou is not None and not (0.0 < float(iou) < 1.0):
        issues.append(f"prediction.iou={iou} 超出 0-1 范围")

    ratios = [
        _get_nested(cfg, "data.split.train_ratio"),
        _get_nested(cfg, "data.split.val_ratio"),
        _get_nested(cfg, "data.split.test_ratio"),
    ]
    if all(value is not None for value in ratios):
        ratio_sum = sum(float(value) for value in ratios)
        if abs(ratio_sum - 1.0) > 0.001:
            issues.append(f"数据集划分比例合计为 {ratio_sum:.3f}，不是 1.0")

    backend = str(_get_nested(cfg, "prediction.backend") or "").lower()
    trt_enabled = bool(_get_nested(cfg, "prediction.tensorrt.enabled"))
    if backend == "tensorrt" and not trt_enabled:
        issues.append("prediction.backend=tensorrt，但 prediction.tensorrt.enabled 未开启")

    if issues:
        return HealthCheckResult(
            "配置一致性",
            STATUS_WARN,
            "；".join(issues[:5]),
            "请在系统设置或 config.yaml 中统一相关配置。",
        )
    return HealthCheckResult("配置一致性", STATUS_OK, "语言、阈值、数据划分与推理后端配置基本一致")

def _load_yaml_file(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _uses_packaged_defaults() -> bool:
    import sys

    return getattr(sys, "frozen", False) or not is_source_checkout()


def _health_config_sources(root: Path) -> list[Path]:
    sources: list[Path] = []
    if _uses_packaged_defaults():
        package_config = get_package_root() / "config.yaml"
        if package_config.is_file():
            sources.append(package_config)

    user_config = root / "config.yaml"
    if user_config.is_file() and user_config not in sources:
        sources.append(user_config)
    return sources


def _merge_config_dicts(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_effective_health_config(root: Path) -> tuple[dict, list[Path]]:
    sources = _health_config_sources(root)
    if not sources:
        raise FileNotFoundError(root / "config.yaml")

    config: dict = {}
    for source in sources:
        payload = _load_yaml_file(source)
        if not isinstance(payload, dict):
            raise ValueError(f"配置顶层必须是映射: {source}")
        config = _merge_config_dicts(config, payload)
    return config, sources

def _save_yaml_file(path: Path, data: dict) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

def _get_nested(data: dict, dotted_key: str):
    current = data
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current

def _set_nested(data: dict, dotted_key: str, value) -> None:
    current = data
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = current.get(part)
        if not isinstance(node, dict):
            node = {}
            current[part] = node
        current = node
    current[parts[-1]] = value

def _resolve_config_path(root: Path, raw_path: str) -> Path:
    return resolve_runtime_path(
        raw_path,
        runtime_root=root,
        package_fallback=_uses_packaged_defaults(),
    )

def _to_config_path(root: Path, selected_path: Path) -> str:
    path = selected_path.expanduser().resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)

__all__ = [
    "find_missing_config_paths",
    "repair_config_path",
    "ignore_config_path_issue",
    "_check_config_file",
    "_check_config_paths",
    "_check_config_consistency",
    "_load_yaml_file",
    "_save_yaml_file",
    "_get_nested",
    "_set_nested",
    "_resolve_config_path",
    "_to_config_path",
]
