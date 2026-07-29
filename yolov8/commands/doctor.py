"""Project self-check command for config, dependencies, and runtime readiness."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import yaml

from yolov8.commands.base import BaseCommand
from yolov8.utils.common.path import PathHelper
from yolov8.utils.common.runtime_paths import (
    is_source_checkout,
    resolve_runtime_path,
)
from yolov8.utils.config import get_config, get_env_manager
from yolov8.utils.config_migration import ALIAS_TO_CANONICAL
from yolov8.utils.inference_config import get_inference_model_path
from yolov8.utils.system.dependency_requirements import inspect_requirement, load_requirements
from yolov8.utils.system.runtime_contract import (
    distribution_requirements,
    find_project_root,
    inspect_python_runtime,
    requirement_manifests,
)


OPTIONAL_MODULE_CHECKS: tuple[tuple[str, str], ...] = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
)

CheckAppender = Callable[[str, str, str], None]
LAZY_RUNTIME_DIRECTORY_CHECKS = frozenset(
    {"output_directory", "log_directory", "report_directory"}
)


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping without converting parse failures into empty config."""

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("YAML 根节点必须是映射对象")
    return payload


def _get_nested_value(data: dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _resolve_path(raw_path: str | None, base_dir: Path) -> Path | None:
    """Resolve relative configuration paths against the configuration file."""

    if not raw_path:
        return None
    candidate = Path(raw_path).expanduser()
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _append_python_check(add_check: CheckAppender) -> None:
    status = inspect_python_runtime()
    if status.is_satisfied:
        add_check(
            "python",
            "pass",
            f"Python {status.current_version} 满足 {status.requirement}: {sys.executable}",
        )
    else:
        add_check("python", "fail", status.issue)


def _append_dependency_checks(
    add_check: CheckAppender,
    *,
    include_gui: bool,
) -> None:
    if not is_source_checkout():
        requirements = distribution_requirements(include_gui=include_gui)
        if not requirements:
            add_check("dependency_manifest", "fail", "无法读取安装发行版依赖元数据")
            return
        add_check(
            "dependency_manifest:distribution",
            "pass",
            f"已解析安装发行版依赖元数据（{len(requirements)} 项）",
        )
        _append_requirement_statuses(
            add_check,
            requirements,
            role="distribution",
        )
        _append_optional_module_checks(add_check)
        return

    manifests = requirement_manifests(find_project_root(), include_gui=include_gui)
    if not manifests:
        add_check("dependency_manifest", "fail", "未找到运行依赖清单")
        return

    for index, manifest in enumerate(manifests):
        role = "core" if index == 0 else "gui"
        try:
            requirements = load_requirements(manifest)
        except (FileNotFoundError, ValueError) as exc:
            add_check(f"dependency_manifest:{role}", "fail", str(exc))
            continue

        add_check(
            f"dependency_manifest:{role}",
            "pass",
            f"已解析 {manifest}（{len(requirements)} 项）",
        )
        _append_requirement_statuses(add_check, requirements, role=role)

    _append_optional_module_checks(add_check)


def _append_requirement_statuses(
    add_check: CheckAppender,
    requirements: Sequence[Any],
    *,
    role: str,
) -> None:
    for requirement in requirements:
        status = inspect_requirement(requirement)
        name = f"dependency:{role}:{requirement.name.lower()}"
        if status.is_satisfied:
            add_check(
                name,
                "pass",
                f"{requirement.name} {status.installed_version} 满足 "
                f"{requirement.specifier or '任意版本'}",
            )
        else:
            add_check(name, "fail", f"{requirement}: {status.issue}")


def _append_optional_module_checks(add_check: CheckAppender) -> None:
    for module_name, label in OPTIONAL_MODULE_CHECKS:
        available = importlib.util.find_spec(module_name) is not None
        level = "pass" if available else "warn"
        detail = f"{label} 已安装" if available else f"{label} 未安装，对应可选服务不可用"
        add_check(f"dependency:optional:{label}", level, detail)


def _lazy_runtime_directory_status(
    path: Path,
    runtime_root: Path,
) -> tuple[str, str] | None:
    """Describe whether an installed-runtime directory can be created on demand."""

    resolved_path = path.resolve(strict=False)
    resolved_root = runtime_root.resolve(strict=False)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        return None

    writable_parent = resolved_path
    while not writable_parent.exists():
        parent = writable_parent.parent
        if parent == writable_parent:
            return "fail", f"无法定位可创建目录的父路径: {resolved_path}"
        writable_parent = parent

    if not writable_parent.is_dir():
        return "fail", f"父路径不是目录: {writable_parent}"
    if not os.access(writable_parent, os.W_OK):
        return "fail", f"父目录不可写，无法按需创建: {writable_parent}"
    return (
        "pass",
        f"安装运行目录将在首次使用时按需创建: {resolved_path}"
        f"（父目录可写: {writable_parent}）",
    )


def _append_path_checks(cfg: Any, add_check: CheckAppender) -> None:
    """Validate configured directories without creating or modifying them."""

    try:
        helper = PathHelper(cfg)
        paths = {
            "model_directory": helper.get_model_dir(),
            "output_directory": helper.get_output_root(create=False),
            "log_directory": helper.get_log_root(create=False),
            "report_directory": helper.get_report_dir(create=False),
        }
    except Exception as exc:
        add_check("configured_paths", "fail", f"路径配置无法解析: {exc}")
        return

    source_checkout = is_source_checkout()
    for name, path in paths.items():
        if not path.exists():
            if name == "model_directory":
                package_models = resolve_runtime_path(
                    "yolov8/weights",
                    runtime_root=helper.base_dir,
                    package_fallback=not source_checkout,
                )
                if package_models.is_dir():
                    add_check(
                        name,
                        "pass",
                        f"包内模型目录可用: {package_models}；用户模型目录按需创建: {path}",
                    )
                    continue
            if not source_checkout and name in LAZY_RUNTIME_DIRECTORY_CHECKS:
                lazy_status = _lazy_runtime_directory_status(path, helper.base_dir)
                if lazy_status is not None:
                    add_check(name, *lazy_status)
                    continue
            add_check(name, "warn", f"目录尚未创建: {path}")
        elif not path.is_dir():
            add_check(name, "fail", f"配置路径不是目录: {path}")
        elif not os.access(path, os.W_OK):
            add_check(name, "fail", f"目录不可写: {path}")
        else:
            add_check(name, "pass", f"目录存在且可写: {path}")


def _render_result(
    checks: list[dict[str, str]],
    *,
    as_json: bool,
    strict: bool,
    config_file: Path | None,
    defaults_file: Path | None = None,
) -> int:
    summary = {
        "passed": sum(1 for item in checks if item["status"] == "pass"),
        "warned": sum(1 for item in checks if item["status"] == "warn"),
        "failed": sum(1 for item in checks if item["status"] == "fail"),
    }
    payload = {
        "config_file": str(config_file) if config_file else None,
        "defaults_file": str(defaults_file) if defaults_file else None,
        "summary": summary,
        "checks": checks,
    }

    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in checks:
            print(f"[{item['status'].upper()}] {item['name']}: {item['detail']}")
        print(
            f"Summary: {summary['passed']} passed, "
            f"{summary['warned']} warnings, {summary['failed']} failed"
        )

    return 1 if summary["failed"] or (strict and summary["warned"]) else 0


class DoctorCommand(BaseCommand):
    """检查配置、模型、依赖和运行环境是否就绪。"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="指定要检查的配置文件")
        parser.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
        parser.add_argument("--strict", action="store_true", help="将 warning 也视为失败")
        parser.add_argument("--core-only", action="store_true", help="仅检查核心依赖，不检查 PySide GUI 依赖")
        parser.add_argument("--dependencies-only", action="store_true", help="仅检查 Python 与依赖契约")

    def execute(self, args: argparse.Namespace) -> int:
        checks: list[dict[str, str]] = []

        def add_check(name: str, status: str, detail: str) -> None:
            checks.append({"name": name, "status": status, "detail": detail})

        _append_python_check(add_check)
        _append_dependency_checks(add_check, include_gui=not bool(getattr(args, "core_only", False)))

        if bool(getattr(args, "dependencies_only", False)):
            return _render_result(
                checks,
                as_json=bool(args.json),
                strict=bool(args.strict),
                config_file=None,
                defaults_file=None,
            )

        cfg = get_config(args.config)
        env = get_env_manager()
        config_file = Path(getattr(cfg, "_config_file", args.config)).resolve()
        defaults_file = getattr(cfg, "_defaults_file", None)
        defaults_path = Path(defaults_file).resolve() if defaults_file else None
        config_dir = config_file.parent

        defaults_valid = False
        if defaults_path and defaults_path.is_file():
            try:
                _read_yaml(defaults_path)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                add_check("package_defaults", "fail", f"包内默认配置无法解析: {exc}")
            else:
                defaults_valid = True
                add_check("package_defaults", "pass", f"包内默认配置有效: {defaults_path}")
        else:
            add_check("package_defaults", "warn", "未检测到包内默认配置，将仅依赖用户配置")

        raw_user_config: dict[str, Any] = {}
        if config_file.is_file():
            add_check("config_file", "pass", f"用户配置存在: {config_file}")
            try:
                raw_user_config = _read_yaml(config_file)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                add_check("config_syntax", "fail", f"用户配置无法解析: {exc}")
            else:
                add_check("config_syntax", "pass", "用户配置是有效 YAML 映射")
        elif (
            defaults_valid
            and not is_source_checkout()
            and Path(str(args.config)).as_posix() in {"config.yaml", "config/config.yaml"}
            and not os.getenv("YOLOV8_CONFIG_PATH")
            and not os.getenv("YOLOV8_CONFIG_DIR")
        ):
            add_check(
                "config_file",
                "pass",
                f"未创建用户覆盖配置，当前使用包内默认配置: {defaults_path}",
            )
        else:
            add_check("config_file", "fail", f"用户配置不存在: {config_file}")

        model_path_str = get_inference_model_path(cfg)
        resolved_model_path = _resolve_path(model_path_str, config_dir)
        if resolved_model_path and resolved_model_path.is_file():
            add_check("model_path", "pass", f"推理模型存在: {resolved_model_path}")
        else:
            add_check("model_path", "fail", f"推理模型不存在: {resolved_model_path or model_path_str}")

        data_path_str = (
            cfg.get("data.dataset_path", None)
            or cfg.get("training.data_config", None)
            or cfg.get("paths.data_config", None)
        )
        resolved_data_path = _resolve_path(data_path_str, config_dir) if data_path_str else None
        if resolved_data_path and resolved_data_path.is_file():
            add_check("dataset_config", "pass", f"训练数据配置存在: {resolved_data_path}")
        elif data_path_str:
            add_check("dataset_config", "warn", f"训练数据配置不存在: {resolved_data_path}")
        else:
            add_check("dataset_config", "warn", "未配置训练数据路径")

        gpu_status = env.check_gpu()
        if gpu_status.get("available"):
            add_check("gpu", "pass", f"CUDA 可用: {gpu_status.get('device_name', 'unknown')}")
        else:
            detail = gpu_status.get("error") or "CUDA 不可用，将回退到 CPU"
            add_check("gpu", "warn", detail)

        _append_path_checks(cfg, add_check)

        alias_hits = []
        for alias_key, canonical_key in sorted(ALIAS_TO_CANONICAL.items()):
            value = _get_nested_value(raw_user_config, alias_key)
            if value not in (None, ""):
                alias_hits.append(f"{alias_key} -> {canonical_key}")
        if alias_hits:
            preview = ", ".join(alias_hits[:5])
            suffix = "" if len(alias_hits) <= 5 else f" 等 {len(alias_hits)} 项"
            add_check("legacy_config_keys", "warn", f"检测到遗留配置键: {preview}{suffix}")
        else:
            add_check("legacy_config_keys", "pass", "未检测到遗留配置键")

        return _render_result(
            checks,
            as_json=bool(args.json),
            strict=bool(args.strict),
            config_file=config_file,
            defaults_file=defaults_path,
        )
