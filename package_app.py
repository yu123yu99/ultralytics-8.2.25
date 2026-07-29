#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build scoped PyInstaller distributions for the YOLO Vision Center GUI."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PACKAGING_CONFIG = PROJECT_ROOT / "config" / "packaging.yaml"
_MODULE_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_APPLICATION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

_BASE_HIDDEN_IMPORTS = (
    "yolov8.utils.ops_asset",
    "yolov8.utils.ops_inbox",
    "yolov8.utils.ops_policy",
    "yolov8.utils.ops_governance_acceptance",
    "yolov8.utils.ops_governance_delivery",
    "yolov8.utils.ops_governance_field_delivery",
    "yolov8.utils.ops_governance_runtime",
    "yolov8.utils.ops_governance",
    "yolov8.utils.ops_release_review",
    "yolov8.utils.ops_multi_site_effect",
    "yolov8.utils.ops_dataset_augmentation",
    "yolov8.utils.ops_governance_followups",
    "yolov8.utils.ops_feature_hub_compat",
    "yolov8.utils.ops_asset_ab",
    "yolov8.plugins.ocr_engine",
    "yolov8.plugins.anomaly_detector",
)


@dataclass(frozen=True)
class PackagingSettings:
    """Validated paths and module policy for one packaging profile."""

    profile_name: str
    application_name: str
    project_root: Path
    entry_point: Path
    runtime_config: Path
    styles_source: Path
    dist_profile_dir: Path
    work_profile_dir: Path
    excludes: tuple[str, ...]
    collect_binaries: tuple[str, ...]
    runtime_overrides: dict[str, Any]

    @property
    def app_output_dir(self) -> Path:
        return self.dist_profile_dir / self.application_name

    @property
    def executable_name(self) -> str:
        suffix = ".exe" if sys.platform == "win32" else ""
        return f"{self.application_name}{suffix}"


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _project_path(project_root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty path")
    resolved = (project_root / value).resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"{label} must stay inside the project root: {value}")
    return resolved


def _module_names(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    modules: list[str] = []
    for item in value:
        if not isinstance(item, str) or not _MODULE_NAME_PATTERN.fullmatch(item):
            raise ValueError(f"{label} contains an invalid module name: {item!r}")
        if item not in modules:
            modules.append(item)
    return tuple(modules)


def load_packaging_settings(
    config_path: str | Path = DEFAULT_PACKAGING_CONFIG,
    *,
    profile_name: str | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> PackagingSettings:
    """Load and validate one profile from the packaging YAML file."""

    root = Path(project_root).resolve()
    path = Path(config_path).resolve()
    payload = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "packaging config")
    profiles = _mapping(payload.get("profiles"), "profiles")
    selected_name = str(profile_name or payload.get("default_profile", "")).strip()
    if selected_name not in profiles:
        raise ValueError(f"unknown packaging profile: {selected_name!r}")
    profile = _mapping(profiles[selected_name], f"profiles.{selected_name}")

    application_name = str(profile.get("application_name", "")).strip()
    if not _APPLICATION_NAME_PATTERN.fullmatch(application_name):
        raise ValueError(
            f"profiles.{selected_name}.application_name is invalid: {application_name!r}"
        )

    output_root = _project_path(root, payload.get("output_root"), "output_root")
    work_root = _project_path(root, payload.get("work_root"), "work_root")
    return PackagingSettings(
        profile_name=selected_name,
        application_name=application_name,
        project_root=root,
        entry_point=_project_path(root, payload.get("entry_point"), "entry_point"),
        runtime_config=_project_path(
            root,
            payload.get("runtime_config"),
            "runtime_config",
        ),
        styles_source=_project_path(
            root,
            payload.get("styles_source"),
            "styles_source",
        ),
        dist_profile_dir=(output_root / selected_name).resolve(),
        work_profile_dir=(work_root / selected_name).resolve(),
        excludes=_module_names(
            profile.get("excludes", []),
            f"profiles.{selected_name}.excludes",
        ),
        collect_binaries=_module_names(
            profile.get("collect_binaries", []),
            f"profiles.{selected_name}.collect_binaries",
        ),
        runtime_overrides=_mapping(
            profile.get("runtime_overrides", {}),
            f"profiles.{selected_name}.runtime_overrides",
        ),
    )


def safe_remove_tree(path: Path, *, allowed_root: Path) -> None:
    """Remove one generated subtree while refusing broad or escaped targets."""

    target = path.resolve()
    root = allowed_root.resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"refusing to remove unsafe path: {target}")
    if target.exists():
        shutil.rmtree(target)


def clean_previous_profile(settings: PackagingSettings) -> None:
    """Remove only artifacts owned by the selected profile."""

    safe_remove_tree(
        settings.app_output_dir,
        allowed_root=settings.dist_profile_dir,
    )
    work_root = settings.work_profile_dir.parent
    safe_remove_tree(settings.work_profile_dir, allowed_root=work_root)


def check_pyinstaller(*, install_missing: bool = True) -> bool:
    try:
        import_module("PyInstaller")
        print("PyInstaller 已安装。")
        return True
    except ImportError:
        if not install_missing:
            return False
        print("未检测到 PyInstaller，正在尝试自动安装...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "pyinstaller"]
            )
            print("PyInstaller 安装成功。")
            return True
        except Exception as exc:
            print(f"安装 PyInstaller 失败: {exc}，请手动执行 pip install pyinstaller")
            return False


def collect_hidden_imports(project_root: Path) -> tuple[str, ...]:
    """Collect modules loaded through the project's lazy import registries."""

    hidden_imports = list(_BASE_HIDDEN_IMPORTS)

    def add(module_name: str) -> None:
        if module_name not in hidden_imports:
            hidden_imports.append(module_name)

    project_root_text = str(project_root)
    inserted_path = project_root_text not in sys.path
    if inserted_path:
        sys.path.insert(0, project_root_text)
    try:
        from yolov8.utils import _MODULE_REMAP

        for module_name in _MODULE_REMAP.values():
            add(module_name)

        from yolov8.utils.ops_feature_hub_compat_delegates import _DELEGATE_GROUPS

        for module_name in _DELEGATE_GROUPS:
            add(f"yolov8.utils.{module_name}")

        governance_dir = project_root / "yolov8" / "governance"
        if governance_dir.is_dir():
            for source_file in sorted(governance_dir.glob("*.py")):
                if not source_file.name.startswith("__"):
                    add(f"yolov8.governance.{source_file.stem}")

        apps_dir = project_root / "yolov8" / "apps"
        if apps_dir.is_dir():
            for source_file in sorted(apps_dir.rglob("*.py")):
                if source_file.name.startswith("__"):
                    continue
                relative_module = source_file.relative_to(apps_dir).with_suffix("")
                add(f"yolov8.apps.{'.'.join(relative_module.parts)}")

        try:
            from yolov8.core import _ATTRIBUTE_REMAP

            for module_path, _attribute_name in _ATTRIBUTE_REMAP.values():
                add(module_path)
        except Exception as exc:
            print(f"[WARNING] 动态收集 yolov8.core 延迟导入失败: {exc}")
    except Exception as exc:
        print(f"[WARNING] 动态分析隐藏导入失败: {exc}")
    finally:
        if inserted_path:
            sys.path.remove(project_root_text)

    cleaned: list[str] = []
    for module_name in hidden_imports:
        if module_name.startswith("yolov8.utils.ops_governance"):
            module_name = module_name.replace(
                "yolov8.utils.ops_governance",
                "yolov8.governance.ops_governance",
                1,
            )
        if module_name not in cleaned:
            cleaned.append(module_name)
    return tuple(cleaned)


def build_pyinstaller_command(
    settings: PackagingSettings,
    hidden_imports: Sequence[str],
) -> list[str]:
    """Build a deterministic PyInstaller command for one profile."""

    spec_dir = settings.work_profile_dir / "spec"
    work_dir = settings.work_profile_dir / "work"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        f"--name={settings.application_name}",
        f"--paths={settings.project_root}",
        f"--distpath={settings.dist_profile_dir}",
        f"--workpath={work_dir}",
        f"--specpath={spec_dir}",
    ]
    command.extend(f"--exclude-module={module}" for module in settings.excludes)
    command.extend(
        f"--collect-binaries={module}" for module in settings.collect_binaries
    )
    command.extend(f"--hidden-import={module}" for module in hidden_imports)
    command.append(str(settings.entry_point))
    return command


def _merge_mappings(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_mappings(target[key], value)
        else:
            target[key] = value


def _copy_runtime_files(settings: PackagingSettings) -> tuple[Path, Path]:
    destination_config = settings.app_output_dir / "config.yaml"
    if not settings.runtime_config.is_file():
        raise FileNotFoundError(f"runtime config not found: {settings.runtime_config}")
    if settings.runtime_overrides:
        runtime_payload = _mapping(
            yaml.safe_load(settings.runtime_config.read_text(encoding="utf-8")),
            "runtime config",
        )
        _merge_mappings(runtime_payload, settings.runtime_overrides)
        destination_config.write_text(
            yaml.safe_dump(
                runtime_payload,
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    else:
        shutil.copy2(settings.runtime_config, destination_config)

    destination_styles = settings.app_output_dir / "styles"
    if settings.styles_source.is_dir():
        safe_remove_tree(destination_styles, allowed_root=settings.app_output_dir)
        shutil.copytree(settings.styles_source, destination_styles)
    else:
        print(f"[WARNING] 样式目录不存在: {settings.styles_source}")
    return destination_config, destination_styles


def package(
    *,
    profile_name: str | None = None,
    config_path: str | Path = DEFAULT_PACKAGING_CONFIG,
    dry_run: bool = False,
) -> Path:
    """Build, assemble, and validate one GUI distribution profile."""

    settings = load_packaging_settings(config_path, profile_name=profile_name)
    hidden_imports = collect_hidden_imports(settings.project_root)
    command = build_pyinstaller_command(settings, hidden_imports)
    print(
        f"打包 profile={settings.profile_name}，应用={settings.application_name}，"
        f"隐藏导入={len(hidden_imports)}，排除模块={len(settings.excludes)}，"
        f"二进制包={len(settings.collect_binaries)}"
    )
    print(f"执行打包命令: {subprocess.list2cmdline(command)}")
    if dry_run:
        return settings.app_output_dir

    if not check_pyinstaller():
        raise RuntimeError("PyInstaller 不可用")
    clean_previous_profile(settings)
    settings.dist_profile_dir.mkdir(parents=True, exist_ok=True)
    settings.work_profile_dir.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(command, cwd=settings.project_root)

    destination_config, _destination_styles = _copy_runtime_files(settings)
    executable = settings.app_output_dir / settings.executable_name
    if not executable.is_file() or not destination_config.is_file():
        raise RuntimeError(
            f"打包不完整，缺少可执行文件或配置文件: {settings.app_output_dir}"
        )

    print("========= 打包自检成功 =========")
    print(f"独立可执行程序: {executable}")
    print(f"配置文件: {destination_config}")
    return settings.app_output_dir


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="config/packaging.yaml 中的 profile 名称")
    parser.add_argument(
        "--packaging-config",
        default=str(DEFAULT_PACKAGING_CONFIG),
        help="打包配置文件路径",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅验证配置并输出 PyInstaller 命令",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        package(
            profile_name=args.profile,
            config_path=args.packaging_config,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"[FAIL] GUI 打包失败: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
