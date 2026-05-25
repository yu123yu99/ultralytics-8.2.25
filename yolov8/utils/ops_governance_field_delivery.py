"""运维治理中的现场交付包能力。"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import FieldDeliveryPackage

__all__ = [
    "create_field_delivery_package",
    "resolve_latest_field_delivery_package",
]


def resolve_latest_field_delivery_package(
    *,
    project_root: str | Path | None = None,
) -> Path | None:
    package_root = _hub._get_project_root(project_root) / "runs" / "deployment_packages"
    if not package_root.is_dir():
        return None
    directories = sorted(
        [item for item in package_root.iterdir() if item.is_dir()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return directories[0] if directories else None


def create_field_delivery_package(
    model_path: str | Path,
    *,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    package_name: str | None = None,
    include_health: bool = True,
    compress: bool = True,
) -> FieldDeliveryPackage:
    root = _hub._get_project_root(project_root)
    resolved_model = _hub.resolve_project_path(model_path, root)
    if not resolved_model.is_file():
        raise FileNotFoundError(f"模型文件不存在：{resolved_model}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    package_root = root / "runs" / "deployment_packages" / (package_name or f"现场交付包_{timestamp}")
    model_dir = package_root / "模型"
    config_dir = package_root / "配置"
    docs_dir = package_root / "文档"
    scripts_dir = package_root / "脚本"
    for directory in (model_dir, config_dir, docs_dir, scripts_dir):
        directory.mkdir(parents=True, exist_ok=True)

    copied_model = model_dir / resolved_model.name
    shutil.copy2(resolved_model, copied_model)

    resolved_config = Path(config_path) if config_path else root / "config.yaml"
    copied_config = ""
    if resolved_config and not resolved_config.is_absolute():
        resolved_config = root / resolved_config
    if resolved_config and resolved_config.is_file():
        copied_config_path = config_dir / resolved_config.name
        shutil.copy2(resolved_config, copied_config_path)
        copied_config = str(copied_config_path)

    health_report_path = docs_dir / "实机自检报告.md"
    if include_health:
        try:
            from yolov8.gui.widgets.project_health_page_checks import (
                build_diagnostic_report,
                collect_field_diagnostics,
            )

            results = collect_field_diagnostics(root)
            health_report_path.write_text(
                build_diagnostic_report(results, checked_at=datetime.now(), project_root=root),
                encoding="utf-8",
            )
        except Exception as exc:
            health_report_path.write_text(
                f"# 实机自检报告\n\n生成自检报告失败：{exc}\n",
                encoding="utf-8",
            )
    else:
        health_report_path.write_text(
            "# 实机自检报告\n\n本次打包未启用自检。\n",
            encoding="utf-8",
        )

    start_bat = scripts_dir / "启动GUI.bat"
    start_bat.write_text(
        "@echo off\n"
        "chcp 65001 >nul\n"
        "set \"PROJECT_DIR=%~dp0\\..\\..\\..\\..\"\n"
        "if exist \"%PROJECT_DIR%\\main.py\" (\n"
        "  cd /d \"%PROJECT_DIR%\"\n"
        "  python main.py\n"
        ") else (\n"
        "  echo 未找到项目 main.py，请将交付包保留在项目 runs\\deployment_packages 目录下，或手动进入项目根目录启动 GUI。\n"
        ")\n"
        "pause\n",
        encoding="utf-8",
    )
    check_bat = scripts_dir / "运行实机自检.bat"
    check_bat.write_text(
        "@echo off\n"
        "chcp 65001 >nul\n"
        "set \"PROJECT_DIR=%~dp0\\..\\..\\..\\..\"\n"
        "if exist \"%PROJECT_DIR%\\tests\\gui\\test_project_health_page_smoke.py\" (\n"
        "  cd /d \"%PROJECT_DIR%\"\n"
        "  python -m pytest tests/gui/test_project_health_page_smoke.py -q\n"
        ") else (\n"
        "  echo 未找到项目测试文件，请在项目根目录使用健康中心执行一键实机自检。\n"
        ")\n"
        "pause\n",
        encoding="utf-8",
    )

    req_src = root / "requirements.txt"
    if req_src.is_file():
        shutil.copy2(req_src, package_root / "requirements.txt")

    readme_path = package_root / "README_现场交付.md"
    readme_path.write_text(
        "\n".join(
            [
                "# YOLO 现场交付包",
                "",
                "## 包含内容",
                f"- 模型文件：模型/{copied_model.name}",
                f"- 配置文件：{('配置/' + Path(copied_config).name) if copied_config else '未打包 config.yaml'}",
                "- 实机自检报告：文档/实机自检报告.md",
                "- 启动脚本：脚本/启动GUI.bat",
                "- 自检脚本：脚本/运行实机自检.bat",
                "",
                "## 使用建议",
                "- 换机部署前先运行实机自检，确认 CUDA、摄像头、端口、磁盘和权限都正常。",
                "- 如需使用自训练模型，请将 .pt 文件放入 yolov8/weights，并在模型库中设为推理默认模型。",
                "- 建议同时保留本目录和 zip 压缩包，方便后续追溯模型与配置版本。",
                "",
            ]
        ),
        encoding="utf-8",
    )

    manifest_path = package_root / "manifest.json"
    _hub._write_json(
        manifest_path,
        {
            "created_at": _hub._now_text(),
            "project_root": str(root),
            "model": str(copied_model),
            "config": copied_config,
            "health_report": str(health_report_path),
            "scripts": [str(start_bat), str(check_bat)],
        },
    )

    zip_path = ""
    if compress:
        zip_path = str(shutil.make_archive(str(package_root), "zip", package_root.parent, package_root.name))

    return FieldDeliveryPackage(
        package_dir=str(package_root),
        zip_path=zip_path,
        manifest_path=str(manifest_path),
        readme_path=str(readme_path),
        health_report_path=str(health_report_path),
    )
