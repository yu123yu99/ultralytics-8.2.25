"""运维治理中的现场交付包能力。"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import zipfile

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.common.artifact_bundle_transaction import (
    ArtifactBundleItem,
    ArtifactBundleTransaction,
)
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
)
from yolov8.utils.ops_feature_hub import FieldDeliveryPackage

__all__ = [
    "create_field_delivery_package",
    "resolve_latest_field_delivery_package",
]


def _simple_package_name(value: str) -> str:
    name = str(value or "").strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or "/" in name
        or "\\" in name
    ):
        raise ValueError("package_name 必须是单个有效目录名")
    return name


def _valid_package(package_dir: Path) -> bool:
    required = (
        package_dir / "模型",
        package_dir / "配置",
        package_dir / "文档" / "实机自检报告.md",
        package_dir / "脚本" / "启动GUI.bat",
        package_dir / "脚本" / "运行实机自检.bat",
        package_dir / "README_现场交付.md",
        package_dir / "manifest.json",
    )
    return package_dir.is_dir() and all(path.exists() for path in required)


def _valid_archive(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def _write_archive(package_dir: Path, archive_path: Path, package_name: str) -> None:
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    (Path(package_name) / path.relative_to(package_dir)).as_posix(),
                )


def resolve_latest_field_delivery_package(
    *,
    project_root: str | Path | None = None,
) -> Path | None:
    package_root = _hub._get_project_root(project_root) / "runs" / "deployment_packages"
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


def _build_field_delivery_contents(
    package_root: Path,
    *,
    root: Path,
    resolved_model: Path,
    resolved_config: Path | None,
    include_health: bool,
) -> None:
    model_dir = package_root / "模型"
    config_dir = package_root / "配置"
    docs_dir = package_root / "文档"
    scripts_dir = package_root / "脚本"
    for directory in (model_dir, config_dir, docs_dir, scripts_dir):
        directory.mkdir(parents=True, exist_ok=True)

    copied_model = model_dir / resolved_model.name
    shutil.copy2(resolved_model, copied_model)

    copied_config_name = ""
    if resolved_config is not None and resolved_config.is_file():
        copied_config_path = config_dir / resolved_config.name
        shutil.copy2(resolved_config, copied_config_path)
        copied_config_name = copied_config_path.name

    health_report_path = docs_dir / "实机自检报告.md"
    if include_health:
        try:
            from yolov8.gui.widgets.project_health_page_checks import (
                build_diagnostic_report,
                collect_field_diagnostics,
            )

            results = collect_field_diagnostics(root)
            health_report_path.write_text(
                build_diagnostic_report(
                    results,
                    checked_at=datetime.now(),
                    project_root=root,
                ),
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
                f"- 配置文件：{('配置/' + copied_config_name) if copied_config_name else '未打包 config.yaml'}",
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

    _hub._write_json(
        package_root / "manifest.json",
        {
            "created_at": _hub._now_text(),
            "project_root": str(root),
            "model": f"模型/{copied_model.name}",
            "config": f"配置/{copied_config_name}" if copied_config_name else "",
            "health_report": "文档/实机自检报告.md",
            "scripts": ["脚本/启动GUI.bat", "脚本/运行实机自检.bat"],
        },
    )


def create_field_delivery_package(
    model_path: str | Path,
    *,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    output_root: str | Path | None = None,
    package_name: str | None = None,
    include_health: bool = True,
    compress: bool = True,
    retry_settings: FilesystemRetrySettings | None = None,
) -> FieldDeliveryPackage:
    if not isinstance(include_health, bool) or not isinstance(compress, bool):
        raise ValueError("include_health 和 compress 必须是布尔值")
    root = _hub._get_project_root(project_root)
    resolved_model = _hub.resolve_project_path(model_path, root)
    if not resolved_model.is_file():
        raise FileNotFoundError(f"模型文件不存在：{resolved_model}")

    resolved_config = Path(config_path) if config_path else root / "config.yaml"
    if not resolved_config.is_absolute():
        resolved_config = root / resolved_config
    resolved_config = resolved_config.resolve()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    final_name = _simple_package_name(package_name or f"现场交付包_{timestamp}")
    destination_root = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else root / "runs" / "deployment_packages"
    )
    destination_root.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    staged_dir = destination_root / f".{final_name}.staging-{token}"
    staged_zip = destination_root / f".{final_name}.archive-staging-{token}.zip"
    final_dir = destination_root / final_name
    final_zip = destination_root / f"{final_name}.zip"

    try:
        _build_field_delivery_contents(
            staged_dir,
            root=root,
            resolved_model=resolved_model,
            resolved_config=resolved_config,
            include_health=include_health,
        )
        if not _valid_package(staged_dir):
            raise RuntimeError("现场交付包内容校验失败")
        if compress:
            _write_archive(staged_dir, staged_zip, final_name)
            if not _valid_archive(staged_zip):
                raise RuntimeError("现场交付包 ZIP 校验失败")

        transaction = ArtifactBundleTransaction(
            retry_settings or load_filesystem_retry_settings()
        )

        def validate() -> None:
            if not _valid_package(final_dir):
                raise RuntimeError("发布后的现场交付包内容校验失败")
            if compress and not _valid_archive(final_zip):
                raise RuntimeError("发布后的现场交付包 ZIP 校验失败")
            if not compress and final_zip.exists():
                raise RuntimeError("未压缩交付包仍残留旧 ZIP")

        transaction.commit(
            [
                ArtifactBundleItem(staged_dir, final_dir),
                ArtifactBundleItem(staged_zip if compress else None, final_zip),
            ],
            validate=validate,
        )
    finally:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        staged_zip.unlink(missing_ok=True)

    return FieldDeliveryPackage(
        package_dir=str(final_dir),
        zip_path=str(final_zip) if compress else "",
        manifest_path=str(final_dir / "manifest.json"),
        readme_path=str(final_dir / "README_现场交付.md"),
        health_report_path=str(final_dir / "文档" / "实机自检报告.md"),
    )
