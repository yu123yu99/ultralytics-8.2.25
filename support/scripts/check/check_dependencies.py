#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the active Python environment against the project requirements."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import re

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REQUIREMENTS_FILE = PROJECT_ROOT / "yolov8" / "requirements.txt"
EXTRA_RUNTIME_DISTRIBUTIONS = ("torchvision", "torchaudio")


def get_installed_version(distribution_name: str) -> str:
    """Return the installed distribution version without importing the package."""
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "not installed"


def check_requirements(requirements_file: str | Path | None = None) -> dict[str, str]:
    """Parse active PEP 508 requirements and preserve their declared order."""
    path = Path(requirements_file or DEFAULT_REQUIREMENTS_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"requirements file not found: {path}")

    requirements: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = re.sub(r"\s+#.*$", "", raw_line).strip()
        if not line or line.startswith("#"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement as exc:
            raise ValueError(f"invalid requirement at {path}:{line_number}: {raw_line}") from exc
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        requirements[requirement.name] = str(requirement.specifier) or "any"
    return requirements


def _version_status(installed: str, required: str) -> tuple[bool, str]:
    if installed == "not installed":
        return False, "[ERROR] 未安装"
    if required in {"any", "not specified"}:
        return True, "[OK]"
    try:
        compatible = Version(installed) in SpecifierSet(required)
    except (InvalidVersion, InvalidSpecifier):
        return False, "[ERROR] 版本无法比较"
    return (True, "[OK]") if compatible else (False, "[ERROR] 版本不兼容")


def main() -> int:
    print("=" * 80)
    print("依赖版本检查报告")
    print("=" * 80)

    try:
        requirements = check_requirements()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    distributions = dict(requirements)
    for distribution in EXTRA_RUNTIME_DISTRIBUTIONS:
        distributions.setdefault(distribution, "not specified")

    print("\n主要依赖包版本:")
    print("-" * 80)
    print(f"{'包名':<32} {'requirements.txt要求':<25} {'已安装版本':<24} {'状态'}")
    print("-" * 80)

    issues: list[str] = []
    for distribution, required in distributions.items():
        installed = get_installed_version(distribution)
        compatible, status = _version_status(installed, required)
        if not compatible:
            issues.append(f"{distribution}: 要求 {required}，当前为 {installed}")
        print(f"{distribution:<32} {required:<25} {installed:<24} {status}")

    print("\n" + "=" * 80)
    print("PyTorch 详细信息:")
    print("-" * 80)
    try:
        import torch

        print(f"PyTorch 版本: {torch.__version__}")
        print(f"CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"GPU 数量: {torch.cuda.device_count()}")
            for index in range(torch.cuda.device_count()):
                print(f"  GPU {index}: {torch.cuda.get_device_name(index)}")
    except ImportError:
        print("[ERROR] PyTorch 未安装")
        if not any(issue.startswith("torch:") for issue in issues):
            issues.append("torch: 未安装")

    print("\n" + "=" * 80)
    print("问题总结:")
    print("-" * 80)
    if issues:
        for issue in issues:
            print(f"  - {issue}")
        return 1

    print("[OK] 所有启用的依赖要求均已满足")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
