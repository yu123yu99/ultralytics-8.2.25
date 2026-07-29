"""Version compatibility checks backed by the package runtime contract."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import re
import sys
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from yolov8.utils.system.dependency_requirements import load_requirements
from yolov8.utils.system.runtime_contract import inspect_python_runtime, requirement_manifests


logger = logging.getLogger(__name__)

# Public compatibility aliases retained for callers that imported these names.
MIN_PYTHON_VERSION = (3, 10)
RECOMMENDED_PYTHON_VERSION = MIN_PYTHON_VERSION


def _declared_dependencies() -> tuple[dict[str, str], list[str]]:
    dependencies: dict[str, str] = {}
    errors: list[str] = []
    manifests = requirement_manifests(include_gui=True)
    if not manifests:
        errors.append("未找到运行依赖清单")
    for manifest in manifests:
        try:
            requirements = load_requirements(manifest)
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Unable to load dependency manifest %s: %s", manifest, exc)
            errors.append(str(exc))
            continue
        for requirement in requirements:
            dependencies[requirement.name] = str(requirement.specifier)
    return dependencies, errors


CORE_DEPENDENCIES, DEPENDENCY_MANIFEST_ERRORS = _declared_dependencies()
OPTIONAL_DEPENDENCIES: dict[str, str] = {}


def check_python_version() -> tuple[bool, str]:
    """Check the active interpreter against ``Requires-Python``."""

    status = inspect_python_runtime()
    if status.is_satisfied:
        return True, f"[OK] Python {status.current_version} (要求 {status.requirement})"
    return False, f"[X] {status.issue}"


def parse_version_requirement(requirement: str) -> tuple[str, str]:
    """Parse one simple comparison requirement for legacy callers."""

    match = re.fullmatch(r"\s*([><=!]+)\s*([\d.]+)\s*", requirement)
    if not match:
        raise ValueError(f"无法解析版本要求: {requirement}")
    return match.group(1), match.group(2)


def compare_versions(current: str, operator: str, required: str) -> bool:
    """Compare two PEP 440 versions with a legacy operator argument."""

    try:
        return Version(current) in SpecifierSet(f"{operator}{required}")
    except (InvalidSpecifier, InvalidVersion) as exc:
        raise ValueError(f"无法比较版本: {current} {operator} {required}") from exc


def check_dependency(
    package: str,
    requirement: str,
    optional: bool = False,
) -> tuple[bool, str]:
    """Check an installed distribution against a complete PEP 440 specifier."""

    try:
        installed_version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        if optional:
            return True, f"[o] {package} 未安装 (可选)"
        return False, f"[X] {package} 未安装 (要求 {requirement or '任意版本'})"

    try:
        compatible = not requirement or Version(installed_version) in SpecifierSet(requirement)
    except (InvalidSpecifier, InvalidVersion) as exc:
        return False, f"[!] {package} 版本检查失败: {exc}"

    if compatible:
        return True, f"[OK] {package} {installed_version}"
    marker = "[!]" if optional else "[X]"
    return False, f"{marker} {package} {installed_version} (要求 {requirement})"


def generate_compatibility_report() -> dict[str, Any]:
    """Generate a machine-readable report from the canonical manifests."""

    report: dict[str, Any] = {
        "python": {},
        "core_dependencies": {},
        "optional_dependencies": {},
        "manifest_errors": list(DEPENDENCY_MANIFEST_ERRORS),
        "summary": {
            "total_issues": 0,
            "critical_issues": 0,
            "warnings": 0,
        },
    }

    python_ok, python_message = check_python_version()
    report["python"] = {"compatible": python_ok, "message": python_message}
    if not python_ok:
        report["summary"]["critical_issues"] += 1
        report["summary"]["total_issues"] += 1

    if DEPENDENCY_MANIFEST_ERRORS:
        report["summary"]["critical_issues"] += len(DEPENDENCY_MANIFEST_ERRORS)
        report["summary"]["total_issues"] += len(DEPENDENCY_MANIFEST_ERRORS)

    for package, requirement in CORE_DEPENDENCIES.items():
        compatible, message = check_dependency(package, requirement, optional=False)
        report["core_dependencies"][package] = {
            "compatible": compatible,
            "message": message,
        }
        if not compatible:
            report["summary"]["critical_issues"] += 1
            report["summary"]["total_issues"] += 1

    for package, requirement in OPTIONAL_DEPENDENCIES.items():
        compatible, message = check_dependency(package, requirement, optional=True)
        report["optional_dependencies"][package] = {
            "compatible": compatible,
            "message": message,
        }
        if not compatible:
            report["summary"]["warnings"] += 1
            report["summary"]["total_issues"] += 1

    return report


def print_compatibility_report() -> bool:
    """Print the compatibility report and return whether critical checks pass."""

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception as exc:
            logger.debug("stdout UTF-8 reconfigure failed: %s", exc, exc_info=True)

    report = generate_compatibility_report()
    print("=" * 60)
    print("YOLOv8 版本兼容性检查")
    print("=" * 60)
    print("\n[Python 版本]")
    print(report["python"]["message"])

    print("\n[核心依赖]")
    for info in report["core_dependencies"].values():
        print(info["message"])

    if report["optional_dependencies"]:
        print("\n[可选依赖]")
        for info in report["optional_dependencies"].values():
            print(info["message"])

    summary = report["summary"]
    print("\n" + "=" * 60)
    if summary["critical_issues"]:
        print(f"[X] 存在 {summary['critical_issues']} 个关键问题")
    elif summary["warnings"]:
        print(f"[!] 存在 {summary['warnings']} 个警告")
    else:
        print("[OK] 所有依赖检查通过")
    print("=" * 60)
    return summary["critical_issues"] == 0


def main(argv: list[str] | None = None) -> int:
    """Run the version checker CLI."""

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, OSError) as exc:
            logger.debug("Unable to configure stdout UTF-8 encoding: %s", exc)

    parser = argparse.ArgumentParser(description="版本兼容性检查工具")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出报告")
    args = parser.parse_args(argv)

    if args.json:
        report = generate_compatibility_report()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["summary"]["critical_issues"] == 0 else 1
    return 0 if print_compatibility_report() else 1


if __name__ == "__main__":
    raise SystemExit(main())
