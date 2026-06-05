#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本兼容性检查工具
检查 Python 版本、关键依赖版本要求和兼容性
"""
import sys
import importlib.metadata
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import re

logger = logging.getLogger(__name__)

# 最低 Python 版本要求
MIN_PYTHON_VERSION = (3, 8)
RECOMMENDED_PYTHON_VERSION = (3, 10)

# 关键依赖及其版本要求
CORE_DEPENDENCIES = {
    "torch": ">=2.0.0",
    "numpy": ">=1.20.0",
    "opencv-python": ">=4.5.0",
    "pillow": ">=8.0.0",
    "pyyaml": ">=5.3",
    "psutil": ">=5.8.0",
}

OPTIONAL_DEPENDENCIES = {
    "PySide6": ">=6.0.0",  # GUI
    "pynvml": ">=11.0.0",  # GPU 监控
    "anthropic": ">=0.3.0",  # Claude API
}


def check_python_version() -> Tuple[bool, str]:
    """
    检查 Python 版本
    
    Returns:
        (is_compatible, message)
    """
    current = sys.version_info[:2]
    
    if current < MIN_PYTHON_VERSION:
        return False, (
            f"[X] Python {current[0]}.{current[1]} 不受支持\n"
            f"   最低要求: Python {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}"
        )
    elif current < RECOMMENDED_PYTHON_VERSION:
        return True, (
            f"[!] Python {current[0]}.{current[1]} 可用，但建议升级\n"
            f"   推荐版本: Python {RECOMMENDED_PYTHON_VERSION[0]}.{RECOMMENDED_PYTHON_VERSION[1]}+"
        )
    else:
        return True, f"[OK] Python {current[0]}.{current[1]}"


def parse_version_requirement(req: str) -> Tuple[str, str, str]:
    """
    解析版本要求字符串
    
    Args:
        req: 如 ">=2.0.0"
        
    Returns:
        (operator, version_str, tuple_version)
    """
    match = re.match(r'([><=!]+)([\d.]+)', req)
    if not match:
        raise ValueError(f"无法解析版本要求: {req}")
    
    operator = match.group(1)
    version_str = match.group(2)
    
    return operator, version_str


def compare_versions(v1: str, operator: str, v2: str) -> bool:
    """
    比较两个版本号
    
    Args:
        v1: 当前版本
        operator: 比较运算符 (>=, <=, ==, !=, >, <)
        v2: 要求版本
        
    Returns:
        是否满足要求
    """
    from packaging import version
    
    v1_obj = version.parse(v1)
    v2_obj = version.parse(v2)
    
    if operator == ">=":
        return v1_obj >= v2_obj
    elif operator == "<=":
        return v1_obj <= v2_obj
    elif operator == "==":
        return v1_obj == v2_obj
    elif operator == "!=":
        return v1_obj != v2_obj
    elif operator == ">":
        return v1_obj > v2_obj
    elif operator == "<":
        return v1_obj < v2_obj
    else:
        raise ValueError(f"未知运算符: {operator}")


def check_dependency(
    package: str,
    requirement: str,
    optional: bool = False
) -> Tuple[bool, str]:
    """
    检查单个依赖
    
    Args:
        package: 包名
        requirement: 版本要求
        optional: 是否为可选依赖
        
    Returns:
        (is_ok, message)
    """
    try:
        installed_version = importlib.metadata.version(package)
        operator, required_version = parse_version_requirement(requirement)
        
        is_compatible = compare_versions(installed_version, operator, required_version)
        
        if is_compatible:
            return True, f"[OK] {package} {installed_version}"
        else:
            return False, (
                f"{'[!]' if optional else '[X]'} {package} {installed_version} "
                f"(要求 {requirement})"
            )
    
    except importlib.metadata.PackageNotFoundError:
        if optional:
            return True, f"[o] {package} 未安装 (可选)"
        else:
            return False, f"[X] {package} 未安装 (要求 {requirement})"
    
    except Exception as e:
        return False, f"[!] {package} 检查失败: {e}"


def generate_compatibility_report() -> Dict[str, any]:
    """
    生成完整的兼容性报告
    
    Returns:
        报告字典
    """
    report = {
        "python": {},
        "core_dependencies": {},
        "optional_dependencies": {},
        "summary": {
            "total_issues": 0,
            "critical_issues": 0,
            "warnings": 0,
        }
    }
    
    # Python 版本
    py_ok, py_msg = check_python_version()
    report["python"] = {"compatible": py_ok, "message": py_msg}
    if not py_ok:
        report["summary"]["critical_issues"] += 1
    elif "[!]" in py_msg:
        report["summary"]["warnings"] += 1
    
    # 核心依赖
    for package, requirement in CORE_DEPENDENCIES.items():
        is_ok, msg = check_dependency(package, requirement, optional=False)
        report["core_dependencies"][package] = {
            "compatible": is_ok,
            "message": msg
        }
        if not is_ok:
            report["summary"]["critical_issues"] += 1
            report["summary"]["total_issues"] += 1
    
    # 可选依赖
    for package, requirement in OPTIONAL_DEPENDENCIES.items():
        is_ok, msg = check_dependency(package, requirement, optional=True)
        report["optional_dependencies"][package] = {
            "compatible": is_ok,
            "message": msg
        }
        if not is_ok and "[!]" in msg:
            report["summary"]["warnings"] += 1
            report["summary"]["total_issues"] += 1
    
    return report


def print_compatibility_report():
    """打印兼容性报告"""
    import sys
    # 设置标准输出编码为 UTF-8
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception as _e:
            logger.debug("stdout UTF-8 reconfigure failed: %s", _e, exc_info=True)
    print("=" * 60)
    print("YOLOv8 版本兼容性检查")
    print("=" * 60)
    
    report = generate_compatibility_report()
    
    # Python 版本
    print("\n[Python 版本]")
    msg = report["python"]["message"]
    # 替换特殊字符为ASCII兼容字符
    msg = msg.replace("✓", "[OK]").replace("❌", "[X]").replace("⚠️", "[!]")
    print(msg)
    
    # 核心依赖
    print("\n[核心依赖]")
    for package, info in report["core_dependencies"].items():
        msg = info["message"]
        msg = msg.replace("✓", "[OK]").replace("❌", "[X]").replace("⚠️", "[!]")
        print(msg)
    
    # 可选依赖
    print("\n[可选依赖]")
    for package, info in report["optional_dependencies"].items():
        msg = info["message"]
        msg = msg.replace("✓", "[OK]").replace("❌", "[X]").replace("⚠️", "[!]").replace("○", "[o]")
        print(msg)
    
    # 总结
    print("\n" + "=" * 60)
    summary = report["summary"]
    
    if summary["critical_issues"] == 0:
        if summary["warnings"] == 0:
            print("[OK] 所有依赖检查通过！")
        else:
            print(f"[!] 存在 {summary['warnings']} 个警告")
    else:
        print(f"[X] 存在 {summary['critical_issues']} 个关键问题")
        print("请安装缺失的依赖或升级到所需版本")
    
    print("=" * 60)
    
    return summary["critical_issues"] == 0


def main():
    """主函数"""
    import argparse
    
    # 修复 Windows 控制台编码问题
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    
    parser = argparse.ArgumentParser(description="版本兼容性检查工具")
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出报告"
    )
    
    args = parser.parse_args()
    
    if args.json:
        import json
        report = generate_compatibility_report()
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        success = print_compatibility_report()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
