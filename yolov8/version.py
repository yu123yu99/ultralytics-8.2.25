#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 项目版本管理模块
提供语义化版本号和版本比较工具
"""
import re
from typing import Optional
from dataclasses import dataclass

# === 版本号定义 ===
__version__ = "1.0.1-rc.1"
__version_info__ = (1, 0, 1)
__release_date__ = "2026-07-30"
__codename__ = "Industrial"

# 完整版本标识
VERSION = __version__
VERSION_INFO = __version_info__


@dataclass(frozen=True)
class SemanticVersion:
    """语义化版本号"""
    major: int
    minor: int
    patch: int
    prerelease: Optional[str] = None
    build: Optional[str] = None

    def __str__(self) -> str:
        version = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            version += f"-{self.prerelease}"
        if self.build:
            version += f"+{self.build}"
        return version

    def __lt__(self, other: "SemanticVersion") -> bool:
        return self.to_tuple() < other.to_tuple()

    def __le__(self, other: "SemanticVersion") -> bool:
        return self.to_tuple() <= other.to_tuple()

    def __gt__(self, other: "SemanticVersion") -> bool:
        return self.to_tuple() > other.to_tuple()

    def __ge__(self, other: "SemanticVersion") -> bool:
        return self.to_tuple() >= other.to_tuple()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemanticVersion):
            return False
        return self.to_tuple() == other.to_tuple()

    def __hash__(self) -> int:
        return hash(self.to_tuple())

    def to_tuple(self) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
        if self.prerelease is None:
            return (self.major, self.minor, self.patch, 1, ())
        identifiers = tuple(
            (0, int(part)) if part.isdigit() else (1, part)
            for part in self.prerelease.split(".")
        )
        return (self.major, self.minor, self.patch, 0, identifiers)


def parse_version(version_string: str) -> SemanticVersion:
    """
    解析版本号字符串

    Args:
        version_string: 版本号字符串，如 "1.2.3", "1.2.3-beta.1", "1.2.3+build.123"

    Returns:
        SemanticVersion 对象

    Raises:
        ValueError: 如果版本号格式无效
    """
    # 正则匹配语义化版本
    pattern = r'^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([a-zA-Z0-9.-]+))?(?:\+([a-zA-Z0-9.-]+))?$'
    match = re.match(pattern, version_string.strip())
    
    if not match:
        raise ValueError(f"无效的版本号格式: {version_string}")

    prerelease = match.group(4)
    if prerelease and any(
        not part or (part.isdigit() and len(part) > 1 and part.startswith("0"))
        for part in prerelease.split(".")
    ):
        raise ValueError(f"无效的版本号格式: {version_string}")

    return SemanticVersion(
        major=int(match.group(1)),
        minor=int(match.group(2)),
        patch=int(match.group(3)),
        prerelease=prerelease,
        build=match.group(5),
    )


def compare_versions(v1: str, v2: str) -> int:
    """
    比较两个版本号

    Args:
        v1: 版本号1
        v2: 版本号2

    Returns:
        -1 如果 v1 < v2
        0 如果 v1 == v2
        1 如果 v1 > v2
    """
    ver1 = parse_version(v1)
    ver2 = parse_version(v2)

    if ver1 < ver2:
        return -1
    elif ver1 > ver2:
        return 1
    else:
        return 0


def is_compatible(required: str, current: str) -> bool:
    """
    检查版本兼容性（主版本号相同视为兼容）

    Args:
        required: 要求的版本号
        current: 当前版本号

    Returns:
        是否兼容
    """
    req = parse_version(required)
    cur = parse_version(current)
    return req.major == cur.major and cur >= req


def get_version() -> str:
    """获取当前版本号"""
    return __version__


def get_version_info() -> dict:
    """获取完整版本信息"""
    return {
        "version": __version__,
        "version_info": __version_info__,
        "release_date": __release_date__,
        "codename": __codename__,
    }


def check_update(latest_version: str) -> dict:
    """
    检查是否有更新

    Args:
        latest_version: 最新版本号

    Returns:
        更新信息字典
    """
    current = parse_version(__version__)
    latest = parse_version(latest_version)

    return {
        "current_version": __version__,
        "latest_version": latest_version,
        "update_available": latest > current,
        "update_type": _determine_update_type(current, latest) if latest > current else None,
    }


def _determine_update_type(current: SemanticVersion, latest: SemanticVersion) -> str:
    """确定更新类型"""
    if latest.major > current.major:
        return "major"
    elif latest.minor > current.minor:
        return "minor"
    else:
        return "patch"


if __name__ == "__main__":
    # 测试代码
    print(f"当前版本: {get_version()}")
    print(f"版本信息: {get_version_info()}")

    # 测试版本解析
    versions = ["1.0.0", "1.2.3", "1.2.3-beta.1", "1.2.3+build.123"]
    for v in versions:
        parsed = parse_version(v)
        print(f"解析 {v}: {parsed}")

    # 测试版本比较
    print(f"\n比较 1.0.0 和 1.2.0: {compare_versions('1.0.0', '1.2.0')}")
    print(f"比较 2.0.0 和 1.9.9: {compare_versions('2.0.0', '1.9.9')}")

    # 测试兼容性
    print(f"\n1.0.0 与 1.2.0 兼容: {is_compatible('1.0.0', '1.2.0')}")
    print(f"2.0.0 与 1.9.9 兼容: {is_compatible('2.0.0', '1.9.9')}")
