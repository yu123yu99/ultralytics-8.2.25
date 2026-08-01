#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本号自动更新脚本
支持 major/minor/patch 递增，自动更新 version.py 和 CHANGELOG.md
"""
import re
import argparse
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
VERSION_FILE = PROJECT_ROOT / "yolov8" / "version.py"
CHANGELOG_FILE = PROJECT_ROOT / "CHANGELOG.md"


def parse_current_version() -> Tuple[int, int, int, Optional[str]]:
    """
    从 version.py 解析当前版本号
    
    Returns:
        (major, minor, patch, prerelease)
    """
    content = VERSION_FILE.read_text(encoding="utf-8")
    
    # 匹配 __version__ = "x.y.z" 或 "x.y.z-alpha"
    match = re.search(r'__version__\s*=\s*["\'](\d+)\.(\d+)\.(\d+)(?:-([^"\']+))?["\']', content)
    if not match:
        raise ValueError("无法从 version.py 解析版本号")
    
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    prerelease = match.group(4) if match.group(4) else None
    
    return major, minor, patch, prerelease


def bump_version(bump_type: str, prerelease: Optional[str] = None) -> str:
    """
    递增版本号
    
    Args:
        bump_type: 'major', 'minor', 'patch'
        prerelease: 预发布标识 (如 'alpha', 'beta', 'rc1')
        
    Returns:
        新版本号字符串
    """
    major, minor, patch, _ = parse_current_version()
    
    if bump_type == "major":
        major += 1
        minor = 0
        patch = 0
    elif bump_type == "minor":
        minor += 1
        patch = 0
    elif bump_type == "patch":
        patch += 1
    else:
        raise ValueError(f"无效的递增类型: {bump_type}")
    
    new_version = f"{major}.{minor}.{patch}"
    if prerelease:
        new_version += f"-{prerelease}"
    
    return new_version


def update_version_file(new_version: str):
    """更新 version.py"""
    match = re.fullmatch(
        r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
        r"(?:-([a-zA-Z0-9.-]+))?",
        new_version,
    )
    if not match:
        raise ValueError(f"无效的版本号格式: {new_version}")

    content = VERSION_FILE.read_text(encoding="utf-8")

    # 更新 __version__
    content, version_count = re.subn(
        r'(__version__\s*=\s*["\'])[^"\']+(["\'])',
        rf'\g<1>{new_version}\g<2>',
        content,
    )

    # 更新 __version_info__
    version_info = tuple(int(match.group(index)) for index in range(1, 4))
    content, version_info_count = re.subn(
        r"(__version_info__\s*=\s*)\([^)]*\)",
        rf"\g<1>{version_info}",
        content,
    )

    # 更新 __release_date__
    today = datetime.now().strftime("%Y-%m-%d")
    content, release_date_count = re.subn(
        r'(__release_date__\s*=\s*["\'])[^"\']+(["\'])',
        rf'\g<1>{today}\g<2>',
        content,
    )

    updated_fields = {
        "__version__": version_count,
        "__version_info__": version_info_count,
        "__release_date__": release_date_count,
    }
    invalid_fields = [
        name for name, replacement_count in updated_fields.items()
        if replacement_count != 1
    ]
    if invalid_fields:
        joined = ", ".join(invalid_fields)
        raise ValueError(f"版本文件字段缺失或重复: {joined}")

    VERSION_FILE.write_text(content, encoding="utf-8")
    print(f"✓ 已更新 {VERSION_FILE.relative_to(PROJECT_ROOT)}")


def update_changelog(new_version: str, changes: Optional[str] = None):
    """
    更新 CHANGELOG.md
    
    Args:
        new_version: 新版本号
        changes: 变更描述（可选）
    """
    content = CHANGELOG_FILE.read_text(encoding="utf-8")
    
    today = datetime.now().strftime("%Y-%m-%d")
    
    # 准备新版本条目
    new_entry = f"""
## [{new_version}] - {today}

### Added
- 

### Changed
- 

### Fixed
- 

"""
    
    if changes:
        new_entry += f"\n{changes}\n"
    
    # 在 [Unreleased] 后插入新版本
    content = re.sub(
        r'(## \[Unreleased\].*?\n)',
        rf'\1{new_entry}',
        content,
        flags=re.DOTALL
    )
    
    CHANGELOG_FILE.write_text(content, encoding="utf-8")
    print(f"✓ 已更新 {CHANGELOG_FILE.relative_to(PROJECT_ROOT)}")


def create_git_tag(version: str, dry_run: bool = False):
    """
    创建 Git 标签
    
    Args:
        version: 版本号
        dry_run: 仅显示命令，不实际执行
    """
    import subprocess
    
    tag_name = f"v{version}"
    message = f"Release version {version}"
    version_file = str(VERSION_FILE.relative_to(PROJECT_ROOT))
    changelog_file = str(CHANGELOG_FILE.relative_to(PROJECT_ROOT))
    
    commands = [
        ["git", "add", version_file, changelog_file],
        ["git", "commit", "-m", f"Bump version to {version}"],
        ["git", "tag", "-a", tag_name, "-m", message],
    ]
    
    for cmd in commands:
        print(f"{'[DRY RUN] ' if dry_run else ''}$ {subprocess.list2cmdline(cmd)}")
        if not dry_run:
            try:
                subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
            except subprocess.CalledProcessError as e:
                print(f"⚠️ 命令执行失败: {e}")
                return
    
    if not dry_run:
        print(f"\n✓ Git 标签 {tag_name} 创建成功")
        print(f"推送到远程: git push origin {tag_name}")


def main():
    parser = argparse.ArgumentParser(description="自动递增版本号")
    parser.add_argument(
        "bump_type",
        choices=["major", "minor", "patch"],
        help="版本递增类型: major (x.0.0), minor (x.y.0), patch (x.y.z)"
    )
    parser.add_argument(
        "--prerelease",
        type=str,
        help="预发布标识 (如 alpha, beta, rc1)"
    )
    parser.add_argument(
        "--changes",
        type=str,
        help="变更描述（添加到 CHANGELOG）"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅显示将要执行的操作，不实际修改文件"
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="不创建 Git 标签"
    )
    
    args = parser.parse_args()
    
    # 解析当前版本
    current_major, current_minor, current_patch, current_pre = parse_current_version()
    current_version = f"{current_major}.{current_minor}.{current_patch}"
    if current_pre:
        current_version += f"-{current_pre}"
    
    print(f"当前版本: {current_version}")
    
    # 计算新版本
    new_version = bump_version(args.bump_type, args.prerelease)
    print(f"新版本: {new_version}")
    
    if args.dry_run:
        print("\n[DRY RUN] 将执行以下操作:")
        print(f"  1. 更新 {VERSION_FILE.name}")
        print(f"  2. 更新 {CHANGELOG_FILE.name}")
        if not args.no_git:
            print(f"  3. 创建 Git 标签 v{new_version}")
        return
    
    # 确认
    confirm = input(f"\n是否将版本从 {current_version} 更新到 {new_version}? (y/N): ")
    if confirm.lower() != 'y':
        print("已取消")
        return
    
    # 更新文件
    update_version_file(new_version)
    update_changelog(new_version, args.changes)
    
    # 创建 Git 标签
    if not args.no_git:
        create_git_tag(new_version, dry_run=False)
    
    print(f"\n✅ 版本已成功更新到 {new_version}")


if __name__ == "__main__":
    main()
