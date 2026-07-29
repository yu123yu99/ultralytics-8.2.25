#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在线更新检查器
检查 GitHub Releases 获取最新版本并提供更新通知
"""
import sys
import json
import urllib.request
import urllib.error
from typing import Dict, Optional, Tuple
from pathlib import Path
import logging

from yolov8.utils.common.http_utils import build_http_request, open_http_url

try:
    from yolov8.version import __version__, parse_version, compare_versions
except ImportError:
    __version__ = "1.0.0"
    def parse_version(v): return v
    def compare_versions(v1, op, v2): return False

logger = logging.getLogger(__name__)

# GitHub API 配置
GITHUB_API_URL = "https://api.github.com/repos/{owner}/{repo}/releases/latest"
GITHUB_REPO_OWNER = "ultralytics"  # 替换为实际仓库所有者
GITHUB_REPO_NAME = "ultralytics"  # 替换为实际仓库名

# 缓存配置
CACHE_DIR = Path.home() / ".cache" / "yolov8"
CACHE_FILE = CACHE_DIR / "update_check_cache.json"
CACHE_DURATION_HOURS = 24  # 缓存有效期


def get_latest_release() -> Optional[Dict]:
    """
    从 GitHub API 获取最新 Release 信息
    
    Returns:
        Release 信息字典，失败返回 None
    """
    url = GITHUB_API_URL.format(
        owner=GITHUB_REPO_OWNER,
        repo=GITHUB_REPO_NAME
    )
    
    try:
        req = build_http_request(url)
        req.add_header("Accept", "application/vnd.github.v3+json")
        
        with open_http_url(req, timeout=5) as response:
            data = json.loads(response.read().decode('utf-8'))
            return data
    
    except urllib.error.HTTPError as e:
        logger.debug(f"HTTP 错误: {e.code} - {e.reason}")
        return None
    except urllib.error.URLError as e:
        logger.debug(f"网络错误: {e.reason}")
        return None
    except Exception as e:
        logger.debug(f"获取最新版本失败: {e}")
        return None


def parse_release_info(release_data: Dict) -> Tuple[str, str, str]:
    """
    解析 Release 信息
    
    Args:
        release_data: GitHub Release API 返回的数据
        
    Returns:
        (version, release_url, release_notes)
    """
    tag_name = release_data.get("tag_name", "")
    # 移除 'v' 前缀
    version = tag_name.lstrip('v')
    
    release_url = release_data.get("html_url", "")
    release_notes = release_data.get("body", "")
    
    return version, release_url, release_notes


def save_cache(data: Dict):
    """保存缓存到文件"""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.debug(f"缓存保存失败: {e}")


def load_cache() -> Optional[Dict]:
    """从文件加载缓存"""
    try:
        if not CACHE_FILE.exists():
            return None
        
        import time
        
        # 检查缓存是否过期
        cache_age_hours = (time.time() - CACHE_FILE.stat().st_mtime) / 3600
        if cache_age_hours > CACHE_DURATION_HOURS:
            return None
        
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    except Exception as e:
        logger.debug(f"缓存加载失败: {e}")
        return None


def check_for_updates(use_cache: bool = True) -> Dict:
    """
    检查更新
    
    Args:
        use_cache: 是否使用缓存
        
    Returns:
        更新信息字典
    """
    result = {
        "current_version": __version__,
        "latest_version": None,
        "update_available": False,
        "release_url": None,
        "release_notes": None,
        "error": None,
    }
    
    # 尝试从缓存加载
    if use_cache:
        cached = load_cache()
        if cached:
            logger.debug("使用缓存的更新信息")
            return cached
    
    # 获取最新版本
    release_data = get_latest_release()
    
    if not release_data:
        result["error"] = "无法连接到 GitHub API"
        return result
    
    # 解析版本信息
    latest_version, release_url, release_notes = parse_release_info(release_data)
    
    result["latest_version"] = latest_version
    result["release_url"] = release_url
    result["release_notes"] = release_notes
    
    # 比较版本
    try:
        current_ver = parse_version(__version__)
        latest_ver = parse_version(latest_version)
        
        # 简单字符串比较（如果 parse_version 不可用）
        if isinstance(current_ver, str) and isinstance(latest_ver, str):
            result["update_available"] = latest_version != __version__
        else:
            result["update_available"] = compare_versions(
                latest_version, ">", __version__
            )
    except Exception as e:
        logger.debug(f"版本比较失败: {e}")
        result["error"] = f"版本比较失败: {e}"
    
    # 保存到缓存
    if use_cache:
        save_cache(result)
    
    return result


def notify_update(update_info: Dict):
    """
    显示更新通知
    
    Args:
        update_info: 更新信息字典
    """
    if update_info.get("error"):
        print(f"⚠️ 更新检查失败: {update_info['error']}")
        return
    
    current = update_info["current_version"]
    latest = update_info["latest_version"]
    
    if update_info["update_available"]:
        print(f"""
╔═══════════════════════════════════════════════════════════╗
║              🎉 YOLOv8 新版本可用！                       ║
╠═══════════════════════════════════════════════════════════╣
║  当前版本: {current:<45} ║
║  最新版本: {latest:<45} ║
╠═══════════════════════════════════════════════════════════╣
║  下载地址:                                                ║
║  {update_info['release_url']:<55} ║
╚═══════════════════════════════════════════════════════════╝
""")
        
        # 显示发布说明（前 200 字符）
        if update_info["release_notes"]:
            notes = update_info["release_notes"][:200]
            if len(update_info["release_notes"]) > 200:
                notes += "..."
            print(f"发布说明:\n{notes}\n")
    
    else:
        print(f"✓ 已是最新版本: {current}")


def auto_check_updates(silent: bool = False) -> bool:
    """
    自动检查更新（后台）
    
    Args:
        silent: 静默模式，仅在有更新时通知
        
    Returns:
        是否有更新可用
    """
    update_info = check_for_updates(use_cache=True)
    
    if not silent or update_info["update_available"]:
        notify_update(update_info)
    
    return update_info["update_available"]


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="检查 YOLOv8 更新")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="不使用缓存，强制检查最新版本"
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="静默模式，仅在有更新时显示"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出"
    )
    
    args = parser.parse_args()
    
    # 检查更新
    update_info = check_for_updates(use_cache=not args.no_cache)
    
    if args.json:
        print(json.dumps(update_info, indent=2, ensure_ascii=False))
    else:
        if not args.silent or update_info["update_available"]:
            notify_update(update_info)
    
    # 返回退出码
    sys.exit(0 if not update_info.get("error") else 1)


if __name__ == "__main__":
    main()
