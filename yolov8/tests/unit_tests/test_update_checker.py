#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在线更新检查器单元测试
"""
import unittest
from unittest.mock import patch, MagicMock, mock_open
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.update_checker import (
    get_latest_release,
    parse_release_info,
    check_for_updates,
    save_cache,
    load_cache
)


class TestParseReleaseInfo(unittest.TestCase):
    """Release信息解析测试"""
    
    def test_parse_release_with_v_prefix(self):
        """测试解析带v前缀的版本"""
        release_data = {
            "tag_name": "v1.2.3",
            "html_url": "https://github.com/test/repo/releases/tag/v1.2.3",
            "body": "Release notes"
        }
        version, url, notes = parse_release_info(release_data)
        self.assertEqual(version, "1.2.3")  # v前缀被移除
        self.assertEqual(url, "https://github.com/test/repo/releases/tag/v1.2.3")
        self.assertEqual(notes, "Release notes")
    
    def test_parse_release_without_v_prefix(self):
        """测试解析不带v前缀的版本"""
        release_data = {
            "tag_name": "2.0.0",
            "html_url": "https://github.com/test/repo",
            "body": "Major release"
        }
        version, url, notes = parse_release_info(release_data)
        self.assertEqual(version, "2.0.0")
        self.assertEqual(url, "https://github.com/test/repo")
        self.assertEqual(notes, "Major release")
    
    def test_parse_release_with_empty_body(self):
        """测试解析空发布说明"""
        release_data = {
            "tag_name": "v1.0.0",
            "html_url": "https://github.com/test/repo",
            "body": ""
        }
        version, url, notes = parse_release_info(release_data)
        self.assertEqual(version, "1.0.0")
        self.assertEqual(notes, "")


class TestGetLatestRelease(unittest.TestCase):
    """获取最新Release测试"""
    
    @patch('urllib.request.urlopen')
    def test_get_latest_release_success(self, mock_urlopen):
        """测试成功获取最新版本"""
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({
            "tag_name": "v1.5.0",
            "html_url": "https://github.com/test/repo",
            "body": "New features"
        }).encode('utf-8')
        mock_urlopen.return_value.__enter__.return_value = mock_response
        
        result = get_latest_release()
        self.assertIsNotNone(result)
        self.assertEqual(result["tag_name"], "v1.5.0")
    
    @patch('urllib.request.urlopen')
    def test_get_latest_release_network_error(self, mock_urlopen):
        """测试网络错误"""
        from urllib.error import URLError
        mock_urlopen.side_effect = URLError("Network error")
        
        result = get_latest_release()
        self.assertIsNone(result)
    
    @patch('urllib.request.urlopen')
    def test_get_latest_release_http_error(self, mock_urlopen):
        """测试HTTP错误"""
        from urllib.error import HTTPError
        mock_urlopen.side_effect = HTTPError(
            None, 404, "Not Found", None, None
        )
        
        result = get_latest_release()
        self.assertIsNone(result)


class TestCacheOperations(unittest.TestCase):
    """缓存操作测试"""
    
    @patch('pathlib.Path.mkdir')
    @patch('builtins.open', new_callable=mock_open)
    def test_save_cache(self, mock_file, mock_mkdir):
        """测试保存缓存"""
        test_data = {
            "current_version": "1.0.0",
            "latest_version": "1.1.0",
            "update_available": True
        }
        
        save_cache(test_data)
        
        # 验证文件被打开写入
        mock_file.assert_called_once()
        handle = mock_file()
        written_data = ''.join(call.args[0] for call in handle.write.call_args_list)
        self.assertIn("1.0.0", written_data)
        self.assertIn("1.1.0", written_data)
    
    @patch('pathlib.Path.exists')
    def test_load_cache_file_not_exists(self, mock_exists):
        """测试缓存文件不存在"""
        mock_exists.return_value = False
        
        result = load_cache()
        self.assertIsNone(result)
    
    @patch('pathlib.Path.stat')
    @patch('pathlib.Path.exists')
    @patch('builtins.open', new_callable=mock_open, read_data='{"version": "1.0.0"}')
    def test_load_cache_expired(self, mock_file, mock_exists, mock_stat):
        """测试缓存过期"""
        import time
        mock_exists.return_value = True
        
        # 模拟超过24小时的缓存
        mock_stat_result = MagicMock()
        mock_stat_result.st_mtime = time.time() - (25 * 3600)  # 25小时前
        mock_stat.return_value = mock_stat_result
        
        result = load_cache()
        self.assertIsNone(result)


class TestCheckForUpdates(unittest.TestCase):
    """更新检查测试"""
    
    @patch('yolov8.utils.update_checker.compare_versions')
    @patch('yolov8.utils.update_checker.parse_version')
    @patch('yolov8.utils.update_checker.get_latest_release')
    @patch('yolov8.utils.update_checker.__version__', '1.0.0')
    def test_check_for_updates_available(self, mock_get_release, mock_parse, mock_compare):
        """测试有更新可用"""
        mock_get_release.return_value = {
            "tag_name": "v1.1.0",
            "html_url": "https://github.com/test/repo",
            "body": "New release"
        }
        mock_parse.side_effect = lambda v: v
        mock_compare.return_value = True
        
        result = check_for_updates(use_cache=False)
        
        self.assertEqual(result["current_version"], "1.0.0")
        self.assertEqual(result["latest_version"], "1.1.0")
        self.assertTrue(result["update_available"])
        self.assertEqual(result["release_url"], "https://github.com/test/repo")
    
    @patch('yolov8.utils.update_checker.get_latest_release')
    @patch('yolov8.utils.update_checker.__version__', '1.0.0')
    def test_check_for_updates_same_version(self, mock_get_release):
        """测试版本相同"""
        mock_get_release.return_value = {
            "tag_name": "v1.0.0",
            "html_url": "https://github.com/test/repo",
            "body": "Current release"
        }
        
        result = check_for_updates(use_cache=False)
        
        self.assertEqual(result["current_version"], "1.0.0")
        self.assertEqual(result["latest_version"], "1.0.0")
        self.assertFalse(result["update_available"])
    
    @patch('yolov8.utils.update_checker.get_latest_release')
    def test_check_for_updates_network_error(self, mock_get_release):
        """测试网络错误"""
        mock_get_release.return_value = None
        
        result = check_for_updates(use_cache=False)
        
        self.assertIsNone(result["latest_version"])
        self.assertFalse(result["update_available"])
        self.assertIsNotNone(result["error"])


if __name__ == '__main__':
    unittest.main()
