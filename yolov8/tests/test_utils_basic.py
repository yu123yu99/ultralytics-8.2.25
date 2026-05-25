import unittest
import os
import sys
import shutil
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, os.getcwd())

from yolov8.utils.common.env_config import ConfigManager
from yolov8.utils.common.file import ensure_dir_exists, calculate_file_hash

class TestUtils(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("test_temp_utils")
        ensure_dir_exists(self.test_dir)
        self.config_path = self.test_dir / "test_config.yaml"
        # 强制重置 ConfigManager 单例并指定测试文件
        ConfigManager._instance = None
        ConfigManager._config = None
        self.cm = ConfigManager(str(self.config_path))

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_config_manager(self):
        """Test ConfigManager singleton and IO"""
        cm = self.cm
        cm.set("test.key", "value")
        self.assertTrue(cm.save())
        
        # Verify persistence and singleton (reset instance to force reload from disk for cm2)
        ConfigManager._instance = None
        cm2 = ConfigManager(str(self.config_path))
        self.assertEqual(cm2.get("test.key"), "value")
        
        # Verify reload
        with open(self.config_path, "w") as f:
            f.write("test:\n  key: new_value\n")
        
        # 重新初始化以消除之前的缓存干扰制造
        ConfigManager._instance = None
        cm = ConfigManager(str(self.config_path))
        cm.reload()
        self.assertEqual(cm.get("test.key"), "new_value")

    def test_file_utils(self):
        """Test file utility functions"""
        fpath = self.test_dir / "test_file.txt"
        fpath.write_text("hello world")
        self.assertTrue(fpath.exists())
        self.assertIsNotNone(calculate_file_hash(fpath))

if __name__ == '__main__':
    unittest.main()
