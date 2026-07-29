import unittest
import sys
import os
from importlib import import_module

sys.path.insert(0, os.getcwd())

class TestTasksImport(unittest.TestCase):
    def test_import_tasks(self):
        """Test importing yolov8.models.tasks"""
        try:
            tasks = import_module("yolov8.models.tasks")
            self.assertIsNotNone(tasks)
        except ImportError as e:
            self.fail(f"Failed to import tasks.py: {e}")
        except Exception as e:
            self.fail(f"Exception during import: {e}")

if __name__ == '__main__':
    unittest.main()
