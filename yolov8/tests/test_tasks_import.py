import unittest
import sys
import os

sys.path.insert(0, os.getcwd())

class TestTasksImport(unittest.TestCase):
    def test_import_tasks(self):
        """Test importing yolov8.models.tasks"""
        try:
            from yolov8.models import tasks
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import tasks.py: {e}")
        except Exception as e:
            self.fail(f"Exception during import: {e}")

if __name__ == '__main__':
    unittest.main()
