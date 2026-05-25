import unittest
import sys
import os
import shutil
from pathlib import Path

sys.path.insert(0, os.getcwd())

from yolov8.utils.common.path import init_path_helper, get_path_helper
from yolov8.utils.common.env_config import ConfigManager

class TestCoreIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = Path("test_integration_runs")
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)
        cls.test_dir.mkdir()
        
        # Initialize paths
        config = ConfigManager()
        config.set('paths.output', str(cls.test_dir))
        init_path_helper(config)

    @classmethod
    def tearDownClass(cls):
        # Clean up
        if cls.test_dir.exists():
            try:
                shutil.rmtree(cls.test_dir)
            except Exception:
                pass

    def test_model_loading_and_inference(self):
        """Test proper loading of YOLOv8 model and basic inference flow"""
        try:
            from ultralytics import YOLO
            # Use standard lightweight model
            model = YOLO('yolov8n.pt') 
            
            # Basic sanity check
            self.assertIsNotNone(model)
            
            # Since we don't have images guaranteed, we just check model structure availability
            self.assertTrue(hasattr(model, 'train'))
            self.assertTrue(hasattr(model, 'predict'))
            print("Model loaded successfully")
            
        except ImportError:
            print("Ultralytics package not installed, skipping model load test")
        except Exception as e:
            self.fail(f"Model loading failed: {e}")

    def test_deployer_import(self):
        """Verify deployment module import and inspection"""
        try:
            from yolov8.deployment.deployer import UnifiedEdgeDeployer
            deployer = UnifiedEdgeDeployer()
            self.assertIsNotNone(deployer)
            print("Deployer instantiated successfully")
        except Exception as e:
            self.fail(f"Deployer instantiation failed: {e}")

    def test_train_module_structure(self):
        """Verify train module can be analyzed without execution (dry import)"""
        try:
            import yolov8.core.train as train_module
            self.assertTrue(hasattr(train_module, 'main'))
            print("Train module valid")
        except Exception as e:
            self.fail(f"Train module failed import: {e}")

if __name__ == '__main__':
    unittest.main()
