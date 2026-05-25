#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
边缘部署器集成测试
测试边缘部署功能
"""
import unittest
import os
import sys
import tempfile
import shutil
from pathlib import Path
import logging

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from deployment.deployer import UnifiedEdgeDeployer
    DEPLOYER_AVAILABLE = True
except ImportError:
    DEPLOYER_AVAILABLE = False


@unittest.skipIf(not DEPLOYER_AVAILABLE, "边缘部署器模块不可用")
class TestUnifiedEdgeDeployer(unittest.TestCase):
    """边缘部署器测试类"""
    
    @classmethod
    def setUpClass(cls):
        """类级别设置"""
        cls.logger = logging.getLogger('test')
        cls.logger.setLevel(logging.INFO)
        
        # 查找配置文件
        config_paths = ['config.yaml']
        cls.config_path = None
        for path in config_paths:
            if os.path.exists(path):
                cls.config_path = path
                break
    
    def setUp(self):
        """测试前准备"""
        if self.config_path is None:
            self.skipTest("配置文件不存在")
        
        # 创建临时目录用于测试
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理"""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_deployer_initialization(self):
        """测试部署器初始化"""
        deployer = UnifiedEdgeDeployer(
            self.config_path,
            auto_detect=False,  # 禁用自动检测以加快测试
            validate_config=False  # 禁用配置验证以加快测试
        )
        self.assertIsNotNone(deployer)
        self.assertIsNotNone(deployer.config_manager)
    
    def test_deployer_initialization_with_auto_detect(self):
        """测试部署器初始化（启用自动检测）"""
        deployer = UnifiedEdgeDeployer(
            self.config_path,
            auto_detect=True,
            validate_config=False
        )
        self.assertIsNotNone(deployer)
        # 检查是否设置了auto_detect
        self.assertIsInstance(deployer.auto_detect, bool)
    
    def test_load_deployment_config(self):
        """测试加载部署配置"""
        deployer = UnifiedEdgeDeployer(
            self.config_path,
            auto_detect=False,
            validate_config=False
        )
        
        # 检查配置是否加载
        self.assertIsNotNone(deployer.target_platform)
        self.assertIsNotNone(deployer.quantization)
        self.assertIsNotNone(deployer.package_name)
    
    def test_get_auto_detect_setting(self):
        """测试获取自动检测设置"""
        deployer = UnifiedEdgeDeployer(
            self.config_path,
            auto_detect=None,  # 从配置读取
            validate_config=False
        )
        
        # 检查是否获取了设置
        self.assertIsInstance(deployer.auto_detect, bool)
    
    def test_validate_deployment_package(self):
        """测试部署包验证"""
        deployer = UnifiedEdgeDeployer(
            self.config_path,
            auto_detect=False,
            validate_config=False
        )
        
        # 创建一个假的部署包目录结构
        fake_package = (Path(self.temp_dir) / 'fake_package')
        os.makedirs(fake_package, exist_ok=True)
        os.makedirs((Path(fake_package) / 'models'), exist_ok=True)
        os.makedirs((Path(fake_package) / 'scripts'), exist_ok=True)
        os.makedirs((Path(fake_package) / 'configs'), exist_ok=True)
        
        # 创建假的模型文件
        fake_model = Path(fake_package) / 'models' / 'model.pt'
        with open(fake_model, 'w') as f:
            f.write('fake model')
        
        # 验证部署包
        result = deployer.validate_deployment_package(fake_package)
        
        self.assertIsInstance(result, dict)
        self.assertIn('valid', result)
        self.assertIn('issues', result)
        self.assertIn('critical_issues', result)


if __name__ == '__main__':
    unittest.main()
