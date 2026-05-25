# 测试运行脚本

"""
简化的测试运行脚本，无需pytest
使用Python内置的unittest运行测试
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import unittest

def run_all_tests():
    """运行所有测试"""
    
    # 发现并运行所有测试
    loader = unittest.TestLoader()
    start_dir = project_root / 'yolov8' / 'tests'
    
    if not start_dir.exists():
        print(f"错误: 测试目录不存在: {start_dir}")
        return False
    
    suite = loader.discover(start_dir, pattern='test_*.py')
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印摘要
    print("\n" + "=" * 70)
    print("测试摘要:")
    print(f"  运行测试数: {result.testsRun}")
    print(f"  成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    print("=" * 70)
    
    return result.wasSuccessful()

def run_specific_test(test_module):
    """运行特定测试模块"""
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(f'yolov8.tests.{test_module}')
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()

if __name__ == '__main__':
    if len(sys.argv) > 1:
        # 运行指定的测试模块
        test_module = sys.argv[1]
        print(f"运行测试模块: {test_module}")
        success = run_specific_test(test_module)
    else:
        # 运行所有测试
        print("运行所有测试...")
        success = run_all_tests()
    
    sys.exit(0 if success else 1)
