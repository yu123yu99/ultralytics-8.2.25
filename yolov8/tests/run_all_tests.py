#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试运行器
运行所有测试并生成报告
"""
import unittest
import sys
import os
from pathlib import Path
import time
from io import StringIO

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入所有测试模块
def load_tests():
    """加载所有测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 获取项目根目录
    project_root = Path(__file__).parent.parent
    test_assets_dir = Path(__file__).parent
    
    # 单元测试
    unit_tests_dir = test_assets_dir / 'unit_tests'
    if unit_tests_dir.exists():
        test_files = list(unit_tests_dir.glob('test_*.py'))
        for test_file in test_files:
            try:
                # 使用importlib加载模块
                import importlib.util
                spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    # 设置模块的__file__属性
                    module.__file__ = str(test_file)
                    spec.loader.exec_module(module)
                    # 加载模块中的测试
                    try:
                        module_suite = loader.loadTestsFromModule(module)
                        if module_suite.countTestCases() > 0:
                            suite.addTest(module_suite)
                    except Exception as e:
                        print(f"警告: 无法从模块加载测试 {test_file}: {e}")
            except Exception as e:
                print(f"警告: 无法加载测试文件 {test_file}: {e}")
    
    # 集成测试
    integration_tests_dir = test_assets_dir / 'integration_tests'
    if integration_tests_dir.exists():
        test_files = list(integration_tests_dir.glob('test_*.py'))
        for test_file in test_files:
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    module.__file__ = str(test_file)
                    spec.loader.exec_module(module)
                    try:
                        module_suite = loader.loadTestsFromModule(module)
                        if module_suite.countTestCases() > 0:
                            suite.addTest(module_suite)
                    except Exception as e:
                        print(f"警告: 无法从模块加载测试 {test_file}: {e}")
            except Exception as e:
                print(f"警告: 无法加载测试文件 {test_file}: {e}")
    
    # 工作流测试
    workflow_tests_dir = test_assets_dir / 'workflow_tests'
    if workflow_tests_dir.exists():
        test_files = list(workflow_tests_dir.glob('test_*.py'))
        for test_file in test_files:
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    module.__file__ = str(test_file)
                    spec.loader.exec_module(module)
                    try:
                        module_suite = loader.loadTestsFromModule(module)
                        if module_suite.countTestCases() > 0:
                            suite.addTest(module_suite)
                    except Exception as e:
                        print(f"警告: 无法从模块加载测试 {test_file}: {e}")
            except Exception as e:
                print(f"警告: 无法加载测试文件 {test_file}: {e}")
    
    # 性能测试
    performance_tests_dir = test_assets_dir / 'performance_tests'
    if performance_tests_dir.exists():
        test_files = list(performance_tests_dir.glob('test_*.py'))
        for test_file in test_files:
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    module.__file__ = str(test_file)
                    spec.loader.exec_module(module)
                    try:
                        module_suite = loader.loadTestsFromModule(module)
                        if module_suite.countTestCases() > 0:
                            suite.addTest(module_suite)
                    except Exception as e:
                        print(f"警告: 无法从模块加载测试 {test_file}: {e}")
            except Exception as e:
                print(f"警告: 无法加载测试文件 {test_file}: {e}")
    
    return suite


# 移除自定义结果收集器，使用标准结果


def run_tests():
    """运行所有测试"""
    print("=" * 80)
    print("YOLOv8 项目测试套件")
    print("=" * 80)
    print()
    
    # 加载测试
    suite = load_tests()
    
    # 计算测试数量
    test_count = suite.countTestCases()
    if test_count == 0:
        print("❌ 未找到任何测试")
        return False
    
    print(f"发现 {test_count} 个测试用例")
    print()
    
    # 运行测试
    stream = StringIO()
    # 使用标准测试运行器，然后手动收集结果
    runner = unittest.TextTestRunner(
        stream=stream,
        verbosity=2
    )
    
    start_time = time.time()
    result = runner.run(suite)
    elapsed_time = time.time() - start_time
    
    # 输出结果
    print(stream.getvalue())
    
    # 生成摘要报告
    print("=" * 80)
    print("测试摘要报告")
    print("=" * 80)
    print(f"总测试数: {result.testsRun}")
    print(f"通过: {result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print(f"跳过: {len(result.skipped)}")
    print(f"耗时: {elapsed_time:.2f} 秒")
    print()
    
    # 详细失败信息
    if result.failures:
        print("=" * 80)
        print("失败的测试:")
        print("=" * 80)
        for test, traceback in result.failures:
            print(f"\n❌ {test}")
            print(f"   错误信息: {traceback.split(chr(10))[-2] if traceback else 'Unknown'}")
    
    if result.errors:
        print("=" * 80)
        print("错误的测试:")
        print("=" * 80)
        for test, traceback in result.errors:
            print(f"\n❌ {test}")
            print(f"   错误信息: {traceback.split(chr(10))[-2] if traceback else 'Unknown'}")
    
    if result.skipped:
        print("=" * 80)
        print("跳过的测试:")
        print("=" * 80)
        for test, reason in result.skipped:
            print(f"\n⏭️  {test}")
            print(f"   原因: {reason}")
    
    # 返回是否全部通过
    success = len(result.failures) == 0 and len(result.errors) == 0
    if success:
        print("\n✅ 所有测试通过！")
    else:
        print(f"\n❌ 有 {len(result.failures) + len(result.errors)} 个测试失败")
    
    return success


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
