#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
带覆盖率的测试运行器
运行测试并生成覆盖率报告
"""
import sys
import subprocess
from pathlib import Path

def run_tests_with_coverage():
    """运行测试并生成覆盖率报告"""
    project_root = Path(__file__).parent.parent
    
    print("=" * 80)
    print("运行测试并生成覆盖率报告")
    print("=" * 80)
    print()
    
    # 运行测试并收集覆盖率
    print("步骤1: 运行测试并收集覆盖率数据...")
    result = subprocess.run([
        sys.executable, '-m', 'coverage', 'run',
        '--source', str(project_root),
        '--rcfile', str(Path(__file__).parent / '.coveragerc'),
        str(Path(__file__).parent / 'run_all_tests.py')
    ], cwd=project_root)
    
    if result.returncode != 0:
        print("❌ 测试运行失败")
        return result.returncode
    
    print("\n步骤2: 生成覆盖率报告...")
    
    # 生成文本报告
    subprocess.run([
        sys.executable, '-m', 'coverage', 'report',
        '--rcfile', str(Path(__file__).parent / '.coveragerc')
    ], cwd=project_root)
    
    # 生成HTML报告
    subprocess.run([
        sys.executable, '-m', 'coverage', 'html',
        '--rcfile', str(Path(__file__).parent / '.coveragerc')
    ], cwd=project_root)
    
    print("\n✅ 覆盖率报告已生成")
    print(f"HTML报告位置: {Path(__file__).parent / 'coverage_html' / 'index.html'}")
    
    return 0


if __name__ == '__main__':
    sys.exit(run_tests_with_coverage())
