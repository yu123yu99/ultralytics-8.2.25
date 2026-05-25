#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版测试覆盖率运行器
支持多种覆盖率报告格式和CI/CD集成
"""

import sys
import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import Optional


def run_tests_with_coverage_enhanced(
    coverage_threshold: float = 70.0,
    generate_html: bool = True,
    generate_xml: bool = True,
    generate_json: bool = True,
    fail_under: Optional[float] = None
):
    """
    运行测试并生成增强的覆盖率报告
    
    Args:
        coverage_threshold: 覆盖率阈值（百分比）
        generate_html: 是否生成HTML报告
        generate_xml: 是否生成XML报告（用于CI/CD）
        generate_json: 是否生成JSON报告
        fail_under: 如果覆盖率低于此值则失败（None则使用coverage_threshold）
    """
    project_root = Path(__file__).parent.parent
    tests_dir = project_root / 'tests'
    
    print("=" * 80)
    print("增强版测试覆盖率分析")
    print("=" * 80)
    print()
    
    if fail_under is None:
        fail_under = coverage_threshold
    
    # 步骤1: 运行测试并收集覆盖率
    print("步骤1: 运行测试并收集覆盖率数据...")
    result = subprocess.run([
        sys.executable, '-m', 'coverage', 'run',
        '--source', str(project_root),
        '--rcfile', str(tests_dir / '.coveragerc'),
        str(tests_dir / 'run_all_tests.py')
    ], cwd=project_root, capture_output=True, text=True)
    
    if result.returncode != 0:
        print("❌ 测试运行失败")
        print(result.stdout)
        print(result.stderr)
        return result.returncode
    
    print("✓ 测试运行完成")
    print()
    
    # 步骤2: 生成文本报告
    print("步骤2: 生成覆盖率报告...")
    report_result = subprocess.run([
        sys.executable, '-m', 'coverage', 'report',
        '--rcfile', str(tests_dir / '.coveragerc'),
        '--fail-under', str(fail_under)
    ], cwd=project_root, capture_output=True, text=True)
    
    print(report_result.stdout)
    if report_result.stderr:
        print(report_result.stderr)
    
    # 步骤3: 生成HTML报告
    if generate_html:
        print("\n步骤3: 生成HTML覆盖率报告...")
        subprocess.run([
            sys.executable, '-m', 'coverage', 'html',
            '--rcfile', str(tests_dir / '.coveragerc')
        ], cwd=project_root)
        html_path = tests_dir / 'coverage_html' / 'index.html'
        print(f"✓ HTML报告已生成: {html_path}")
    
    # 步骤4: 生成XML报告（用于CI/CD）
    if generate_xml:
        print("\n步骤4: 生成XML覆盖率报告（CI/CD格式）...")
        subprocess.run([
            sys.executable, '-m', 'coverage', 'xml',
            '--rcfile', str(tests_dir / '.coveragerc'),
            '-o', str(tests_dir / 'coverage.xml')
        ], cwd=project_root)
        print(f"✓ XML报告已生成: {tests_dir / 'coverage.xml'}")
    
    # 步骤5: 生成JSON报告
    if generate_json:
        print("\n步骤5: 生成JSON覆盖率报告...")
        json_result = subprocess.run([
            sys.executable, '-m', 'coverage', 'json',
            '--rcfile', str(tests_dir / '.coveragerc'),
            '-o', str(tests_dir / 'coverage.json')
        ], cwd=project_root, capture_output=True, text=True)
        
        if json_result.returncode == 0:
            # 读取并分析JSON报告
            try:
                with open(tests_dir / 'coverage.json', 'r') as f:
                    coverage_data = json.load(f)
                
                total_coverage = coverage_data.get('totals', {}).get('percent_covered', 0)
                
                print(f"✓ JSON报告已生成: {tests_dir / 'coverage.json'}")
                print(f"\n总体覆盖率: {total_coverage:.2f}%")
                
                # 生成覆盖率摘要
                summary = {
                    'timestamp': datetime.now().isoformat(),
                    'total_coverage': total_coverage,
                    'threshold': coverage_threshold,
                    'passed': total_coverage >= coverage_threshold,
                    'files_covered': coverage_data.get('totals', {}).get('covered_lines', 0),
                    'files_total': coverage_data.get('totals', {}).get('num_statements', 0)
                }
                
                summary_path = tests_dir / 'coverage_summary.json'
                with open(summary_path, 'w') as f:
                    json.dump(summary, f, indent=2)
                
                print(f"✓ 覆盖率摘要已保存: {summary_path}")
                
                if summary['passed']:
                    print(f"\n✅ 覆盖率达标 ({total_coverage:.2f}% >= {coverage_threshold}%)")
                else:
                    print(f"\n⚠️  覆盖率未达标 ({total_coverage:.2f}% < {coverage_threshold}%)")
                
            except Exception as e:
                print(f"⚠️  分析JSON报告失败: {e}")
    
    # 步骤6: 生成模块覆盖率报告
    print("\n步骤6: 生成模块覆盖率详情...")
    modules_result = subprocess.run([
        sys.executable, '-m', 'coverage', 'report',
        '--rcfile', str(tests_dir / '.coveragerc'),
        '--show-missing'
    ], cwd=project_root, capture_output=True, text=True)
    
    # 保存模块覆盖率到文件
    modules_report_path = tests_dir / 'coverage_modules.txt'
    with open(modules_report_path, 'w', encoding='utf-8') as f:
        f.write(modules_result.stdout)
    
    print(f"✓ 模块覆盖率详情已保存: {modules_report_path}")
    
    print("\n" + "=" * 80)
    print("覆盖率分析完成")
    print("=" * 80)
    
    # 返回是否通过阈值检查
    return 0 if report_result.returncode == 0 else 1


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='增强版测试覆盖率分析')
    parser.add_argument('--threshold', type=float, default=70.0, help='覆盖率阈值（默认70%）')
    parser.add_argument('--fail-under', type=float, default=None, help='失败阈值（默认使用threshold）')
    parser.add_argument('--no-html', action='store_true', help='不生成HTML报告')
    parser.add_argument('--no-xml', action='store_true', help='不生成XML报告')
    parser.add_argument('--no-json', action='store_true', help='不生成JSON报告')
    
    args = parser.parse_args()
    
    sys.exit(run_tests_with_coverage_enhanced(
        coverage_threshold=args.threshold,
        fail_under=args.fail_under,
        generate_html=not args.no_html,
        generate_xml=not args.no_xml,
        generate_json=not args.no_json
    ))
