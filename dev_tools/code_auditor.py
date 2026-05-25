#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码审查脚本 - 深度分析版
"""
import os
import sys
import ast
import importlib.util
from pathlib import Path
from collections import defaultdict
import json

class ComprehensiveCodeAuditor:
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.issues = defaultdict(list)
        self.stats = defaultdict(int)
        self.modules_checked = 0
        self.imports_map = defaultdict(list)
        
    def analyze_file(self, file_path):
        """分析单个Python文件"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 语法检查
            try:
                tree = ast.parse(content, filename=str(file_path))
                self.stats['syntactically_valid'] += 1
            except SyntaxError as e:
                self.issues['syntax_errors'].append({
                    'file': str(file_path),
                    'line': e.lineno,
                    'msg': str(e.msg),
                    'text': e.text
                })
                self.stats['syntax_errors'] += 1
                return
            
            # 分析导入
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.imports_map[str(file_path)].append({
                            'type': 'import',
                            'module': alias.name,
                            'line': node.lineno
                        })
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        self.imports_map[str(file_path)].append({
                            'type': 'from',
                            'module': node.module,
                            'names': [n.name for n in node.names],
                            'line': node.lineno
                        })
            
            # 检查常见问题
            self._check_common_issues(content, file_path)
            
            self.modules_checked += 1
            
        except Exception as e:
            self.issues['read_errors'].append({
                'file': str(file_path),
                'error': str(e)
            })
            self.stats['read_errors'] += 1
    
    def _check_common_issues(self, content, file_path):
        """检查常见代码问题"""
        lines = content.split('\n')
        
        for i, line in enumerate(lines, 1):
            # 检查裸露的except
            if 'except:' in line and 'except Exception' not in line:
                self.issues['bare_except'].append({
                    'file': str(file_path),
                    'line': i,
                    'content': line.strip()
                })
            
            # 检查未定义的变量引用（简单检测）
            if 'TODO' in line or 'FIXME' in line or 'XXX' in line:
                self.issues['todos'].append({
                    'file': str(file_path),
                    'line': i,
                    'content': line.strip()
                })
            
            # 检查长行
            if len(line) > 120:
                self.stats['long_lines'] += 1
    
    def scan_directory(self, directory=None):
        """扫描目录中的所有Python文件"""
        if directory is None:
            directory = self.root_dir
        
        py_files = list(Path(directory).rglob('*.py'))
        print(f"发现 {len(py_files)} 个 Python 文件")
        
        for i, py_file in enumerate(py_files, 1):
            if i % 50 == 0:
                print(f"进度: {i}/{len(py_files)}")
            self.analyze_file(py_file)
        
        return len(py_files)
    
    def generate_report(self):
        """生成审查报告"""
        report = {
            '统计信息': {
                '检查的文件数': self.modules_checked,
                '语法正确的文件': self.stats['syntactically_valid'],
                '语法错误的文件': self.stats['syntax_errors'],
                '读取错误的文件': self.stats['read_errors'],
                '超长行数': self.stats['long_lines'],
            },
            '问题分类': {
                '语法错误': len(self.issues['syntax_errors']),
                '裸露except块': len(self.issues['bare_except']),
                'TODO/FIXME标记': len(self.issues['todos']),
                '读取错误': len(self.issues['read_errors']),
            },
            '详细问题': {
                k: v[:10] for k, v in self.issues.items()  # 仅显示前10个
            }
        }
        return report

def main():
    root = Path(__file__).parent / 'yolov8'
    print(f"开始审查目录: {root}")
    
    auditor = ComprehensiveCodeAuditor(root)
    total_files = auditor.scan_directory()
    
    report = auditor.generate_report()
    
    # 保存报告
    report_path = Path(__file__).parent / 'code_audit_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"审查完成！检查了 {total_files} 个文件")
    print(f"{'='*60}\n")
    print(f"统计信息:")
    for k, v in report['统计信息'].items():
        print(f"  {k}: {v}")
    print(f"\n问题分类:")
    for k, v in report['问题分类'].items():
        print(f"  {k}: {v}")
    
    print(f"\n详细报告已保存到: {report_path}")
    
    # 显示前几个语法错误
    if report['详细问题'].get('syntax_errors'):
        print(f"\n前几个语法错误:")
        for err in report['详细问题']['syntax_errors'][:5]:
            print(f"  文件: {err['file']}")
            print(f"  行号: {err['line']}")
            print(f"  错误: {err['msg']}")
            print()

if __name__ == '__main__':
    main()
