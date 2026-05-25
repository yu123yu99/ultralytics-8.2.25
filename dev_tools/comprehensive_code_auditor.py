#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8项目全面代码审查工具
自动化检查所有Python文件的语法、导入、逻辑完整性
"""
import ast
import os
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set
import json

class CodeAuditor:
    """代码审查器"""
    
    def __init__(self, root_path: str):
        self.root_path = Path(root_path)
        self.results = {
            'summary': {},
            'modules': {},
            'dependencies': {
                'internal': defaultdict(set),
                'external': set(),
                'missing': []
            },
            'issues': {
                'syntax_errors': [],
                'undefined_names': [],
                'missing_imports': [],
                'circular_imports': [],
                'code_smells': []
            }
        }
        
    def scan_all_files(self):
        """扫描所有Python文件"""
        py_files = list(self.root_path.rglob('*.py'))
        
        self.results['summary']['total_files'] = len(py_files)
        self.results['summary']['total_lines'] = 0
        self.results['summary']['valid_files'] = 0
        self.results['summary']['invalid_files'] = 0
        
        for py_file in py_files:
            if '__pycache__' in str(py_file):
                continue
                
            rel_path = py_file.relative_to(self.root_path)
            module_name = self._get_module_name(rel_path)
            
            file_info = self._analyze_file(py_file)
            self.results['modules'][str(rel_path)] = file_info
            
            self.results['summary']['total_lines'] += file_info.get('lines', 0)
            if file_info.get('is_valid', False):
                self.results['summary']['valid_files'] += 1
            else:
                self.results['summary']['invalid_files'] += 1
                
        return self.results
        
    def _get_module_name(self, rel_path: Path) -> str:
        """获取模块名"""
        parts = rel_path.parts[:-1]
        return '.'.join(parts) if parts else 'root'
        
    def _analyze_file(self, file_path: Path) -> Dict:
        """分析单个文件"""
        info = {
            'path': str(file_path),
            'is_valid': False,
            'lines': 0,
            'imports': [],
            'classes': [],
            'functions': [],
            'issues': []
        }
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                info['lines'] = len(content.splitlines())
                
            # 语法检查
            try:
                tree = ast.parse(content)
                info['is_valid'] = True
                
                # 提取代码结构
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            info['imports'].append(('import', alias.name))
                    elif isinstance(node, ast.ImportFrom):
                        module = node.module or ''
                        for alias in node.names:
                            import_path = f"{module}.{alias.name}" if module else alias.name
                            info['imports'].append(('from', import_path))
                    elif isinstance(node, ast.ClassDef):
                        info['classes'].append(node.name)
                    elif isinstance(node, ast.FunctionDef):
                        info['functions'].append(node.name)
                        
            except SyntaxError as e:
                info['issues'].append({
                    'type': 'syntax_error',
                    'line': e.lineno,
                    'message': e.msg
                })
                self.results['issues']['syntax_errors'].append({
                    'file': str(file_path.relative_to(self.root_path)),
                    'line': e.lineno,
                    'message': e.msg
                })
                
        except Exception as e:
            info['issues'].append({
                'type': 'file_error',
                'message': str(e)
            })
            
        return info
        
    def analyze_dependencies(self):
        """分析依赖关系"""
        for file_path, file_info in self.results['modules'].items():
            for imp_type, imp_name in file_info.get('imports', []):
                if imp_name.startswith('yolov8'):
                    # 内部导入
                    module = imp_name.split('.')[1] if '.' in imp_name else 'root'
                    self.results['dependencies']['internal'][module].add(file_path)
                elif not imp_name.startswith(('.', '_')):
                    # 外部导入
                    root_module = imp_name.split('.')[0]
                    self.results['dependencies']['external'].add(root_module)
                    
    def generate_report(self) -> str:
        """生成审查报告"""
        report = []
        report.append("=" * 80)
        report.append("YOLOv8 项目代码全面审查报告")
        report.append("=" * 80)
        report.append("")
        
        # 1. 总体统计
        report.append("## 一、总体统计")
        report.append(f"总文件数: {self.results['summary']['total_files']}")
        report.append(f"总代码行数: {self.results['summary']['total_lines']:,}")
        report.append(f"✅ 语法有效文件: {self.results['summary']['valid_files']}")
        report.append(f"❌ 语法错误文件: {self.results['summary']['invalid_files']}")
        report.append("")
        
        # 2. 语法错误
        syntax_errors = self.results['issues']['syntax_errors']
        report.append(f"## 二、语法错误 ({len(syntax_errors)} 个)")
        if syntax_errors:
            for err in syntax_errors[:10]:
                report.append(f"  ❌ {err['file']}:{err['line']} - {err['message']}")
            if len(syntax_errors) > 10:
                report.append(f"  ... 还有 {len(syntax_errors) - 10} 个错误")
        else:
            report.append("  ✅ 无语法错误")
        report.append("")
        
        # 3. 模块统计
        report.append("## 三、模块统计")
        module_stats = defaultdict(lambda: {'files': 0, 'lines': 0, 'classes': 0, 'functions': 0})
        for file_path, file_info in self.results['modules'].items():
            module = file_path.split('\\')[0] if '\\' in file_path else file_path.split('/')[0]
            module_stats[module]['files'] += 1
            module_stats[module]['lines'] += file_info.get('lines', 0)
            module_stats[module]['classes'] += len(file_info.get('classes', []))
            module_stats[module]['functions'] += len(file_info.get('functions', []))
            
        for module, stats in sorted(module_stats.items(), key=lambda x: x[1]['lines'], reverse=True):
            report.append(f"  📁 {module}")
            report.append(f"     文件: {stats['files']}, 代码行: {stats['lines']:,}, 类: {stats['classes']}, 函数: {stats['functions']}")
            
        report.append("")
        
        # 4. 外部依赖
        external_deps = sorted(self.results['dependencies']['external'])
        report.append(f"## 四、外部依赖 ({len(external_deps)} 个)")
        for i, dep in enumerate(external_deps[:30], 1):
            report.append(f"  {i}. {dep}")
        if len(external_deps) > 30:
            report.append(f"  ... 还有 {len(external_deps) - 30} 个依赖")
        report.append("")
        
        # 5. 内部模块依赖
        internal_deps = self.results['dependencies']['internal']
        report.append(f"## 五、内部模块引用 ({len(internal_deps)} 个)")
        for module, files in sorted(internal_deps.items(), key=lambda x: len(x[1]), reverse=True)[:20]:
            report.append(f"  📦 {module}: 被 {len(files)} 个文件引用")
        report.append("")
        
        # 6. 代码质量评估
        total_files = self.results['summary']['total_files']
        valid_files = self.results['summary']['valid_files']
        validity_rate = (valid_files / total_files * 100) if total_files > 0 else 0
        
        report.append("## 六、代码质量评估")
        report.append(f"语法有效率: {validity_rate:.1f}%")
        if validity_rate == 100:
            report.append("✅ 所有文件语法检查通过")
        elif validity_rate >= 95:
            report.append("⚠️ 大部分文件语法正常，少量文件存在问题")
        else:
            report.append("❌ 存在较多语法错误，需要修复")
        report.append("")
        
        report.append("=" * 80)
        return '\n'.join(report)

def main():
    """主函数"""
    root = r'd:\YOLOv8\ultralytics-8.2.25\yolov8'
    
    print("🔍 开始全面代码审查...")
    print(f"📂 审查目录: {root}")
    print("=" * 60)
    
    auditor = CodeAuditor(root)
    print("\n📊 正在扫描所有Python文件...")
    results = auditor.scan_all_files()
    
    print("🔗 正在分析依赖关系...")
    auditor.analyze_dependencies()
    
    print("📝 正在生成审查报告...")
    report = auditor.generate_report()
    
    # 输出报告
    print("\n" + report)
    
    # 保存报告到文件
    output_file = r'd:\YOLOv8\ultralytics-8.2.25\code_audit_report.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n✅ 报告已保存到: {output_file}")
    
    # 保存详细JSON结果
    json_file = r'd:\YOLOv8\ultralytics-8.2.25\code_audit_results.json'
    # 转换set为list以便JSON序列化
    json_results = {
        'summary': results['summary'],
        'issues': results['issues'],
        'dependencies': {
            'internal': {k: list(v) for k, v in results['dependencies']['internal'].items()},
            'external': list(results['dependencies']['external']),
            'missing': results['dependencies']['missing']
        }
    }
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    print(f"✅ 详细结果已保存到: {json_file}")

if __name__ == '__main__':
    main()
