#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码完整性扫描器
检查所有Python文件的语法有效性和导入依赖
"""
import ast
import os
import sys
from pathlib import Path
from collections import defaultdict

def check_syntax(file_path):
    """检查Python文件语法"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            code = f.read()
            ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"语法错误第{e.lineno}行: {e.msg}"
    except Exception as e:
        return False, f"解析错误: {str(e)}"

def extract_imports(file_path):
    """提取文件的导入语句"""
    imports = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read())
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(('import', alias.name))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                for alias in node.names:
                    imports.append(('from', f"{module}.{alias.name}" if module else alias.name))
    except Exception as e:
        pass
    return imports

def scan_directory(root_path):
    """扫描目录下所有Python文件"""
    root_path = Path(root_path)
    results = {
        'total': 0,
        'valid': 0,
        'invalid': 0,
        'errors': [],
        'imports': defaultdict(list),
        'files': []
    }
    
    for py_file in root_path.rglob('*.py'):
        results['total'] += 1
        rel_path = py_file.relative_to(root_path)
        results['files'].append(str(rel_path))
        
        # 检查语法
        is_valid, error = check_syntax(py_file)
        if is_valid:
            results['valid'] += 1
            # 提取导入
            imports = extract_imports(py_file)
            if imports:
                results['imports'][str(rel_path)] = imports
        else:
            results['invalid'] += 1
            results['errors'].append({
                'file': str(rel_path),
                'error': error
            })
    
    return results

if __name__ == '__main__':
    root = r'd:\YOLOv8\ultralytics-8.2.25\yolov8'
    print("🔍 开始扫描代码...")
    print(f"📂 扫描目录: {root}")
    print("=" * 60)
    
    results = scan_directory(root)
    
    # 输出统计
    print(f"\n📊 扫描统计:")
    print(f"  总文件数: {results['total']}")
    print(f"  ✅ 语法有效: {results['valid']}")
    print(f"  ❌ 语法错误: {results['invalid']}")
    
    # 输出错误详情
    if results['errors']:
        print(f"\n❌ 发现 {len(results['errors'])} 个语法错误:")
        for err in results['errors']:
            print(f"  📄 {err['file']}")
            print(f"     {err['error']}")
    else:
        print("\n✅ 所有文件语法检查通过!")
    
    # 分析导入依赖
    print(f"\n📦 导入依赖分析:")
    external_imports = set()
    internal_imports = set()
    
    for file, imports in results['imports'].items():
        for imp_type, imp_name in imports:
            if imp_name.startswith('yolov8'):
                internal_imports.add(imp_name.split('.')[1] if '.' in imp_name else imp_name)
            elif not imp_name.startswith(('_', '.')):
                root_module = imp_name.split('.')[0]
                external_imports.add(root_module)
    
    print(f"  外部依赖 ({len(external_imports)}): {', '.join(sorted(external_imports)[:20])}")
    if len(external_imports) > 20:
        print(f"  ... 还有 {len(external_imports) - 20} 个")
    
    print(f"\n  内部模块引用 ({len(internal_imports)}): {', '.join(sorted(internal_imports)[:15])}")
    if len(internal_imports) > 15:
        print(f"  ... 还有 {len(internal_imports) - 15} 个")
