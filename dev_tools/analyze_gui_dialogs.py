#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI对话框使用情况分析工具

分析yolov8 GUI中所有对话框的使用情况，识别冗余和未使用的对话框
"""

import os
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import json

class DialogUsageAnalyzer:
    """对话框使用情况分析器"""
    
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.dialogs_dir = self.project_root / 'yolov8' / 'gui' / 'dialogs'
        self.gui_dir = self.project_root / 'yolov8' / 'gui'
        
        # 统计数据
        self.dialog_files = []
        self.dialog_usage = defaultdict(list)  # {dialog_name: [(file, line_number)]}
        self.duplicate_candidates = []
        
    def find_all_dialogs(self):
        """查找所有对话框文件"""
        if not self.dialogs_dir.exists():
            print(f"错误: 对话框目录不存在: {self.dialogs_dir}")
            return
        
        self.dialog_files = list(self.dialogs_dir.glob('*_dialog.py'))
        print(f"找到 {len(self.dialog_files)} 个对话框文件\\n")
    
    def analyze_usage(self):
        """分析每个对话框的使用情况"""
        print("分析对话框使用情况...\\n")
        
        for dialog_file in self.dialog_files:
            dialog_name = dialog_file.stem  # 去掉.py扩展名
            class_name = self._to_class_name(dialog_name)
            
            # 在整个GUI目录中搜索导入
            self._search_imports(dialog_name, class_name)
    
    def _to_class_name(self, filename):
        """将文件名转换为可能的类名"""
        # shortcut_settings_dialog -> ShortcutSettingsDialog
        parts = filename.split('_')
        return ''.join(word.capitalize() for word in parts)
    
    def _search_imports(self, dialog_name, class_name):
        """搜索对话框的导入语句"""
        # 搜索模式
        patterns = [
            f"from yolov8.gui.dialogs.{dialog_name} import",
            f"import yolov8.gui.dialogs.{dialog_name}",
            f"{class_name}\\(",  # 类实例化
        ]
        
        for py_file in self.gui_dir.rglob('*.py'):
            if py_file == self.dialogs_dir / f"{dialog_name}.py":
                continue  # 跳过自身
            
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    
                for line_no, line in enumerate(lines, 1):
                    for pattern in patterns:
                        if re.search(pattern, line):
                            rel_path = py_file.relative_to(self.project_root)
                            self.dialog_usage[dialog_name].append({
                                'file': str(rel_path),
                                'line': line_no,
                                'content': line.strip()
                            })
                            break
            except Exception as e:
                print(f"读取文件出错 {py_file}: {e}")
    
    def identify_duplicates(self):
        """识别可能重复的对话框"""
        print("识别可能的冗余对话框...\\n")
        
        dialog_names = [f.stem for f in self.dialog_files]
        
        # 查找命名相似的对话框
        for i, name1 in enumerate(dialog_names):
            for name2 in dialog_names[i+1:]:
                similarity = self._calculate_similarity(name1, name2)
                
                if similarity > 0.6:  # 相似度阈值
                    self.duplicate_candidates.append({
                        'dialog1': name1,
                        'dialog2': name2,
                        'similarity': similarity,
                        'usage1': len(self.dialog_usage.get(name1, [])),
                        'usage2': len(self.dialog_usage.get(name2, []))
                    })
    
    def _calculate_similarity(self, str1, str2):
        """计算两个字符串的相似度（简化版Jaccard相似度）"""
        # 移除常见后缀
        for suffix in ['_enhanced', '_dialog', '_advanced', '_simple']:
            str1 = str1.replace(suffix, '')
            str2 = str2.replace(suffix, '')
        
        # 分词
        words1 = set(str1.split('_'))
        words2 = set(str2.split('_'))
        
        # Jaccard相似度
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        if not union:
            return 0
        
        return len(intersection) / len(union)
    
    def get_file_stats(self, dialog_file):
        """获取文件统计信息"""
        stat = dialog_file.stat()
        
        with open(dialog_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        return {
            'size': stat.st_size,
            'lines': len(lines),
            'modified': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d'),
        }
    
    def generate_report(self):
        """生成分析报告"""
        report_lines = []
        
        report_lines.append("=" * 80)
        report_lines.append("GUI对话框使用情况分析报告")
        report_lines.append("=" * 80)
        report_lines.append(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"对话框总数: {len(self.dialog_files)}")
        report_lines.append("")
        
        # 统计未使用的对话框
        unused_dialogs = []
        rarely_used = []
        frequently_used = []
        
        for dialog_file in sorted(self.dialog_files, key=lambda f: f.stem):
            dialog_name = dialog_file.stem
            usage_count = len(self.dialog_usage.get(dialog_name, []))
            stats = self.get_file_stats(dialog_file)
            
            if usage_count == 0:
                unused_dialogs.append((dialog_name, stats))
            elif usage_count <= 2:
                rarely_used.append((dialog_name, usage_count, stats))
            else:
                frequently_used.append((dialog_name, usage_count, stats))
        
        # 1. 未使用的对话框
        report_lines.append("-" * 80)
        report_lines.append(f"❌ 未使用的对话框 ({len(unused_dialogs)}个)")
        report_lines.append("-" * 80)
        for dialog_name, stats in unused_dialogs:
            report_lines.append(f"  📄 {dialog_name}.py")
            report_lines.append(f"     行数: {stats['lines']}, 最后修改: {stats['modified']}")
        report_lines.append("")
        
        # 2. 使用频率低的对话框
        report_lines.append("-" * 80)
        report_lines.append(f"⚠️  使用频率低的对话框 (≤2次, 共{len(rarely_used)}个)")
        report_lines.append("-" * 80)
        for dialog_name, usage_count, stats in rarely_used[:20]:  # 只显示前20个
            report_lines.append(f"  📄 {dialog_name}.py - 使用{usage_count}次")
            report_lines.append(f"     最后修改: {stats['modified']}")
        if len(rarely_used) > 20:
            report_lines.append(f"  ... 还有{len(rarely_used)-20}个")
        report_lines.append("")
        
        # 3. 高频使用的对话框
        report_lines.append("-" * 80)
        report_lines.append(f"✅ 高频使用的对话框 (>2次, 共{len(frequently_used)}个)")
        report_lines.append("-" * 80)
        sorted_frequent = sorted(frequently_used, key=lambda x: x[1], reverse=True)
        for dialog_name, usage_count, stats in sorted_frequent[:15]:
            report_lines.append(f"  📄 {dialog_name}.py - 使用{usage_count}次")
        report_lines.append("")
        
        # 4. 可能的冗余对话框
        report_lines.append("-" * 80)
        report_lines.append(f"🔍 可能冗余的对话框组 ({len(self.duplicate_candidates)}组)")
        report_lines.append("-" * 80)
        
        for dup in sorted(self.duplicate_candidates, key=lambda x: x['similarity'], reverse=True):
            if dup['similarity'] > 0.7:  # 只显示高相似度
                report_lines.append(f"  🔗 {dup['dialog1']}.py  ←→  {dup['dialog2']}.py")
                report_lines.append(f"     相似度: {dup['similarity']:.2%}")
                report_lines.append(f"     使用次数: {dup['usage1']} vs {dup['usage2']}")
                report_lines.append("")
        
        # 5. 详细使用情况（仅对可疑对话框）
        report_lines.append("-" * 80)
        report_lines.append("📋 关键对话框详细使用情况")
        report_lines.append("-" * 80)
        
        key_dialogs = [
            'shortcut_settings_dialog',
            'shortcut_settings_dialog_enhanced',
            'batch_process_dialog',
            'batch_operations_enhanced_dialog'
        ]
        
        for dialog_name in key_dialogs:
            if dialog_name in [f.stem for f in self.dialog_files]:
                usages = self.dialog_usage.get(dialog_name, [])
                report_lines.append(f"\\n  {dialog_name}.py ({len(usages)}次使用):")
                for usage in usages:
                    report_lines.append(f"    - {usage['file']}:{usage['line']}")
                    report_lines.append(f"      {usage['content']}")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        
        return "\\n".join(report_lines)
    
    def save_json_report(self, output_file):
        """保存JSON格式报告"""
        data = {
            'timestamp': datetime.now().isoformat(),
            'total_dialogs': len(self.dialog_files),
            'dialogs': {},
            'duplicate_candidates': self.duplicate_candidates
        }
        
        for dialog_file in self.dialog_files:
            dialog_name = dialog_file.stem
            stats = self.get_file_stats(dialog_file)
            usages = self.dialog_usage.get(dialog_name, [])
            
            data['dialogs'][dialog_name] = {
                'file': str(dialog_file),
                'usage_count': len(usages),
                'usages': usages,
                'stats': stats
            }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"JSON报告已保存: {output_file}")
    
    def run_analysis(self):
        """运行完整分析"""
        self.find_all_dialogs()
        self.analyze_usage()
        self.identify_duplicates()
        
        # 生成报告
        report = self.generate_report()
        
        # 保存报告
        report_file = self.project_root / 'gui_dialog_analysis_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"\\n报告已保存: {report_file}")
        
        # 保存JSON报告
        json_file = self.project_root / 'gui_dialog_analysis.json'
        self.save_json_report(json_file)


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        project_root = sys.argv[1]
    else:
        # 默认路径
        script_dir = Path(__file__).parent
        project_root = script_dir.parent
    
    analyzer = DialogUsageAnalyzer(project_root)
    analyzer.run_analysis()
