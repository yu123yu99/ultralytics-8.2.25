import json
import time
import datetime
from pathlib import Path
from typing import Dict, List, Any
import numpy as np

class InferenceReportGenerator:
    """
    自动化推理报告生成器
    负责汇总推理数据并导出为 Markdown 或 CSV
    """
    
    def __init__(self, path_helper):
        self.path_helper = path_helper
        self.report_dir = self.path_helper.get_report_dir(create=True)
        
    def generate_markdown(self, stats_history: List[Dict], meta_info: Dict) -> str:
        """生成 Markdown 格式的详细报告"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.report_dir / f"inference_report_{timestamp}.md"
        
        # 计算统计数据
        avg_fps = np.mean([s['fps'] for s in stats_history]) if stats_history else 0
        max_targets = max([s['targets'] for s in stats_history]) if stats_history else 0
        avg_inference_ms = np.mean([s['inference_time'] for s in stats_history]) if stats_history else 0
        
        lines = [
            f"# YOLOv8 推理分析报告",
            f"\n## 1. 任务概览",
            f"- **生成时间**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **模型路径**: {meta_info.get('model_path', 'Unknown')}",
            f"- **处理源**: {meta_info.get('source', 'Unknown')}",
            f"- **运行设备**: {meta_info.get('device', 'Auto')}",
            f"\n## 2. 性能统计",
            f"- **平均帧率 (FPS)**: {avg_fps:.2f}",
            f"- **平均推理耗时**: {avg_inference_ms:.2f} ms",
            f"- **峰值目标检测数**: {max_targets}",
            f"\n## 3. 运行详情",
            f"总计处理帧数: {len(stats_history)}",
        ]
        
        # 如果有类别统计
        class_summary = {}
        for s in stats_history:
            # 假设 stats 包含检测到的物体类别统计 (如果未来支持更细粒度数据)
            pass
            
        lines.append(f"\n---")
        lines.append(f"\n*报告由 YOLOv8 工业级视觉系统自动化生成*")
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
            
        return str(report_path)

    def generate_csv(self, stats_history: List[Dict]) -> str:
        """导出为 CSV 供进一步分析"""
        import csv
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.report_dir / f"inference_data_{timestamp}.csv"
        
        if not stats_history:
            return ""
            
        keys = stats_history[0].keys()
        with open(csv_path, 'w', newline='') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(stats_history)
            
        return str(csv_path)
