import json
import time
import datetime
from collections import Counter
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
        avg_fps = self._mean_metric(stats_history, 'fps')
        max_targets = max([self._number(s.get('targets'), 0) for s in stats_history], default=0)
        avg_inference_ms = self._mean_metric(stats_history, 'inference_time')
        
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
        
        class_summary = self._build_class_summary(stats_history)
        if class_summary:
            lines.extend([
                f"\n## 4. 类别统计",
                "| 类别 | 数量 |",
                "| --- | ---: |",
            ])
            for class_name, count in class_summary.most_common():
                lines.append(f"| {class_name} | {self._format_number(count)} |")
            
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
            
        keys = []
        for row in stats_history:
            for key in row.keys():
                if key not in keys:
                    keys.append(key)

        with open(csv_path, 'w', newline='', encoding="utf-8") as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(stats_history)
            
        return str(csv_path)

    @staticmethod
    def _number(value: Any, default: float = 0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @classmethod
    def _mean_metric(cls, stats_history: List[Dict], key: str) -> float:
        values = [cls._number(stats.get(key), 0) for stats in stats_history]
        return float(np.mean(values)) if values else 0

    @staticmethod
    def _format_number(value: float) -> str:
        return str(int(value)) if float(value).is_integer() else f"{value:.2f}"

    @classmethod
    def _build_class_summary(cls, stats_history: List[Dict]) -> Counter:
        summary = Counter()
        for stats in stats_history:
            cls._accumulate_mapping_counts(summary, stats.get("class_counts"))
            cls._accumulate_mapping_counts(summary, stats.get("classes"))
            cls._accumulate_detection_counts(summary, stats.get("detections"))
        return summary

    @classmethod
    def _accumulate_mapping_counts(cls, summary: Counter, counts: Any) -> None:
        if not isinstance(counts, dict):
            return
        for class_name, count in counts.items():
            label = cls._class_label(class_name)
            if label:
                summary[label] += cls._number(count, 0)

    @classmethod
    def _accumulate_detection_counts(cls, summary: Counter, detections: Any) -> None:
        if not isinstance(detections, (list, tuple)):
            return
        for detection in detections:
            if isinstance(detection, dict):
                label = cls._class_label(
                    detection.get("label")
                    or detection.get("class_name")
                    or detection.get("name")
                    or detection.get("class")
                    or detection.get("class_id")
                )
                count = cls._number(detection.get("count", 1), 1)
            else:
                label = cls._class_label(detection)
                count = 1
            if label:
                summary[label] += count

    @staticmethod
    def _class_label(value: Any) -> str:
        if value is None:
            return ""
        label = str(value).strip()
        return label or ""
