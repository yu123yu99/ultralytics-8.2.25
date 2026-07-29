"""Safe rendering helpers for intelligent detection reports."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.common.file import atomic_write


def to_json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()

    item = getattr(value, "item", None)
    if callable(item):
        try:
            return to_json_compatible(item())
        except (TypeError, ValueError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return to_json_compatible(tolist())
        except (TypeError, ValueError):
            pass
    return value


def render_json_report(analysis: Mapping[str, Any]) -> str:
    return json.dumps(
        to_json_compatible(analysis),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def render_text_report(
    analysis: Mapping[str, Any], generated_at: datetime | None = None
) -> str:
    generated_at = generated_at or datetime.now()
    summary = analysis.get("summary", {})
    lines = [
        "=" * 60,
        "检测结果智能分析报告",
        "=" * 60,
        f"生成时间: {generated_at:%Y-%m-%d %H:%M:%S}",
        "",
        "【摘要】",
        f"  总检测数: {summary.get('total_detections', 0)}",
        f"  类别数: {summary.get('unique_classes', 0)}",
        f"  平均置信度: {float(summary.get('avg_confidence', 0.0)):.4f}",
        "",
    ]

    class_analysis = analysis.get("class_analysis", {})
    statistics = class_analysis.get("statistics", {})
    if statistics:
        lines.append("【类别分析】")
        for class_name, statistic in statistics.items():
            lines.extend(
                [
                    f"  {class_name}:",
                    "    数量: "
                    f"{statistic.get('count', 0)} "
                    f"({float(statistic.get('percentage', 0.0)):.1f}%)",
                    "    平均置信度: "
                    f"{float(statistic.get('avg_confidence', 0.0)):.4f}",
                ]
            )
        lines.append("")

    recommendations = analysis.get("recommendations", [])
    if recommendations:
        lines.append("【建议】")
        lines.extend(
            f"  {index}. {recommendation}"
            for index, recommendation in enumerate(recommendations, 1)
        )
        lines.append("")
    return "\n".join(lines)


def render_html_report(
    analysis: Mapping[str, Any], generated_at: datetime | None = None
) -> str:
    generated_at = generated_at or datetime.now()
    summary = analysis.get("summary", {})
    statistics = analysis.get("class_analysis", {}).get("statistics", {})
    class_rows = "\n".join(
        "        <tr>"
        f"<td>{html.escape(str(class_name))}</td>"
        f"<td>{int(statistic.get('count', 0))}</td>"
        f"<td>{float(statistic.get('percentage', 0.0)):.1f}%</td>"
        f"<td>{float(statistic.get('avg_confidence', 0.0)):.4f}</td>"
        "</tr>"
        for class_name, statistic in statistics.items()
    )
    recommendations = "\n".join(
        f'    <li>{html.escape(str(recommendation))}</li>'
        for recommendation in analysis.get("recommendations", [])
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>检测结果分析报告</title>
    <style>
        body {{ max-width: 960px; margin: 32px auto; padding: 0 20px;
                color: #1f2937; font-family: Arial, "Microsoft YaHei", sans-serif; }}
        h1, h2 {{ color: #174ea6; }}
        table {{ border-collapse: collapse; width: 100%; margin: 16px 0 28px; }}
        th, td {{ border: 1px solid #d1d5db; padding: 9px; text-align: left; }}
        th {{ background: #174ea6; color: white; }}
        li {{ margin: 8px 0; }}
    </style>
</head>
<body>
    <h1>检测结果智能分析报告</h1>
    <p>生成时间: {generated_at:%Y-%m-%d %H:%M:%S}</p>
    <h2>摘要</h2>
    <table>
        <tr><th>指标</th><th>值</th></tr>
        <tr><td>总检测数</td><td>{int(summary.get("total_detections", 0))}</td></tr>
        <tr><td>类别数</td><td>{int(summary.get("unique_classes", 0))}</td></tr>
        <tr><td>平均置信度</td><td>{float(summary.get("avg_confidence", 0.0)):.4f}</td></tr>
    </table>
    <h2>类别分析</h2>
    <table>
        <tr><th>类别</th><th>数量</th><th>占比</th><th>平均置信度</th></tr>
{class_rows}
    </table>
    <h2>建议</h2>
    <ol>
{recommendations}
    </ol>
</body>
</html>
"""


def write_report(path: Path, content: str) -> bool:
    return atomic_write(path, content, encoding="utf-8")


__all__ = [
    "render_html_report",
    "render_json_report",
    "render_text_report",
    "to_json_compatible",
    "write_report",
]
