"""Report writers for industrial defect experiments."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentRecord:
    run_name: str
    model_path: str
    data_config: str
    metrics: dict[str, Any] = field(default_factory=dict)
    error_summary: dict[str, Any] = field(default_factory=dict)
    condition_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    dataset_version: str = ""
    config_snapshot: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReportBundle:
    json_path: str
    csv_path: str
    markdown_path: str


def _metric(record: ExperimentRecord, *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in record.metrics:
            return record.metrics[key]
        lower = key.lower()
        if lower in record.metrics:
            return record.metrics[lower]
    return default


def _row(record: ExperimentRecord) -> dict[str, Any]:
    return {
        "run_name": record.run_name,
        "model_path": record.model_path,
        "data_config": record.data_config,
        "dataset_version": record.dataset_version,
        "Precision": _metric(record, "Precision", "precision", default=0.0),
        "Recall": _metric(record, "Recall", "recall", default=0.0),
        "mAP50": _metric(record, "mAP50", "map50", default=0.0),
        "mAP50-95": _metric(record, "mAP50-95", "map5095", "map50_95", default=0.0),
        "false_positive": record.error_summary.get("false_positive", 0),
        "false_negative": record.error_summary.get("false_negative", 0),
        "misclassification": record.error_summary.get("misclassification", 0),
        "inference_ms": record.error_summary.get("inference_ms", 0.0),
        "fps": record.error_summary.get("fps", 0.0),
    }


def _write_csv(records: list[ExperimentRecord], path: Path) -> None:
    rows = [_row(record) for record in records]
    fieldnames = list(rows[0].keys()) if rows else list(_row(ExperimentRecord("", "", "")).keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(records: list[ExperimentRecord], path: Path) -> None:
    lines = [
        "# Industrial Defect Experiment Summary",
        "",
        "| Run | Precision | Recall | mAP50 | mAP50-95 | FP | FN | FPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        row = _row(record)
        lines.append(
            f"| {row['run_name']} | {float(row['Precision']):.4f} | {float(row['Recall']):.4f} | "
            f"{float(row['mAP50']):.4f} | {float(row['mAP50-95']):.4f} | "
            f"{row['false_positive']} | {row['false_negative']} | {float(row['fps']):.2f} |"
        )
    condition_names = sorted(
        {
            condition
            for record in records
            for condition in record.condition_summary.keys()
        }
    )
    if condition_names:
        lines.extend(["", "## Condition Summary", ""])
        for condition in condition_names:
            lines.append(f"### {condition}")
            lines.append("")
            lines.append("| Run | FP | FN | Misclassification |")
            lines.append("| --- | ---: | ---: | ---: |")
            for record in records:
                data = record.condition_summary.get(condition, {})
                lines.append(
                    f"| {record.run_name} | {data.get('false_positive', 0)} | "
                    f"{data.get('false_negative', 0)} | {data.get('misclassification', 0)} |"
                )
            lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def export_experiment_summary(
    records: list[ExperimentRecord],
    output_dir: str | Path,
    stem: str = "industrial_summary",
) -> ReportBundle:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / f"{stem}.json"
    csv_path = target_dir / f"{stem}.csv"
    markdown_path = target_dir / f"{stem}.md"
    payload = {"records": [record.to_dict() for record in records]}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(records, csv_path)
    _write_markdown(records, markdown_path)
    return ReportBundle(str(json_path), str(csv_path), str(markdown_path))


def load_experiment_record(path: str | Path) -> ExperimentRecord:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExperimentRecord(
        run_name=str(payload.get("run_name", "") or ""),
        model_path=str(payload.get("model_path", "") or ""),
        data_config=str(payload.get("data_config", "") or ""),
        metrics=dict(payload.get("metrics", {}) or {}),
        error_summary=dict(payload.get("error_summary", {}) or {}),
        condition_summary=dict(payload.get("condition_summary", {}) or {}),
        dataset_version=str(payload.get("dataset_version", "") or ""),
        config_snapshot=str(payload.get("config_snapshot", "") or ""),
        created_at=str(payload.get("created_at", "") or ""),
    )


__all__ = [
    "ExperimentRecord",
    "ReportBundle",
    "export_experiment_summary",
    "load_experiment_record",
]
