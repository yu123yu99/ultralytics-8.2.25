"""Industrial defect experiment workflow command."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass

from yolov8.commands.base import BaseCommand
from yolov8.experiments.industrial_service import IndustrialExperimentService
from yolov8.utils.config import get_config


def _jsonable(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if is_dataclass(value):
        return asdict(value)
    return value


def _print_json(value) -> None:
    print(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, default=str))


class ExperimentCommand(BaseCommand):
    """Run industrial defect experiment workflow steps."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
        subparsers = parser.add_subparsers(dest="action", required=True)

        init_parser = subparsers.add_parser("init", help="Create dataset skeleton")
        init_parser.add_argument("--name", required=True, help="Dataset name")

        validate_parser = subparsers.add_parser("validate", help="Validate dataset")
        validate_parser.add_argument("--data", required=True, help="Path to data.yaml")

        snapshot_parser = subparsers.add_parser("snapshot", help="Snapshot dataset")
        snapshot_parser.add_argument("--data", required=True, help="Path to data.yaml")
        snapshot_parser.add_argument("--name", default="", help="Snapshot name")
        snapshot_parser.add_argument("--description", default="", help="Snapshot description")

        eval_parser = subparsers.add_parser("eval", help="Evaluate one experiment run")
        eval_parser.add_argument("--run", required=True, help="Run name")
        eval_parser.add_argument("--model", required=True, help="Model weights path")
        eval_parser.add_argument("--data", required=True, help="Path to data.yaml")
        eval_parser.add_argument("--pred-labels", default="", help="Optional prediction label directory")

        summarize_parser = subparsers.add_parser("summarize", help="Summarize experiment runs")
        summarize_parser.add_argument("--runs", nargs="+", required=True, help="Run names to summarize")
        summarize_parser.add_argument("--stem", default="industrial_summary", help="Output filename stem")

        import_parser = subparsers.add_parser("import-mvtec", help="Import MVTec AD samples as YOLO data")
        import_parser.add_argument("--name", required=True, help="Output dataset name")
        import_parser.add_argument("--source-root", default="", help="Optional local MVTec source directory")
        import_parser.add_argument("--classes", nargs="*", default=None, help="Optional defect classes to import")
        import_parser.add_argument("--train-per-class", type=int, default=None, help="Train samples per class")
        import_parser.add_argument("--val-per-class", type=int, default=None, help="Validation samples per class")
        import_parser.add_argument("--test-per-class", type=int, default=None, help="Test samples per class")

        smoke_parser = subparsers.add_parser("smoke", help="Run configured industrial smoke comparison")
        smoke_parser.add_argument("--data", default="", help="Optional data.yaml override")
        smoke_parser.add_argument("--stem", default="", help="Optional summary filename stem")
        smoke_parser.add_argument("--device", default=None, help="Optional device override")

    def execute(self, args: argparse.Namespace) -> int:
        cfg = get_config(args.config)
        service = IndustrialExperimentService(cfg)
        if args.action == "init":
            result = service.init_dataset(args.name)
            _print_json(result)
            return 0
        if args.action == "validate":
            result = service.validate_dataset(args.data)
            _print_json(result)
            return 0
        if args.action == "snapshot":
            result = service.snapshot_dataset(args.data, name=args.name or None, description=args.description)
            _print_json(result)
            return 0
        if args.action == "eval":
            record = service.evaluate_run(
                run_name=args.run,
                model_path=args.model,
                data_config=args.data,
                prediction_labels_dir=args.pred_labels or None,
            )
            _print_json(record)
            return 0
        if args.action == "summarize":
            bundle = service.summarize_runs(list(args.runs), stem=args.stem)
            _print_json(bundle)
            return 0
        if args.action == "import-mvtec":
            split_counts = {}
            if args.train_per_class is not None:
                split_counts["train"] = args.train_per_class
            if args.val_per_class is not None:
                split_counts["val"] = args.val_per_class
            if args.test_per_class is not None:
                split_counts["test"] = args.test_per_class
            result = service.import_mvtec_dataset(
                dataset_name=args.name,
                source_root=args.source_root or None,
                split_counts=split_counts or None,
                classes=list(args.classes) if args.classes else None,
            )
            _print_json(result)
            return 0
        if args.action == "smoke":
            result = service.run_smoke_comparison(
                data_config=args.data or None,
                stem=args.stem or None,
                device=args.device,
            )
            _print_json(result)
            return 0
        raise ValueError(f"Unsupported experiment action: {args.action}")


__all__ = ["ExperimentCommand"]
