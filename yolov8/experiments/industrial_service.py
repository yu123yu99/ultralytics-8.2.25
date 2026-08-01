"""Service layer for the industrial defect experiment workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from yolov8.data.dataset_versioning import DatasetVersionManager
from yolov8.data.validators.dataset_validator import DatasetValidator
from yolov8.experiments.industrial_error_analysis import analyze_detection_errors
from yolov8.experiments.industrial_manifest import create_manifest_template, load_manifest
from yolov8.experiments.industrial_mvtec_importer import (
    MvtecImporter,
    MvtecImportResult,
    MvtecImportSettings,
)
from yolov8.experiments.industrial_reports import (
    ExperimentRecord,
    ReportBundle,
    export_experiment_summary,
    load_experiment_record,
)
from yolov8.experiments.industrial_smoke import (
    ConfigOverlay,
    IndustrialSmokeRunner,
    SmokeRunSpec,
    SmokeSettings,
    SmokeWorkflowResult,
    normalize_device,
)
from yolov8.utils.dataset_registry import validate_dataset_config
from yolov8.utils.device_resolution import resolve_validation_device


@dataclass(slots=True)
class IndustrialExperimentSettings:
    dataset_root: Path
    reports_dir: Path
    manifest_filename: str
    default_classes: list[str]
    condition_tags: list[str]
    iou_threshold: float
    random_seed: int
    dataset_versions_dir: Path
    default_condition: str
    evaluation_split: str


@dataclass(slots=True)
class DatasetInitResult:
    dataset_dir: str
    data_yaml: str
    manifest_path: str


@dataclass(slots=True)
class DatasetValidationSummary:
    data_config: str
    usable: bool
    issues: list[str]
    manifest_issues: list[str]
    label_errors: int
    label_warnings: int
    total_images: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_config": self.data_config,
            "usable": self.usable,
            "issues": list(self.issues),
            "manifest_issues": list(self.manifest_issues),
            "label_errors": self.label_errors,
            "label_warnings": self.label_warnings,
            "total_images": self.total_images,
        }


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    try:
        return config.get(key, default)
    except TypeError:
        return config.get(key) or default


def _config_path(config: Any) -> Path:
    for attr in ("config_path", "_config_file"):
        value = getattr(config, attr, None)
        if value:
            return Path(value)
    return Path.cwd() / "config.yaml"


def _project_root(config: Any) -> Path:
    config_file = _config_path(config)
    return config_file.parent if config_file.name else Path.cwd()


def _resolve_path(config: Any, raw_value: Any) -> Path:
    if raw_value in (None, ""):
        raise ValueError("configured path must not be empty")
    path = Path(str(raw_value or "")).expanduser()
    if path.is_absolute():
        return path
    return (_project_root(config) / path).resolve()


def _required_config(config: Any, key: str) -> Any:
    value = _config_get(config, key, None)
    if value in (None, ""):
        raise ValueError(f"{key} must be configured")
    return value


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value[key] for key in sorted(value)]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_str_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value)]


def _as_int_dict(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {str(key): int(raw or 0) for key, raw in value.items()}


def _optional_config_path(config: Any, raw_value: Any) -> Path | None:
    if raw_value in (None, ""):
        return None
    return _resolve_path(config, raw_value)


def _configured_eval_kwargs(config: Any) -> dict[str, Any]:
    key_map = {
        "validation.imgsz": ("imgsz", int),
        "validation.batch": ("batch", int),
        "validation.device": ("device", str),
        "validation.conf": ("conf_threshold", float),
        "validation.iou": ("iou_threshold", float),
        "validation.save_json": ("save_json", _as_bool),
        "validation.save_hybrid": ("save_hybrid", _as_bool),
        "validation.plots": ("plots", _as_bool),
    }
    kwargs: dict[str, Any] = {}
    for config_key, (arg_name, caster) in key_map.items():
        value = _config_get(config, config_key, None)
        if value in (None, ""):
            continue
        kwargs[arg_name] = resolve_validation_device(value) if arg_name == "device" else caster(value)
    return kwargs


def settings_from_config(config: Any) -> IndustrialExperimentSettings:
    prefix = "experiments.industrial_defect"
    default_condition = str(_config_get(config, f"{prefix}.default_condition", "") or "")
    condition_tags = [str(item) for item in (_required_config(config, f"{prefix}.condition_tags") or [])]
    if not default_condition and condition_tags:
        default_condition = str(condition_tags[0])
    if not default_condition:
        raise ValueError(f"{prefix}.default_condition must be configured when condition_tags is empty")
    return IndustrialExperimentSettings(
        dataset_root=_resolve_path(config, _required_config(config, f"{prefix}.dataset_root")),
        reports_dir=_resolve_path(config, _required_config(config, f"{prefix}.reports_dir")),
        manifest_filename=str(_required_config(config, f"{prefix}.manifest_filename")),
        default_classes=[str(item) for item in (_required_config(config, f"{prefix}.default_classes") or [])],
        condition_tags=condition_tags,
        iou_threshold=float(_required_config(config, f"{prefix}.iou_threshold")),
        random_seed=int(_required_config(config, f"{prefix}.random_seed")),
        dataset_versions_dir=_resolve_path(
            config,
            _config_get(config, f"{prefix}.dataset_versions_dir", _config_get(config, "paths.dataset_versions")),
        ),
        default_condition=default_condition,
        evaluation_split=str(_required_config(config, f"{prefix}.evaluation_split")),
    )


def _dataset_yaml_payload(classes: list[str]) -> dict[str, Any]:
    return {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {index: name for index, name in enumerate(classes)},
    }


def _dataset_root_from_yaml(data_config: str | Path) -> Path:
    yaml_path = Path(data_config)
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    root = Path(str(payload.get("path", "") or ""))
    if root.is_absolute():
        return root
    return (yaml_path.parent / root).resolve() if str(root) else yaml_path.parent.resolve()


def _classes_from_yaml(data_config: str | Path) -> list[str]:
    payload = yaml.safe_load(Path(data_config).read_text(encoding="utf-8")) or {}
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names)]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


class IndustrialExperimentService:
    def __init__(self, config: Any):
        self.config = config
        self.settings = settings_from_config(config)

    def init_dataset(self, name: str) -> DatasetInitResult:
        if not name.strip():
            raise ValueError("dataset name is required")
        if not self.settings.default_classes:
            raise ValueError("experiments.industrial_defect.default_classes must not be empty")
        dataset_dir = self.settings.dataset_root / name
        for split in ("train", "val", "test"):
            (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        data_yaml = dataset_dir / "data.yaml"
        data_yaml.write_text(
            yaml.safe_dump(
                _dataset_yaml_payload(self.settings.default_classes),
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        manifest_path = dataset_dir / self.settings.manifest_filename
        create_manifest_template(
            manifest_path,
            dataset_name=name,
            classes=self.settings.default_classes,
            condition_tags=self.settings.condition_tags,
            random_seed=self.settings.random_seed,
        )
        return DatasetInitResult(
            dataset_dir=str(dataset_dir.resolve()),
            data_yaml=str(data_yaml.resolve()),
            manifest_path=str(manifest_path.resolve()),
        )

    def validate_dataset(self, data_config: str | Path) -> DatasetValidationSummary:
        registry_result = validate_dataset_config(data_config, project_root=_project_root(self.config))
        dataset_root = _dataset_root_from_yaml(data_config)
        manifest_path = dataset_root / self.settings.manifest_filename
        manifest_issues: list[str] = []
        if manifest_path.is_file():
            manifest_issues = load_manifest(manifest_path).validate()
        else:
            manifest_issues.append(f"manifest file not found: {manifest_path}")
        validator = DatasetValidator(self.config)
        label_report = validator.validate(str(dataset_root), num_classes=max(1, len(_classes_from_yaml(data_config))))
        return DatasetValidationSummary(
            data_config=str(data_config),
            usable=registry_result.usable and not manifest_issues and not label_report.get("errors"),
            issues=list(registry_result.issues),
            manifest_issues=manifest_issues,
            label_errors=len(label_report.get("errors", []) or []),
            label_warnings=len(label_report.get("warnings", []) or []),
            total_images=int(label_report.get("total_images", 0) or 0),
        )

    def snapshot_dataset(self, data_config: str | Path, name: str | None = None, description: str = "") -> dict[str, Any]:
        dataset_root = _dataset_root_from_yaml(data_config)
        manager = DatasetVersionManager(
            datasets_dir=str(dataset_root),
            versions_dir=str(self.settings.dataset_versions_dir),
        )
        version = manager.create_version(
            name=name or dataset_root.name,
            description=description,
            images_dir=str(dataset_root / "images"),
            labels_dir=str(dataset_root / "labels"),
            classes_file=None,
            create_snapshot=True,
        )
        manifest_path = dataset_root / self.settings.manifest_filename
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
            manifest.dataset_version = version.version_id
            manifest.save(manifest_path)
        return {
            "version_id": version.version_id,
            "dataset_hash": version.dataset_hash,
            "snapshot_path": version.snapshot_path,
        }

    def import_mvtec_dataset(
        self,
        *,
        dataset_name: str,
        source_root: str | None = None,
        split_counts: dict[str, int] | None = None,
        classes: list[str] | None = None,
    ) -> MvtecImportResult:
        prefix = "experiments.industrial_defect.mvtec"
        effective_classes = classes or _as_str_list(_config_get(self.config, f"{prefix}.classes", []))
        if not effective_classes:
            effective_classes = list(self.settings.default_classes)
        effective_split_counts = split_counts or _as_int_dict(_required_config(self.config, f"{prefix}.split_counts"))
        settings = MvtecImportSettings(
            dataset_name=dataset_name,
            output_dir=self.settings.dataset_root / dataset_name,
            source_root=_optional_config_path(self.config, source_root),
            repo_id=str(_required_config(self.config, f"{prefix}.repo_id")),
            classes=effective_classes,
            condition_tags=_as_str_list(
                _config_get(self.config, f"{prefix}.condition_tags", self.settings.condition_tags)
            ),
            split_counts=effective_split_counts,
            random_seed=self.settings.random_seed,
            manifest_filename=self.settings.manifest_filename,
            source_cache_dir=_optional_config_path(self.config, _config_get(self.config, f"{prefix}.source_cache_dir", "")),
            class_map={
                str(key): str(value)
                for key, value in dict(_config_get(self.config, f"{prefix}.class_map", {}) or {}).items()
            },
            source_split=str(_config_get(self.config, f"{prefix}.source_split", "") or ""),
            download_workers=int(
                _required_config(
                    self.config,
                    f"{prefix}.download_workers",
                )
            ),
        )
        return MvtecImporter(settings).run()

    def run_smoke_comparison(
        self,
        *,
        data_config: str | None = None,
        stem: str | None = None,
        device: str | int | None = None,
    ) -> SmokeWorkflowResult:
        settings = self._smoke_settings(data_config=data_config, stem=stem, device=device)
        validation = self.validate_dataset(settings.data_config)
        if not validation.usable:
            raise ValueError(f"smoke dataset is not usable: {validation.to_dict()}")

        smoke_overrides = {
            "experiments.industrial_defect.reports_dir": str(settings.reports_dir),
            "validation.device": normalize_device(settings.device),
            "validation.imgsz": int(settings.imgsz),
            "validation.batch": int(settings.batch),
        }
        eval_config = ConfigOverlay(
            self.config,
            smoke_overrides,
        )
        eval_service = IndustrialExperimentService(eval_config)

        def eval_runner(run_name: str, model_path: Path, data_yaml: Path, labels_dir: Path) -> ExperimentRecord:
            return eval_service.evaluate_run(
                run_name=run_name,
                model_path=str(model_path),
                data_config=str(data_yaml),
                prediction_labels_dir=str(labels_dir),
            )

        runner = IndustrialSmokeRunner(
            settings,
            base_config=self.config,
            eval_runner=eval_runner,
            summarize_runner=eval_service.summarize_runs,
        )
        return runner.run()

    def _smoke_settings(
        self,
        *,
        data_config: str | None,
        stem: str | None,
        device: str | int | None,
    ) -> SmokeSettings:
        prefix = "experiments.industrial_defect.smoke"
        raw_data_config = data_config or _config_get(self.config, f"{prefix}.data_config", "")
        if raw_data_config:
            data_path = _resolve_path(self.config, raw_data_config)
        else:
            dataset_name = str(
                _config_get(
                    self.config,
                    f"{prefix}.dataset_name",
                    _config_get(self.config, "experiments.industrial_defect.default_dataset_name", ""),
                )
                or ""
            )
            if not dataset_name:
                raise ValueError(f"{prefix}.data_config or {prefix}.dataset_name must be configured")
            data_path = self.settings.dataset_root / dataset_name / "data.yaml"

        run_specs = [
            SmokeRunSpec(
                name=str(item.get("name", "") or ""),
                model_path=str(item.get("model_path", "") or ""),
                epochs=int(item.get("epochs", 0) or 0),
            )
            for item in _as_list(_required_config(self.config, f"{prefix}.runs"))
            if isinstance(item, dict)
        ]
        for run_spec in run_specs:
            if not run_spec.name or not run_spec.model_path or run_spec.epochs <= 0:
                raise ValueError(f"invalid smoke run spec: {run_spec}")

        return SmokeSettings(
            data_config=data_path,
            run_specs=run_specs,
            reports_dir=_resolve_path(
                self.config,
                _config_get(self.config, f"{prefix}.reports_dir", str(self.settings.reports_dir)),
            ),
            train_project=_resolve_path(self.config, _required_config(self.config, f"{prefix}.train_project")),
            predict_project=_resolve_path(self.config, _required_config(self.config, f"{prefix}.predict_project")),
            device=normalize_device(device if device not in (None, "") else _required_config(self.config, f"{prefix}.device")),
            imgsz=int(_required_config(self.config, f"{prefix}.imgsz")),
            batch=int(_required_config(self.config, f"{prefix}.batch")),
            fallback_batch=int(_required_config(self.config, f"{prefix}.fallback_batch")),
            amp=_as_bool(_required_config(self.config, f"{prefix}.amp")),
            optimizer=str(_required_config(self.config, f"{prefix}.optimizer")),
            summary_stem=stem or str(_required_config(self.config, f"{prefix}.summary_stem")),
            predict_conf=float(_required_config(self.config, f"{prefix}.predict_conf")),
            predict_iou=float(_required_config(self.config, f"{prefix}.predict_iou")),
        )

    def evaluate_run(
        self,
        *,
        run_name: str,
        model_path: str,
        data_config: str,
        prediction_labels_dir: str | None = None,
    ) -> ExperimentRecord:
        from yolov8.core.evaluator import ModelEvaluator
        from yolov8.utils.config_snapshot import ConfigSnapshotManager

        evaluator = ModelEvaluator(self.config)
        metrics_result = evaluator.evaluate_model(
            model_path=model_path,
            data_config=data_config,
            split=self.settings.evaluation_split,
            **_configured_eval_kwargs(self.config),
        )
        metrics = dict(metrics_result.get("metrics", {}) or {})
        speed = dict(metrics_result.get("speed", {}) or {})
        inference_ms = float(speed.get("inference", 0.0) or 0.0)
        dataset_root = _dataset_root_from_yaml(data_config)
        manifest_path = dataset_root / self.settings.manifest_filename
        dataset_version = (
            load_manifest(manifest_path).dataset_version
            if manifest_path.is_file()
            else ""
        )
        error_payload: dict[str, Any] = {}
        condition_payload: dict[str, dict[str, Any]] = {}
        if prediction_labels_dir:
            errors = analyze_detection_errors(
                data_config=data_config,
                prediction_labels_dir=prediction_labels_dir,
                manifest_path=manifest_path,
                split=self.settings.evaluation_split,
                iou_threshold=self.settings.iou_threshold,
                default_condition=self.settings.default_condition,
            )
            error_payload = errors.summary.to_dict()
            condition_payload = {
                condition: counter.to_dict()
                for condition, counter in errors.by_condition.items()
            }
        error_payload["inference_ms"] = inference_ms
        error_payload["fps"] = 1000.0 / inference_ms if inference_ms > 0 else 0.0
        snapshot = ConfigSnapshotManager().save_snapshot(
            operation_type="industrial_eval",
            config=getattr(self.config, "data", getattr(self.config, "config", {})),
            cli_args={
                "run_name": run_name,
                "model_path": model_path,
                "data_config": data_config,
                "evaluation_split": self.settings.evaluation_split,
            },
            additional_info={
                "metrics": metrics,
                "prediction_labels_dir": prediction_labels_dir,
            },
        )
        record = ExperimentRecord(
            run_name=run_name,
            model_path=model_path,
            data_config=data_config,
            metrics=metrics,
            error_summary=error_payload,
            condition_summary=condition_payload,
            dataset_version=dataset_version,
            config_snapshot=snapshot,
            created_at=datetime.now().isoformat(),
        )
        self.save_run_record(record)
        return record

    def run_record_path(self, run_name: str) -> Path:
        return self.settings.reports_dir / "runs" / run_name / "result.json"

    def save_run_record(self, record: ExperimentRecord) -> Path:
        path = self.run_record_path(record.run_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load_run_records(self, run_names: list[str]) -> list[ExperimentRecord]:
        records = []
        for run_name in run_names:
            path = self.run_record_path(run_name)
            if not path.is_file():
                raise FileNotFoundError(f"run record not found: {path}")
            records.append(load_experiment_record(path))
        return records

    def summarize_runs(self, run_names: list[str], stem: str = "industrial_summary") -> ReportBundle:
        return export_experiment_summary(self.load_run_records(run_names), self.settings.reports_dir, stem)


__all__ = [
    "DatasetInitResult",
    "DatasetValidationSummary",
    "IndustrialExperimentService",
    "IndustrialExperimentSettings",
    "MvtecImportResult",
    "SmokeWorkflowResult",
    "settings_from_config",
]
