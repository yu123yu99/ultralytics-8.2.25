"""GPU smoke comparison runner for industrial defect experiments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from yolov8.experiments.industrial_reports import ExperimentRecord, ReportBundle


@dataclass(slots=True)
class SmokeRunSpec:
    name: str
    model_path: str
    epochs: int


@dataclass(slots=True)
class SmokeSettings:
    data_config: Path
    run_specs: list[SmokeRunSpec]
    reports_dir: Path
    train_project: Path
    predict_project: Path
    device: Any
    imgsz: int
    batch: int
    fallback_batch: int
    amp: bool
    optimizer: str
    summary_stem: str
    predict_conf: float
    predict_iou: float


@dataclass(slots=True)
class SmokeRunResult:
    run_name: str
    batch_used: int
    best_weights: str
    results_csv: str
    prediction_labels: str
    record: ExperimentRecord
    retried_after_oom: bool = False


@dataclass(slots=True)
class SmokeWorkflowResult:
    runs: list[SmokeRunResult]
    summary: ReportBundle

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConfigOverlay:
    """Read-only config wrapper with temporary overrides for one smoke run."""

    def __init__(self, base_config: Any, overrides: dict[str, Any]):
        self._base_config = base_config
        self._overrides = dict(overrides)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._overrides:
            return self._overrides[key]
        if hasattr(self._base_config, "get"):
            return self._base_config.get(key, default)
        return default

    @property
    def data(self) -> dict[str, Any]:
        base_data = getattr(self._base_config, "data", getattr(self._base_config, "config", {}))
        data = deepcopy(base_data) if isinstance(base_data, dict) else {}
        for key, value in self._overrides.items():
            cursor = data
            parts = key.split(".")
            for part in parts[:-1]:
                next_value = cursor.setdefault(part, {})
                if not isinstance(next_value, dict):
                    next_value = {}
                    cursor[part] = next_value
                cursor = next_value
            cursor[parts[-1]] = value
        return data

    @property
    def config(self) -> dict[str, Any]:
        return self.data

    @property
    def config_path(self) -> str:
        return str(getattr(self._base_config, "config_path", "config.yaml"))

    @property
    def _config_file(self) -> Any:
        return getattr(self._base_config, "_config_file", Path(self.config_path))


TrainRunner = Callable[[dict[str, Any]], Path | str | None]
PredictRunner = Callable[[str, Path, Path, str], Path | str]
EvalRunner = Callable[[str, Path, Path, Path], ExperimentRecord]
SummarizeRunner = Callable[[list[str], str], ReportBundle]
CudaChecker = Callable[[str], bool]


def normalize_device(value: Any) -> str:
    if value in (None, ""):
        return "auto"
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def _requires_cuda(device: str) -> bool:
    normalized = device.lower()
    return normalized.isdigit() or normalized.startswith("cuda")


def _default_cuda_checker(device: str) -> bool:
    if not _requires_cuda(device):
        return True
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def _is_cuda_oom(exc: Exception) -> bool:
    message = str(exc).lower()
    return "cuda" in message and ("out of memory" in message or "oom" in message)


def _test_source_from_data_yaml(data_config: Path) -> Path:
    payload = yaml.safe_load(data_config.read_text(encoding="utf-8")) or {}
    root = Path(str(payload.get("path", "") or ""))
    if not root.is_absolute():
        root = (data_config.parent / root).resolve() if str(root) else data_config.parent.resolve()
    split_path = str(payload.get("test", "") or payload.get("val", "") or "")
    return (root / split_path).resolve() if split_path else root


class IndustrialSmokeRunner:
    """Run a small train-predict-eval-summary workflow for multiple YOLO specs."""

    def __init__(
        self,
        settings: SmokeSettings,
        *,
        base_config: Any | None = None,
        train_runner: TrainRunner | None = None,
        predict_runner: PredictRunner | None = None,
        eval_runner: EvalRunner | None = None,
        summarize_runner: SummarizeRunner | None = None,
        cuda_checker: CudaChecker | None = None,
    ):
        self.settings = settings
        self.base_config = base_config
        self.train_runner = train_runner or self._train_with_platform
        self.predict_runner = predict_runner or self._predict_with_ultralytics
        self.eval_runner = eval_runner
        self.summarize_runner = summarize_runner
        self.cuda_checker = cuda_checker or _default_cuda_checker

    def run(self) -> SmokeWorkflowResult:
        self._validate_settings()
        device = normalize_device(self.settings.device)
        if _requires_cuda(device) and not self.cuda_checker(device):
            raise RuntimeError(f"CUDA device is not available for smoke run: {device}")

        results: list[SmokeRunResult] = []
        for spec in self.settings.run_specs:
            run_result = self._run_one(spec, device)
            results.append(run_result)
        summary = self._summarize([item.run_name for item in results])
        return SmokeWorkflowResult(runs=results, summary=summary)

    def _validate_settings(self) -> None:
        if not self.settings.data_config.is_file():
            raise FileNotFoundError(f"data_config not found: {self.settings.data_config}")
        if not self.settings.run_specs:
            raise ValueError("at least one smoke run spec is required")
        if self.eval_runner is None:
            raise ValueError("eval_runner is required")
        if self.summarize_runner is None:
            raise ValueError("summarize_runner is required")

    def _run_one(self, spec: SmokeRunSpec, device: str) -> SmokeRunResult:
        retried = False
        batch = self.settings.batch
        try:
            train_dir = self._train(spec, device, batch)
        except Exception as exc:
            if not _is_cuda_oom(exc) or self.settings.fallback_batch >= batch:
                raise
            retried = True
            batch = self.settings.fallback_batch
            train_dir = self._train(spec, device, batch)

        run_dir = Path(train_dir) if train_dir else self.settings.train_project / spec.name
        best_weights = run_dir / "weights" / "best.pt"
        results_csv = run_dir / "results.csv"
        if not best_weights.is_file():
            raise FileNotFoundError(f"best weights not found after smoke training: {best_weights}")
        if not results_csv.is_file():
            raise FileNotFoundError(f"results.csv not found after smoke training: {results_csv}")
        prediction_labels = Path(
            self.predict_runner(spec.name, best_weights, self.settings.data_config, device)
        )
        record = self.eval_runner(spec.name, best_weights, self.settings.data_config, prediction_labels)
        return SmokeRunResult(
            run_name=spec.name,
            batch_used=batch,
            best_weights=str(best_weights.resolve()),
            results_csv=str(results_csv.resolve()),
            prediction_labels=str(prediction_labels.resolve()),
            record=record,
            retried_after_oom=retried,
        )

    def _train(self, spec: SmokeRunSpec, device: str, batch: int) -> Path | str | None:
        overrides = self._train_overrides(spec, device, batch)
        return self.train_runner(overrides)

    def _train_overrides(self, spec: SmokeRunSpec, device: str, batch: int) -> dict[str, Any]:
        data_config = str(self.settings.data_config.resolve())
        train_project = str(self.settings.train_project.resolve())
        return {
            "training.model_path": spec.model_path,
            "training.name": spec.name,
            "training.epochs": int(spec.epochs),
            "training.batch_size": int(batch),
            "training.batch": int(batch),
            "training.imgsz": int(self.settings.imgsz),
            "training.data_config": data_config,
            "training.device": device,
            "training.amp": bool(self.settings.amp),
            "training.optimizer": self.settings.optimizer,
            "training.project": train_project,
            "paths.data_config": data_config,
            "data.dataset_path": data_config,
            "validation.device": device,
            "validation.imgsz": int(self.settings.imgsz),
            "validation.batch": int(batch),
        }

    def _train_with_platform(self, overrides: dict[str, Any]) -> Path:
        if self.base_config is None:
            raise ValueError("base_config is required for platform training")
        from yolov8.core.trainer import YOLOTrainer

        overlay = ConfigOverlay(self.base_config, overrides)
        YOLOTrainer(overlay).run()
        return Path(str(overrides["training.project"])) / str(overrides["training.name"])

    def _predict_with_ultralytics(self, run_name: str, model_path: Path, data_config: Path, device: str) -> Path:
        from yolov8.utils.model_loader import load_yolo_module_with_retry

        _module, yolo_cls = load_yolo_module_with_retry()
        if yolo_cls is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module")
        model = yolo_cls(str(model_path))
        model.predict(
            source=str(_test_source_from_data_yaml(data_config)),
            imgsz=int(self.settings.imgsz),
            device=device,
            conf=float(self.settings.predict_conf),
            iou=float(self.settings.predict_iou),
            save=True,
            save_txt=True,
            project=str(self.settings.predict_project.resolve()),
            name=f"{run_name}_test",
            exist_ok=True,
        )
        labels_dir = self.settings.predict_project / f"{run_name}_test" / "labels"
        if not labels_dir.is_dir():
            raise FileNotFoundError(f"prediction labels not found after smoke prediction: {labels_dir}")
        return labels_dir

    def _summarize(self, run_names: list[str]) -> ReportBundle:
        if self.summarize_runner is None:
            raise ValueError("summarize_runner is required")
        return self.summarize_runner(run_names, self.settings.summary_stem)


__all__ = [
    "ConfigOverlay",
    "IndustrialSmokeRunner",
    "SmokeRunResult",
    "SmokeRunSpec",
    "SmokeSettings",
    "SmokeWorkflowResult",
    "normalize_device",
]
