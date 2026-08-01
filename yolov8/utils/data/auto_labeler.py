"""Transactional model-assisted labeling for image datasets."""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.data.dataset_auto_label_config import DatasetAutoLabelSettings
from yolov8.data.dataset_generation_store import (
    DatasetGenerationStore,
    GenerationSourceSnapshot,
)
from yolov8.utils.common.hashing import hash_text
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


class AutoLabeler:
    """Generate complete YOLO label trees and install them atomically."""

    def __init__(
        self,
        model_path: str | None,
        device: str | None = None,
        *,
        cfg: Any = None,
        model: Any = None,
        store: DatasetGenerationStore | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        self.cfg = cfg
        self.settings = DatasetAutoLabelSettings.from_config(cfg)
        self.model_path = str(model_path).strip() if model_path is not None else ""
        self.device = device or self.settings.device
        self._runtime: RawInferenceRuntime | None = None
        if model is None:
            runtime_device = (
                None if str(self.device).strip().casefold() == "auto" else self.device
            )
            runtime = load_raw_inference_runtime(
                model_path,
                cfg,
                device=runtime_device,
                runtime_factory=runtime_factory,
            )
            self._runtime = runtime
            self.model_path = str(runtime.active_model_path or "")
            model = runtime
        self.model = model
        self.store = store or DatasetGenerationStore()
        self.logger = logger

    def close(self) -> None:
        """Release an internally owned inference runtime."""

        runtime = self._runtime
        self._runtime = None
        if runtime is not None:
            runtime.release()
            self.model = None

    release = close

    def __enter__(self) -> "AutoLabeler":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _runtime_settings(self) -> DatasetAutoLabelSettings:
        settings = getattr(self, "settings", None)
        if isinstance(settings, DatasetAutoLabelSettings):
            return settings
        settings = DatasetAutoLabelSettings.from_config(getattr(self, "cfg", None))
        self.settings = settings
        return settings

    @staticmethod
    def _confidence(value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError("Auto-label confidence must be numeric")
        parsed = float(value)
        if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
            raise ValueError("Auto-label confidence must be between 0 and 1")
        return parsed

    @staticmethod
    def _class_names(model: Any) -> tuple[str, ...]:
        value = getattr(model, "names", None)
        if isinstance(value, dict):
            try:
                keyed = {int(key): str(name).strip() for key, name in value.items()}
            except (TypeError, ValueError):
                return ()
            if sorted(keyed) != list(range(len(keyed))):
                return ()
            names = tuple(keyed[index] for index in range(len(keyed)))
        elif isinstance(value, (list, tuple)):
            names = tuple(str(name).strip() for name in value)
        else:
            return ()
        if not names or any(not name for name in names):
            return ()
        return names

    def _model_identity(self) -> tuple[dict[str, Any], GenerationSourceSnapshot | None]:
        model_path = str(getattr(self, "model_path", "") or "").strip()
        if model_path:
            candidate = Path(model_path).expanduser()
            if candidate.is_file():
                snapshot = GenerationSourceSnapshot.capture(candidate)
                return {"kind": "file", **snapshot.record()}, snapshot
        model = getattr(self, "model", None)
        return {
            "kind": "runtime",
            "model_path": model_path,
            "model_class": (
                f"{model.__class__.__module__}.{model.__class__.__qualname__}"
                if model is not None
                else "unknown"
            ),
        }, None

    @staticmethod
    def _failure(started_at: float, output: Path, message: str) -> dict[str, Any]:
        return {
            "success": False,
            "status": "failed",
            "error": message,
            "output_dir": str(output.resolve()),
            "processed_images": 0,
            "labels_written": 0,
            "detections_written": 0,
            "elapsed_seconds": time.monotonic() - started_at,
        }

    def run_on_folder(
        self,
        input_dir: str,
        output_dir: str,
        conf: float = 0.25,
        *,
        overwrite: bool | None = None,
        progress: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        output = Path(output_dir).expanduser()
        try:
            settings = self._runtime_settings()
            store = getattr(self, "store", None) or DatasetGenerationStore()
            self.store = store
            runtime_logger = getattr(self, "logger", logger)
            confidence = self._confidence(conf)
            image_root = Path(input_dir).expanduser().resolve(strict=True)
            if not image_root.is_dir():
                raise ValueError(f"Auto-label input is not a directory: {image_root}")
            resolved_output = output.resolve()
            if (
                resolved_output == image_root
                or self._is_within(resolved_output, image_root)
                or self._is_within(image_root, resolved_output)
            ):
                raise ValueError("Auto-label input and output directories cannot overlap")
            images = iter_image_files(
                image_root,
                recursive=settings.recursive,
                config=getattr(self, "cfg", None),
            )
            if not images:
                raise ValueError("Auto-label input contains no configured images")
            if len(images) > settings.max_images:
                raise ValueError("Auto-label image count exceeds the configured limit")

            snapshots: list[GenerationSourceSnapshot] = []
            relative_labels: list[Path] = []
            label_keys: dict[str, Path] = {}
            for image in images:
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Auto-labeling was cancelled")
                snapshot = GenerationSourceSnapshot.capture(image)
                if not self._is_within(snapshot.path, image_root):
                    raise ValueError(f"Auto-label image escapes its root: {image}")
                relative = snapshot.path.relative_to(image_root).with_suffix(
                    settings.label_extension
                )
                key = relative.as_posix().casefold()
                previous = label_keys.get(key)
                if previous is not None and settings.fail_on_duplicate_stems:
                    raise ValueError(
                        "Auto-label inputs contain colliding relative stems: "
                        f"{previous} and {snapshot.path}"
                    )
                label_keys[key] = snapshot.path
                if key in {
                    settings.classes_filename.casefold(),
                    settings.manifest_filename.casefold(),
                    settings.report_filename.casefold(),
                }:
                    raise ValueError(f"Auto-label output collides with metadata: {relative}")
                snapshots.append(snapshot)
                relative_labels.append(relative)

            model_identity, model_snapshot = self._model_identity()
            class_names = self._class_names(self.model)
            fingerprint_payload = {
                "schema_version": 1,
                "operation": "dataset_auto_label",
                "image_root": str(image_root),
                "model": model_identity,
                "device": str(getattr(self, "device", settings.device)),
                "confidence": confidence,
                "iou_threshold": settings.iou_threshold,
                "image_size": settings.image_size,
                "write_empty_labels": settings.write_empty_labels,
                "class_names": list(class_names),
                "sources": [snapshot.record() for snapshot in snapshots],
            }
            fingerprint = hash_text(
                json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True)
            )
            replace_existing = settings.overwrite if overwrite is None else bool(overwrite)
            if resolved_output.exists() and settings.reuse_if_unchanged:
                valid, reason, existing_report = store.validate_existing(
                    resolved_output,
                    settings.manifest_filename,
                    settings.report_filename,
                    fingerprint,
                )
                if valid:
                    return {
                        **(existing_report or {}),
                        "success": True,
                        "status": "unchanged",
                        "output_dir": str(resolved_output),
                        "manifest_file": str(
                            resolved_output / settings.manifest_filename
                        ),
                        "report_file": str(resolved_output / settings.report_filename),
                    }
                if not replace_existing and any(resolved_output.iterdir()):
                    raise FileExistsError(reason)

            processed = 0
            labels_written = 0
            detections_written = 0
            empty_labels = 0
            with store.transaction(
                resolved_output,
                manifest_filename=settings.manifest_filename,
                report_filename=settings.report_filename,
                overwrite=replace_existing,
                replace_attempts=settings.transaction_retry_attempts,
                replace_delay_seconds=settings.transaction_retry_delay_seconds,
            ) as transaction:
                if model_snapshot is not None:
                    transaction.add_source(model_snapshot)
                total = len(snapshots)
                for index, (snapshot, relative) in enumerate(
                    zip(snapshots, relative_labels),
                    start=1,
                ):
                    if should_cancel is not None and should_cancel():
                        raise RuntimeError("Auto-labeling was cancelled")
                    transaction.add_source(snapshot)
                    predict_kwargs: dict[str, Any] = {
                        "conf": confidence,
                        "iou": settings.iou_threshold,
                        "imgsz": settings.image_size,
                        "verbose": False,
                    }
                    device = str(getattr(self, "device", settings.device))
                    if device.casefold() != "auto":
                        predict_kwargs["device"] = device
                    results = list(self.model.predict(str(snapshot.path), **predict_kwargs))
                    if len(results) != 1:
                        raise ValueError(
                            f"Auto-label model returned {len(results)} results for one image"
                        )
                    destination = transaction.reserve_path(relative)
                    details = self._save_yolo_labels(results[0], destination)
                    if destination.is_file():
                        transaction.register_reserved_path(relative)
                        labels_written += 1
                        detections = int((details or {}).get("detections", 0))
                        detections_written += detections
                        empty_labels += int(detections == 0)
                    elif settings.write_empty_labels:
                        raise OSError(f"Auto-label output was not written: {relative}")
                    processed += 1
                    if progress is not None:
                        progress(index, total)
                    if index == total or index % settings.progress_interval == 0:
                        runtime_logger.info("Auto-label progress: %s/%s", index, total)

                if class_names:
                    transaction.write_text(
                        Path(settings.classes_filename),
                        "\n".join(class_names) + "\n",
                    )
                created_at = datetime.now(timezone.utc).isoformat()
                manifest = {
                    **fingerprint_payload,
                    "created_at": created_at,
                    "fingerprint": fingerprint,
                }
                report = {
                    "schema_version": 1,
                    "operation": "dataset_auto_label",
                    "status": "ok",
                    "created_at": created_at,
                    "fingerprint": fingerprint,
                    "input_dir": str(image_root),
                    "output_dir": str(resolved_output),
                    "total_images": total,
                    "processed_images": processed,
                    "labels_written": labels_written,
                    "empty_labels": empty_labels,
                    "detections_written": detections_written,
                    "class_names": list(class_names),
                }
                transaction.commit(
                    manifest,
                    report,
                    should_cancel=should_cancel,
                )
            return {
                **report,
                "success": True,
                "status": "ok",
                "manifest_file": str(resolved_output / settings.manifest_filename),
                "report_file": str(resolved_output / settings.report_filename),
                "elapsed_seconds": time.monotonic() - started_at,
            }
        except Exception as exc:
            getattr(self, "logger", logger).error("Auto-labeling failed: %s", exc)
            return self._failure(started_at, output, str(exc))

    def _save_yolo_labels(
        self,
        result: Any,
        output_txt_path: Path,
    ) -> dict[str, int]:
        settings = self._runtime_settings()
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            if settings.write_empty_labels:
                output_txt_path.write_text("", encoding="utf-8")
            return {"detections": 0, "invalid": 0}

        coordinates = np.asarray(boxes.xywhn.cpu().numpy(), dtype=np.float64)
        classes = np.asarray(boxes.cls.cpu().numpy(), dtype=np.float64).reshape(-1)
        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError("Auto-label model returned invalid normalized boxes")
        if len(coordinates) != len(classes):
            raise ValueError("Auto-label model returned mismatched boxes and classes")
        if len(coordinates) > settings.max_detections_per_image:
            raise ValueError("Auto-label detections exceed the configured per-image limit")

        lines: list[str] = []
        invalid = 0
        for class_value, values in zip(classes, coordinates):
            class_id = int(class_value)
            valid = (
                math.isfinite(float(class_value))
                and class_value == class_id
                and class_id >= 0
                and np.isfinite(values).all()
                and 0.0 <= float(values[0]) <= 1.0
                and 0.0 <= float(values[1]) <= 1.0
                and 0.0 < float(values[2]) <= 1.0
                and 0.0 < float(values[3]) <= 1.0
            )
            if not valid:
                invalid += 1
                if settings.fail_on_invalid_predictions:
                    raise ValueError("Auto-label model returned an invalid detection")
                continue
            x, y, width, height = (float(value) for value in values)
            lines.append(
                f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}"
            )
        if lines or settings.write_empty_labels:
            content = "\n".join(lines)
            output_txt_path.write_text(content + ("\n" if content else ""), encoding="utf-8")
        return {"detections": len(lines), "invalid": invalid}


__all__ = ["AutoLabeler"]
