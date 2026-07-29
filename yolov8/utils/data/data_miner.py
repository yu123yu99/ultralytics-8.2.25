"""Frame redundancy and hard-example mining with safe image persistence."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from threading import RLock
from typing import Any, Optional
from uuid import uuid4

import cv2
import numpy as np

from yolov8.utils.data.data_miner_config import DataMinerSettings


_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


class DataMiner:
    """Select non-redundant frames and persist verified hard examples."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        config: Any = None,
        project_root: str | Path | None = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = DataMinerSettings.from_config(config)
        configured_root = (
            Path(project_root).expanduser()
            if project_root is not None
            else Path(self.settings.project_root).expanduser()
        )
        self.project_root = configured_root.resolve()
        configured_output = (
            Path(output_dir).expanduser()
            if output_dir is not None
            else Path(self.settings.output_dir)
        )
        candidate_output = (
            configured_output
            if configured_output.is_absolute()
            else self.project_root / configured_output
        )
        if candidate_output.is_symlink():
            raise ValueError("Data miner output directory cannot be a symbolic link")
        self.output_dir = candidate_output.resolve()
        self._ensure_within_project(self.output_dir)
        if self.output_dir.exists() and not self.output_dir.is_dir():
            raise NotADirectoryError(
                f"Data miner output path is not a directory: {self.output_dir}"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.last_frame_feat: Optional[np.ndarray] = None
        self._lock = RLock()
        self._frames_evaluated = 0
        self._redundant_frames = 0
        self._hard_examples = 0
        self._saved_samples = 0
        self.logger.info("Data miner initialized: %s", self.output_dir)

    def is_redundant(
        self,
        frame: np.ndarray,
        threshold: Optional[float] = None,
    ) -> bool:
        """Return whether a frame matches the last accepted frame."""

        threshold_value = self._probability(
            self.settings.redundancy_threshold if threshold is None else threshold,
            "threshold",
        )
        normalized = self._normalize_frame(frame)
        with self._lock:
            histogram = self._frame_histogram(normalized)
            self._frames_evaluated += 1
            if self.last_frame_feat is None:
                self.last_frame_feat = histogram
                return False
            similarity = float(
                cv2.compareHist(
                    self.last_frame_feat,
                    histogram,
                    cv2.HISTCMP_CORREL,
                )
            )
            if math.isfinite(similarity) and similarity >= threshold_value:
                self._redundant_frames += 1
                return True
            self.last_frame_feat = histogram
            return False

    def reset_reference(self) -> None:
        """Clear the accepted-frame reference without resetting counters."""

        with self._lock:
            self.last_frame_feat = None

    def is_hard_example(
        self,
        results: Any,
        conf_range: Optional[tuple[float, float]] = None,
    ) -> bool:
        """Return whether any result contains a finite confidence in the hard range."""

        lower, upper = self._confidence_range(conf_range)
        if isinstance(results, (list, tuple)):
            hard = any(
                self._result_has_hard_confidence(result, lower, upper)
                for result in results
            )
        else:
            hard = self._result_has_hard_confidence(results, lower, upper)
        if hard:
            with self._lock:
                self._hard_examples += 1
        return hard

    def save_mining_result(
        self,
        frame: np.ndarray,
        prefix: Optional[str] = None,
    ) -> Path:
        """Encode and atomically save one mined frame."""

        normalized = self._normalize_frame(frame)
        safe_prefix = self._prefix(
            self.settings.default_prefix if prefix is None else prefix
        )
        self._validate_output_directory()
        extension = self.settings.image_extension
        parameters = (
            [cv2.IMWRITE_JPEG_QUALITY, self.settings.jpeg_quality]
            if extension in {".jpg", ".jpeg"}
            else []
        )
        try:
            encoded, buffer = cv2.imencode(extension, normalized, parameters)
        except cv2.error as exc:
            raise OSError("Unable to encode mined frame") from exc
        if not encoded or buffer is None or buffer.size == 0:
            raise OSError("Unable to encode mined frame")
        filename = f"{safe_prefix}_{uuid4().hex}{extension}"
        destination = self.output_dir / filename
        temporary = self.output_dir / f".{filename}.{uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(buffer.tobytes())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        if not destination.is_file() or destination.stat().st_size == 0:
            raise OSError(f"Mined frame was not persisted: {destination}")
        with self._lock:
            self._saved_samples += 1
        self.logger.info("Saved mined frame: %s", destination)
        return destination

    def get_statistics(self) -> dict[str, int]:
        """Return a thread-safe snapshot of runtime counters."""

        with self._lock:
            return {
                "frames_evaluated": self._frames_evaluated,
                "redundant_frames": self._redundant_frames,
                "hard_examples": self._hard_examples,
                "saved_samples": self._saved_samples,
            }

    def _frame_histogram(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            grayscale = frame
        elif frame.shape[2] == 1:
            grayscale = frame[:, :, 0]
        elif frame.shape[2] == 3:
            grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            grayscale = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        resized = cv2.resize(
            grayscale,
            (self.settings.frame_width, self.settings.frame_height),
            interpolation=cv2.INTER_AREA,
        )
        histogram = cv2.calcHist(
            [resized],
            [0],
            None,
            [self.settings.histogram_bins],
            [0, 256],
        )
        cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
        return histogram

    @staticmethod
    def _normalize_frame(frame: Any) -> np.ndarray:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a numpy array")
        if frame.size == 0:
            raise ValueError("frame cannot be empty")
        if frame.ndim not in {2, 3}:
            raise ValueError("frame must be a grayscale, BGR, or BGRA image")
        if frame.ndim == 3 and frame.shape[2] not in {1, 3, 4}:
            raise ValueError("frame must have 1, 3, or 4 channels")
        if np.issubdtype(frame.dtype, np.bool_) or not (
            np.issubdtype(frame.dtype, np.integer)
            or np.issubdtype(frame.dtype, np.floating)
        ):
            raise TypeError("frame dtype must be numeric")
        values = np.asarray(frame)
        if np.issubdtype(values.dtype, np.floating):
            if not np.isfinite(values).all():
                raise ValueError("frame must contain only finite values")
            minimum = float(values.min())
            maximum = float(values.max())
            if minimum < 0.0 or maximum > 255.0:
                raise ValueError("frame values must stay within [0, 255]")
            if maximum <= 1.0:
                values = values * 255.0
        else:
            minimum = int(values.min())
            maximum = int(values.max())
            if minimum < 0 or maximum > 255:
                raise ValueError("frame values must stay within [0, 255]")
        return np.ascontiguousarray(values.astype(np.uint8, copy=False))

    def _confidence_range(
        self,
        conf_range: Optional[tuple[float, float]],
    ) -> tuple[float, float]:
        values: Any = (
            (
                self.settings.hard_confidence_min,
                self.settings.hard_confidence_max,
            )
            if conf_range is None
            else conf_range
        )
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or len(values) != 2
        ):
            raise ValueError("conf_range must contain exactly two probabilities")
        lower = self._probability(values[0], "conf_range lower bound")
        upper = self._probability(values[1], "conf_range upper bound")
        if lower > upper:
            raise ValueError("conf_range lower bound cannot exceed upper bound")
        return lower, upper

    @staticmethod
    def _result_has_hard_confidence(
        result: Any,
        lower: float,
        upper: float,
    ) -> bool:
        boxes = getattr(result, "boxes", None)
        confidences = getattr(boxes, "conf", None)
        if confidences is None:
            return False
        try:
            for method_name in ("detach", "cpu", "numpy"):
                method = getattr(confidences, method_name, None)
                if callable(method):
                    confidences = method()
            values = np.asarray(confidences, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("Result confidences must be numeric") from exc
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return False
        return bool(np.any((finite_values >= lower) & (finite_values <= upper)))

    def _prefix(self, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("prefix must be a string")
        prefix = value.strip()
        if (
            not prefix
            or len(prefix) > self.settings.max_prefix_length
            or _PREFIX_PATTERN.fullmatch(prefix) is None
        ):
            raise ValueError(
                "prefix must contain only letters, digits, underscores, and hyphens"
            )
        return prefix

    def _validate_output_directory(self) -> None:
        if self.output_dir.is_symlink():
            raise ValueError("Data miner output directory cannot be a symbolic link")
        self._ensure_within_project(self.output_dir)
        if not self.output_dir.is_dir():
            raise NotADirectoryError(
                f"Data miner output path is not a directory: {self.output_dir}"
            )

    def _ensure_within_project(self, path: Path) -> None:
        try:
            path.resolve().relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(
                f"Data miner path must stay within the project boundary: {path}"
            ) from exc

    @staticmethod
    def _probability(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite probability")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite probability") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{name} must be a finite probability")
        return number


def example_usage(
    video_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    config: Any = None,
    project_root: str | Path | None = None,
) -> int:
    """Run deterministic redundancy selection for a video and release the handle."""

    source = Path(video_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Video source not found: {source}")
    miner = DataMiner(
        output_dir,
        config=config,
        project_root=project_root,
    )
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Unable to open video source: {source}")
    accepted = 0
    try:
        while True:
            readable, frame = capture.read()
            if not readable:
                break
            if miner.is_redundant(frame):
                continue
            accepted += 1
    finally:
        capture.release()
    return accepted


__all__ = [
    "DataMiner",
    "example_usage",
]
