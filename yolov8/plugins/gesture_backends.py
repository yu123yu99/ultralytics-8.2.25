"""MediaPipe Tasks adapters used by the gesture plugin."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

from yolov8.plugins import PluginNotAvailable


@dataclass(frozen=True)
class LandmarkList:
    """Compatibility shape consumed by the gesture recognizer."""

    landmark: list[Any]


@dataclass(frozen=True)
class HandsProcessResult:
    """Compatibility result matching the former Solutions API."""

    multi_hand_landmarks: list[LandmarkList] | None


class MediaPipeTasksHandTracker:
    """Video-mode hand landmark tracker backed by MediaPipe Tasks."""

    def __init__(
        self,
        model_path: str | Path,
        max_num_hands: int,
        detection_confidence: float,
        tracking_confidence: float,
        model_url: str,
        model_sha256: str,
        auto_download: bool,
        download_timeout_sec: float,
        download_chunk_bytes: int,
    ) -> None:
        path = Path(model_path).expanduser().resolve()
        _ensure_model_asset(
            path=path,
            url=model_url,
            expected_sha256=model_sha256,
            auto_download=auto_download,
            timeout_sec=download_timeout_sec,
            chunk_bytes=download_chunk_bytes,
        )

        try:
            import mediapipe as mp

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=int(max_num_hands),
                min_hand_detection_confidence=float(detection_confidence),
                min_hand_presence_confidence=float(detection_confidence),
                min_tracking_confidence=float(tracking_confidence),
            )
            self._mediapipe = mp
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except PluginNotAvailable:
            raise
        except Exception as exc:
            raise PluginNotAvailable(f"MediaPipe 手部关键点后端初始化失败: {exc}") from exc
        self._last_timestamp_ms = 0

    def process(self, rgb_frame) -> HandsProcessResult:
        timestamp_ms = time.monotonic_ns() // 1_000_000
        self._last_timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        image = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB,
            data=rgb_frame,
        )
        result = self._landmarker.detect_for_video(image, self._last_timestamp_ms)
        if not result.hand_landmarks:
            return HandsProcessResult(multi_hand_landmarks=None)
        landmarks = [LandmarkList(list(hand)) for hand in result.hand_landmarks]
        return HandsProcessResult(multi_hand_landmarks=landmarks)

    def close(self) -> None:
        self._landmarker.close()


def _ensure_model_asset(
    path: Path,
    url: str,
    expected_sha256: str,
    auto_download: bool,
    timeout_sec: float,
    chunk_bytes: int,
) -> None:
    expected = expected_sha256.strip().lower()
    if not expected:
        raise PluginNotAvailable("手势模型 SHA-256 配置不能为空")
    if path.is_file() and _file_sha256(path, chunk_bytes) == expected:
        return
    if not auto_download:
        raise PluginNotAvailable(f"手势识别模型缺失或校验失败: {path}")
    if urlparse(url).scheme.lower() != "https":
        raise PluginNotAvailable("手势模型下载地址必须使用 HTTPS")
    if timeout_sec <= 0 or chunk_bytes <= 0:
        raise PluginNotAvailable("手势模型下载超时与分块大小必须大于 0")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".download")
    digest = hashlib.sha256()
    try:
        with urlopen(url, timeout=timeout_sec) as response, temporary_path.open("wb") as output:
            while True:
                chunk = response.read(chunk_bytes)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest().lower()
        if actual != expected:
            raise PluginNotAvailable(
                f"手势模型校验失败: expected={expected}, actual={actual}"
            )
        os.replace(temporary_path, path)
    except PluginNotAvailable:
        raise
    except Exception as exc:
        raise PluginNotAvailable(f"手势模型下载失败: {exc}") from exc
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _file_sha256(path: Path, chunk_bytes: int) -> str:
    if chunk_bytes <= 0:
        raise PluginNotAvailable("手势模型校验分块大小必须大于 0")
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        while True:
            chunk = model_file.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


__all__ = [
    "HandsProcessResult",
    "LandmarkList",
    "MediaPipeTasksHandTracker",
]
