#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download and validate the model fixture used by integration tests."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import urllib.request
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True, slots=True)
class ModelFixtureSettings:
    name: str
    url: str
    sha256: str
    destination_dir: Path
    minimum_bytes: int
    chunk_bytes: int
    download_timeout_sec: float


def _configured_value(config, key: str, environment_name: str):
    environment_value = os.environ.get(environment_name)
    if environment_value is not None:
        return environment_value
    return config.get(key)


def load_model_fixture_settings() -> ModelFixtureSettings:
    from yolov8.utils.common.env_config import get_config_manager

    config = get_config_manager()
    prefix = "test.model_fixture"
    destination_dir = Path(
        str(_configured_value(config, f"{prefix}.destination_dir", "YOLO_TEST_MODEL_DIR"))
    ).expanduser()
    if not destination_dir.is_absolute():
        destination_dir = PROJECT_ROOT / destination_dir

    settings = ModelFixtureSettings(
        name=str(_configured_value(config, f"{prefix}.name", "YOLO_TEST_MODEL_NAME") or "").strip(),
        url=str(_configured_value(config, f"{prefix}.url", "YOLO_TEST_MODEL_URL") or "").strip(),
        sha256=str(
            _configured_value(config, f"{prefix}.sha256", "YOLO_TEST_MODEL_SHA256") or ""
        ).strip().lower(),
        destination_dir=destination_dir.resolve(),
        minimum_bytes=int(
            _configured_value(config, f"{prefix}.minimum_bytes", "YOLO_TEST_MODEL_MINIMUM_BYTES")
        ),
        chunk_bytes=int(
            _configured_value(config, f"{prefix}.chunk_bytes", "YOLO_TEST_MODEL_CHUNK_BYTES")
        ),
        download_timeout_sec=float(
            _configured_value(
                config,
                f"{prefix}.download_timeout_sec",
                "YOLO_TEST_MODEL_DOWNLOAD_TIMEOUT_SEC",
            )
        ),
    )
    if not settings.name:
        raise ValueError("test.model_fixture.name must not be empty")
    if settings.minimum_bytes <= 0 or settings.chunk_bytes <= 0:
        raise ValueError("Model fixture byte limits must be positive")
    if settings.download_timeout_sec <= 0:
        raise ValueError("Model fixture download timeout must be positive")
    if len(settings.sha256) != 64 or any(character not in "0123456789abcdef" for character in settings.sha256):
        raise ValueError("test.model_fixture.sha256 must be a 64-character SHA-256 digest")
    return settings


def _validate_download_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Model fixture URL must use HTTP or HTTPS and include a host")


def download_file(
    url: str,
    dest_path: str | Path,
    *,
    chunk_size: int,
    timeout_sec: float,
    minimum_bytes: int,
    expected_sha256: str,
) -> bool:
    """Download one model atomically after validating its source, size and digest."""
    destination = Path(dest_path)
    partial_path = destination.with_name(f".{destination.name}.part")
    try:
        _validate_download_url(url)
        if chunk_size <= 0 or timeout_sec <= 0 or minimum_bytes <= 0:
            raise ValueError("Download limits must be positive")
        normalized_digest = expected_sha256.strip().lower()
        if len(normalized_digest) != 64 or any(
            character not in "0123456789abcdef" for character in normalized_digest
        ):
            raise ValueError("Expected SHA-256 digest is invalid")

        print(f"Downloading: {url}")
        print(f"Saving to: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial_path.unlink(missing_ok=True)

        digest = hashlib.sha256()
        downloaded = 0
        with urllib.request.urlopen(url, timeout=timeout_sec) as response:  # noqa: S310 - URL validated above
            _validate_download_url(response.geturl())
            total_size = int(response.headers.get("Content-Length", 0) or 0)
            with partial_path.open("wb") as output:
                while chunk := response.read(chunk_size):
                    output.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    download_progress(downloaded, total_size)

        print()
        if downloaded < minimum_bytes:
            raise ValueError(
                f"Downloaded model is too small: {downloaded} bytes < {minimum_bytes} bytes"
            )
        if digest.hexdigest() != normalized_digest:
            raise ValueError("Downloaded model SHA-256 digest does not match configuration")

        os.replace(partial_path, destination)
        print(f"Download complete: {downloaded / (1024 * 1024):.2f} MB")
        return True
    except Exception as exc:
        partial_path.unlink(missing_ok=True)
        print(f"Download failed: {exc}")
        return False


def download_progress(downloaded: int, total_size: int) -> None:
    """Render download progress without assuming a response content length."""
    if total_size > 0:
        percent = min(100.0, downloaded * 100.0 / total_size)
        bar_length = 40
        filled_length = min(bar_length, int(bar_length * downloaded // total_size))
        bar = "=" * filled_length + "-" * (bar_length - filled_length)
        print(f"\rProgress: [{bar}] {percent:.1f}%", end="", flush=True)
    else:
        print(f"\rDownloaded: {downloaded / (1024 * 1024):.2f} MB", end="", flush=True)


def verify_model_file(
    file_path: str | Path,
    *,
    minimum_bytes: int,
    expected_sha256: str,
) -> bool:
    """Validate the model fixture before loading it through Ultralytics."""
    path = Path(file_path)
    if not path.is_file() or path.stat().st_size < minimum_bytes:
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256.lower():
        return False

    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
        del model
        return True
    except Exception as exc:
        print(f"Model fixture validation failed: {exc}")
        return False


def get_test_model_path(settings: ModelFixtureSettings | None = None) -> str | None:
    """Return the first verified model fixture from deterministic project locations."""
    settings = settings or load_model_fixture_settings()
    possible_paths = (
        FIXTURE_DIR / settings.name,
        PROJECT_ROOT / settings.name,
        PROJECT_ROOT / "yolov8" / settings.name,
        settings.destination_dir / settings.name,
    )
    for path in dict.fromkeys(possible_paths):
        if verify_model_file(
            path,
            minimum_bytes=settings.minimum_bytes,
            expected_sha256=settings.sha256,
        ):
            return str(path)
    return None


def ensure_test_model(settings: ModelFixtureSettings | None = None) -> str | None:
    """Return a verified local fixture, downloading it atomically when absent."""
    settings = settings or load_model_fixture_settings()
    model_path = get_test_model_path(settings)
    if model_path:
        print(f"Found existing model fixture: {model_path}")
        return model_path

    settings.destination_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.destination_dir / settings.name
    if not download_file(
        settings.url,
        destination,
        chunk_size=settings.chunk_bytes,
        timeout_sec=settings.download_timeout_sec,
        minimum_bytes=settings.minimum_bytes,
        expected_sha256=settings.sha256,
    ):
        return None
    if verify_model_file(
        destination,
        minimum_bytes=settings.minimum_bytes,
        expected_sha256=settings.sha256,
    ):
        return str(destination)
    destination.unlink(missing_ok=True)
    return None


if __name__ == "__main__":
    model_path = ensure_test_model()
    if model_path:
        print(f"\nTest model fixture is ready: {model_path}")
        sys.exit(0)
    print("\nUnable to obtain a valid test model fixture")
    sys.exit(1)
