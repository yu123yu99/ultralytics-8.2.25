from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(
            str(message) % args if args else str(message)
        )

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(
            str(message) % args if args else str(message)
        )

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(
            str(message) % args if args else str(message)
        )

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


class OverflowFloat:
    def __float__(self) -> float:
        raise OverflowError("too large")


def _write_image(path, value: int = 96) -> None:
    cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def test_dataset_splitter_duplicate_stems_are_deterministic_and_warned(
    tmp_path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "frame.jpg").write_bytes(b"jpg")
    (images / "frame.png").write_bytes(b"png")
    (images / "orphan.jpg").write_bytes(b"orphan")
    (labels / "frame.json").write_text("{}", encoding="utf-8")
    (labels / "frame.txt").write_text(
        "0 0.5 0.5 0.2 0.2",
        encoding="utf-8",
    )
    (labels / "label_only.txt").write_text("", encoding="utf-8")

    splitter = DatasetSplitter(
        str(images),
        str(labels),
        str(tmp_path / "out"),
    )
    splitter.logger = TestLogger()

    (
        matched,
        unmatched_images,
        unmatched_labels,
    ) = splitter.load_and_match_files()

    assert matched == [("frame", "frame.jpg", "frame.json")]
    assert unmatched_images == ["orphan"]
    assert unmatched_labels == ["label_only"]
    assert any(
        "Duplicate image stem" in msg
        for msg in splitter.logger.warning_messages
    )
    assert any(
        "Duplicate label stem" in msg
        for msg in splitter.logger.warning_messages
    )


def test_dataset_splitter_copy_split_continues_after_file_failure(
    tmp_path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    out = tmp_path / "out"
    images.mkdir()
    labels.mkdir()
    (images / "good.jpg").write_bytes(b"image")
    (labels / "good.txt").write_text(
        "0 0.5 0.5 0.2 0.2",
        encoding="utf-8",
    )

    splitter = DatasetSplitter(str(images), str(labels), str(out))
    splitter.logger = TestLogger()
    splitter.copy_split(
        [
            ("good", "good.jpg", "good.txt"),
            ("missing", "missing.jpg", "missing.txt"),
        ],
        "train",
    )

    assert (out / "train" / "images" / "good.jpg").read_bytes() == b"image"
    assert (out / "train" / "labels" / "good.txt").exists()
    assert any("missing" in msg for msg in splitter.logger.error_messages)


def test_active_sampler_diversity_treats_file_reference_as_empty(
    tmp_path,
) -> None:
    from yolov8.data.active_sampler import ActiveSampler

    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "a.jpg", 32)
    _write_image(images / "b.png", 224)
    reference_file = tmp_path / "labeled.txt"
    reference_file.write_text("not a directory", encoding="utf-8")

    sampler = ActiveSampler(str(images), cfg=DictConfig())
    result = sampler.diversity_sampling(
        labeled_images_dir=str(reference_file),
        budget=5,
    )

    assert result["strategy"] == "diversity"
    assert len(result["sampled_paths"]) == 2
    assert len(result["diversity_scores"]) == 2


def test_canary_deployer_rejects_bad_callback_and_idle_conclude() -> None:
    from yolov8.deployment.canary_deployer import (
        CanaryDecision,
        CanaryDeployer,
    )

    deployer = CanaryDeployer(cfg=DictConfig())

    with pytest.raises(ValueError, match="callable"):
        deployer.on_decision("not-callable")

    assert deployer.force_conclude(CanaryDecision.PROMOTE) is None


def test_inference_proxy_rejects_bad_timeout_and_empty_redirects() -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy

    with pytest.raises(ValueError, match="positive number"):
        InferenceProxy(
            remote_url="http://edge/infer",
            timeout_sec=OverflowFloat(),
            redirect_levels=["high"],
            config_manager=DictConfig(),
        )

    with pytest.raises(ValueError, match="at least one"):
        InferenceProxy(
            remote_url="http://edge/infer",
            timeout_sec=1.0,
            redirect_levels=[" ", None, ""],
            config_manager=DictConfig(),
        )

    proxy = InferenceProxy(
        remote_url="http://edge/infer",
        timeout_sec=1.0,
        redirect_levels=[" high ", "", None, "LOW"],
        config_manager=DictConfig(),
    )

    assert proxy.redirect_levels == {"high", "low"}
    assert proxy.should_redirect("High") is True
    assert proxy.should_redirect(None) is False


def test_inference_proxy_returns_none_when_success_json_fails(
    monkeypatch,
) -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy

    monkeypatch.setattr(
        cv2,
        "imencode",
        lambda *_args, **_kwargs: (
            True,
            np.array([1, 2, 3], dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(
        "yolov8.deployment.inference_proxy.requests.post",
        lambda *_args, **_kwargs: SimpleNamespace(
            status_code=200,
            json=lambda: (_ for _ in ()).throw(RuntimeError("bad json")),
        ),
    )

    proxy = InferenceProxy(
        remote_url="http://edge/infer",
        timeout_sec=1.0,
        redirect_levels=["high"],
        config_manager=DictConfig(),
    )

    assert proxy.forward_request(
        np.zeros((4, 4, 3), dtype=np.uint8),
        {"risk": "high"},
    ) is None
