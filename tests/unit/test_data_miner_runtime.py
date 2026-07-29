from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.utils.data import data_miner as module
from yolov8.utils.data.data_miner import DataMiner, example_usage
from yolov8.utils.data.data_miner_config import DataMinerSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _config(**overrides):
    section = {
        "project_root": ".",
        "output_dir": "datasets/mined",
        "frame_width": 8,
        "frame_height": 8,
        "histogram_bins": 16,
        "redundancy_threshold": 0.98,
        "hard_confidence_min": 0.3,
        "hard_confidence_max": 0.6,
        "image_extension": ".jpg",
        "jpeg_quality": 90,
        "default_prefix": "hard",
        "max_prefix_length": 24,
    }
    section.update(overrides)
    return {"data_miner": section}


def _miner(root: Path, **overrides) -> DataMiner:
    return DataMiner(config=_config(**overrides), project_root=root)


def test_canonical_configuration_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["data_miner"])

    assert all(section == sections[0] for section in sections[1:])
    settings = DataMinerSettings.from_config({"data_miner": sections[0]})
    assert settings.output_dir == "datasets/mined_data"
    assert settings.redundancy_threshold == 0.98
    assert settings.image_extension == ".jpg"
    assert settings.jpeg_quality == 95


def test_configuration_supports_flat_keyword_only_and_global_sources() -> None:
    nested = _config()
    flat = {
        f"data_miner.{key}": value
        for key, value in nested["data_miner"].items()
    }

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert DataMinerSettings.from_config(flat).frame_width == 8
    assert DataMinerSettings.from_config(KeywordOnlyGetter()).frame_height == 8
    assert DataMinerSettings.from_config().max_prefix_length == 64


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"project_root": r"C:\outside"}, "safe relative path"),
        ({"output_dir": ".."}, "safe relative path"),
        ({"frame_width": True}, "positive integer"),
        ({"frame_width": "bad"}, "positive integer"),
        ({"frame_height": 0}, "positive integer"),
        ({"histogram_bins": float("nan")}, "positive integer"),
        ({"redundancy_threshold": True}, "finite probability"),
        ({"redundancy_threshold": 1.1}, "finite probability"),
        ({"hard_confidence_min": "bad"}, "finite probability"),
        (
            {"hard_confidence_min": 0.7, "hard_confidence_max": 0.6},
            "cannot exceed",
        ),
        ({"image_extension": ".bmp"}, "Unsupported"),
        ({"jpeg_quality": 101}, "cannot exceed"),
        ({"default_prefix": ""}, "non-empty string"),
        ({"max_prefix_length": 0}, "positive integer"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        DataMinerSettings.from_config(_config(**overrides))


def test_configuration_rejects_missing_and_non_getter_sources() -> None:
    missing = _config()
    del missing["data_miner"]["frame_width"]
    with pytest.raises(ValueError, match="Missing data miner config"):
        DataMinerSettings.from_config(missing)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        DataMinerSettings.from_config(object())


def test_constructor_enforces_project_boundary_directory_and_logger(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    with pytest.raises(ValueError, match="project boundary"):
        DataMiner(outside, config=_config(), project_root=project)

    blocked = project / "blocked"
    blocked.write_text("file", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        DataMiner(blocked, config=_config(), project_root=project)

    class FalseyLogger:
        def __init__(self):
            self.messages = []

        def __bool__(self):
            return False

        def info(self, message, *args):
            self.messages.append(message % args)

    logger = FalseyLogger()
    miner = DataMiner(
        "output",
        config=_config(),
        project_root=project,
        logger=logger,
    )
    assert miner.logger is logger
    assert logger.messages == [f"Data miner initialized: {miner.output_dir}"]


def test_constructor_rejects_symbolic_output_deterministically(
    monkeypatch,
    tmp_path,
) -> None:
    candidate = tmp_path / "output"
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == candidate or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        DataMiner(
            candidate,
            config=_config(),
            project_root=tmp_path,
        )


def test_redundancy_reference_advances_only_for_accepted_frames(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    first = np.array([[1.0], [0.0]], dtype=np.float32)
    duplicate = np.array([[0.9], [0.1]], dtype=np.float32)
    changed = np.array([[0.0], [1.0]], dtype=np.float32)
    histograms = iter([first, duplicate, changed])
    similarities = iter([1.0, 0.2])
    monkeypatch.setattr(miner, "_frame_histogram", lambda _frame: next(histograms))
    monkeypatch.setattr(
        module.cv2,
        "compareHist",
        lambda *_args: next(similarities),
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    assert miner.is_redundant(frame) is False
    assert miner.is_redundant(frame) is True
    assert miner.last_frame_feat is first
    assert miner.is_redundant(frame) is False
    assert miner.last_frame_feat is changed
    assert miner.get_statistics() == {
        "frames_evaluated": 3,
        "redundant_frames": 1,
        "hard_examples": 0,
        "saved_samples": 0,
    }


def test_nonfinite_similarity_is_accepted_as_a_new_reference(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2), dtype=np.uint8)
    assert miner.is_redundant(frame) is False
    previous = miner.last_frame_feat
    monkeypatch.setattr(module.cv2, "compareHist", lambda *_args: float("nan"))

    assert miner.is_redundant(np.ones((2, 2), dtype=np.uint8)) is False
    assert miner.last_frame_feat is not previous
    miner.reset_reference()
    assert miner.last_frame_feat is None


@pytest.mark.parametrize("threshold", [True, -0.1, 1.1, float("nan"), "bad"])
def test_redundancy_threshold_must_be_a_probability(
    tmp_path,
    threshold,
) -> None:
    with pytest.raises(ValueError, match="threshold"):
        _miner(tmp_path).is_redundant(
            np.zeros((2, 2), dtype=np.uint8),
            threshold,
        )


def test_histogram_supports_all_documented_channel_layouts(tmp_path) -> None:
    miner = _miner(tmp_path)
    frames = [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 1), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
    ]

    histograms = [miner._frame_histogram(frame) for frame in frames]

    assert all(histogram.shape == (16, 1) for histogram in histograms)
    assert all(float(histogram.sum()) == pytest.approx(1.0) for histogram in histograms)


@pytest.mark.parametrize(
    ("frame", "exception", "match"),
    [
        (None, TypeError, "numpy array"),
        (np.array([], dtype=np.uint8), ValueError, "empty"),
        (np.zeros((1, 1, 1, 1), dtype=np.uint8), ValueError, "grayscale"),
        (np.zeros((2, 2, 2), dtype=np.uint8), ValueError, "channels"),
        (np.zeros((2, 2), dtype=np.bool_), TypeError, "numeric"),
        (np.array([["bad"]]), TypeError, "numeric"),
        (np.array([[np.nan]], dtype=np.float32), ValueError, "finite"),
        (np.array([[256.0]], dtype=np.float32), ValueError, r"\[0, 255\]"),
        (np.array([[-1]], dtype=np.int16), ValueError, r"\[0, 255\]"),
        (np.array([[256]], dtype=np.uint16), ValueError, r"\[0, 255\]"),
    ],
)
def test_frame_validation_rejects_invalid_inputs(
    frame,
    exception,
    match,
) -> None:
    with pytest.raises(exception, match=match):
        DataMiner._normalize_frame(frame)


def test_frame_normalization_accepts_float_and_bounded_integer_images() -> None:
    unit_float = DataMiner._normalize_frame(
        np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    )
    byte_float = DataMiner._normalize_frame(
        np.array([[0.0, 127.0, 255.0]], dtype=np.float64)
    )
    integer = DataMiner._normalize_frame(
        np.array([[0, 128, 255]], dtype=np.int16)
    )

    assert unit_float.tolist() == [[0, 127, 255]]
    assert byte_float.tolist() == [[0, 127, 255]]
    assert integer.tolist() == [[0, 128, 255]]
    assert all(frame.dtype == np.uint8 for frame in (unit_float, byte_float, integer))


class _ConfidenceChain:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def detach(self):
        self.calls.append("detach")
        return self

    def cpu(self):
        self.calls.append("cpu")
        return self

    def numpy(self):
        self.calls.append("numpy")
        return np.asarray(self.values)


def _result(confidences):
    return SimpleNamespace(boxes=SimpleNamespace(conf=confidences))


def test_hard_example_supports_tensor_chain_lists_boundaries_and_nonfinite(
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    chain = _ConfidenceChain([0.1, 0.3, np.nan])

    assert miner.is_hard_example(_result(chain)) is True
    assert chain.calls == ["detach", "cpu", "numpy"]
    assert miner.is_hard_example(
        [_result(np.array([0.2])), _result(np.array([0.6]))]
    )
    assert not miner.is_hard_example(_result(np.array([np.nan, np.inf])))
    assert not miner.is_hard_example(SimpleNamespace(boxes=None))
    assert not miner.is_hard_example(None)
    assert miner.get_statistics()["hard_examples"] == 2


@pytest.mark.parametrize(
    "conf_range",
    [
        "bad",
        (0.1,),
        (0.1, 0.2, 0.3),
        (True, 0.5),
        (-0.1, 0.5),
        (0.7, 0.6),
    ],
)
def test_hard_example_rejects_invalid_confidence_ranges(
    tmp_path,
    conf_range,
) -> None:
    with pytest.raises(ValueError, match="conf_range"):
        _miner(tmp_path).is_hard_example(None, conf_range)


def test_hard_example_rejects_malformed_confidences(tmp_path) -> None:
    class BrokenConfidence:
        def cpu(self):
            raise RuntimeError("unavailable")

    with pytest.raises(ValueError, match="numeric"):
        _miner(tmp_path).is_hard_example(_result(BrokenConfidence()))


def test_save_is_unique_atomic_and_decodable(tmp_path) -> None:
    miner = _miner(tmp_path)
    frame = np.full((12, 16, 3), 0.5, dtype=np.float32)

    first = miner.save_mining_result(frame)
    second = miner.save_mining_result(frame, "hard_case-1")

    assert first != second
    assert first.parent == miner.output_dir
    assert first.name.startswith("hard_")
    assert second.name.startswith("hard_case-1_")
    assert cv2.imread(str(first)).shape == (12, 16, 3)
    assert cv2.imread(str(second)).shape == (12, 16, 3)
    assert miner.get_statistics()["saved_samples"] == 2
    assert not list(miner.output_dir.glob("*.tmp"))


def test_concurrent_saves_have_unique_names_and_complete_statistics(tmp_path) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(miner.save_mining_result, [frame] * 12))

    assert len(set(paths)) == 12
    assert all(path.is_file() for path in paths)
    assert miner.get_statistics()["saved_samples"] == 12


@pytest.mark.parametrize("prefix", ["", "../bad", "bad/name", "bad name", "x" * 25])
def test_save_rejects_unsafe_prefixes(tmp_path, prefix) -> None:
    with pytest.raises(ValueError, match="prefix"):
        _miner(tmp_path).save_mining_result(
            np.zeros((2, 2, 3), dtype=np.uint8),
            prefix,
        )


def test_save_rejects_non_string_prefix(tmp_path) -> None:
    with pytest.raises(TypeError, match="prefix"):
        _miner(tmp_path).save_mining_result(
            np.zeros((2, 2, 3), dtype=np.uint8),
            1,
        )


def test_save_reports_encoder_and_atomic_replace_failures(monkeypatch, tmp_path) -> None:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    miner = _miner(tmp_path / "false")
    monkeypatch.setattr(
        module.cv2,
        "imencode",
        lambda *_args: (False, np.array([], dtype=np.uint8)),
    )
    with pytest.raises(OSError, match="encode"):
        miner.save_mining_result(frame)

    monkeypatch.undo()
    miner = _miner(tmp_path / "raise")

    def raise_encode(*_args):
        raise cv2.error("encode failed")

    monkeypatch.setattr(module.cv2, "imencode", raise_encode)
    with pytest.raises(OSError, match="encode"):
        miner.save_mining_result(frame)

    monkeypatch.undo()
    miner = _miner(tmp_path / "replace")

    def fail_replace(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        miner.save_mining_result(frame)
    assert list(miner.output_dir.iterdir()) == []


def test_save_revalidates_output_directory_before_writing(
    monkeypatch,
    tmp_path,
) -> None:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    miner = _miner(tmp_path)
    original_is_symlink = Path.is_symlink

    def pretend_symlink(path):
        return Path(path) == miner.output_dir or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", pretend_symlink)
    with pytest.raises(ValueError, match="symbolic link"):
        miner.save_mining_result(frame)

    monkeypatch.undo()
    os.rmdir(miner.output_dir)
    miner.output_dir.write_text("blocked", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        miner.save_mining_result(frame)


def test_save_detects_missing_destination_after_atomic_replace(
    monkeypatch,
    tmp_path,
) -> None:
    miner = _miner(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    original_is_file = Path.is_file

    def hide_saved_image(path):
        candidate = Path(path)
        if candidate.parent == miner.output_dir and candidate.suffix == ".jpg":
            return False
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", hide_saved_image)
    with pytest.raises(OSError, match="not persisted"):
        miner.save_mining_result(frame)


def test_png_output_uses_configured_extension(tmp_path) -> None:
    miner = _miner(tmp_path, image_extension="png")
    path = miner.save_mining_result(np.zeros((2, 2, 4), dtype=np.uint8))

    assert path.suffix == ".png"
    assert cv2.imread(str(path), cv2.IMREAD_UNCHANGED).shape == (2, 2, 4)


def test_example_usage_validates_source_opening_and_releases_capture(
    monkeypatch,
    tmp_path,
) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"placeholder")
    captures = []

    class Capture:
        def __init__(self, opened, frames):
            self.opened = opened
            self.frames = iter(frames)
            self.released = False
            captures.append(self)

        def isOpened(self):
            return self.opened

        def read(self):
            return next(self.frames, (False, None))

        def release(self):
            self.released = True

    monkeypatch.setattr(
        module.cv2,
        "VideoCapture",
        lambda _path: Capture(
            True,
            [
                (True, np.zeros((4, 4, 3), dtype=np.uint8)),
                (True, np.zeros((4, 4, 3), dtype=np.uint8)),
                (True, np.full((4, 4, 3), 255, dtype=np.uint8)),
            ],
        ),
    )
    assert example_usage(
        source,
        config=_config(),
        project_root=tmp_path,
    ) == 2
    assert captures[-1].released

    monkeypatch.setattr(
        module.cv2,
        "VideoCapture",
        lambda _path: Capture(False, []),
    )
    with pytest.raises(OSError, match="Unable to open"):
        example_usage(source, config=_config(), project_root=tmp_path)
    assert captures[-1].released

    with pytest.raises(FileNotFoundError, match="not found"):
        example_usage(
            tmp_path / "missing.mp4",
            config=_config(),
            project_root=tmp_path,
        )
