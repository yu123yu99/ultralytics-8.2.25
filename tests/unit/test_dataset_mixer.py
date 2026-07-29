from __future__ import annotations

import errno
import random
from pathlib import Path

import pytest
import yaml

from yolov8.core import dataset_mixer as mixer_module
from yolov8.core.dataset_mixer import DatasetMixer, DatasetSource
from yolov8.core.dataset_mixer_config import (
    CONFIG_PREFIX,
    DatasetMixerSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _mixer_config(
    *,
    attempts=5,
    delay=0.1,
) -> dict[str, object]:
    return {
        f"{CONFIG_PREFIX}.publish_retry_attempts": attempts,
        f"{CONFIG_PREFIX}.publish_retry_delay_seconds": delay,
    }


def _write_sample(root: Path, split: str, relative: str, class_id: int = 0) -> Path:
    image = root / "images" / split / relative
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(f"{root.name}:{split}:{relative}".encode())
    label = root / "labels" / split / Path(relative).with_suffix(".txt")
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text(f"{class_id} 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    return image


def _write_dataset(
    root: Path,
    *,
    train_count: int = 4,
    val_count: int = 2,
    names=None,
    nc: int | None = None,
) -> Path:
    names = ["item"] if names is None else names
    for index in range(train_count):
        _write_sample(root, "train", f"train_{index}.jpg")
    for index in range(val_count):
        _write_sample(root, "val", f"val_{index}.jpg")

    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": "..",
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    if nc is not None:
        payload["nc"] = nc
    config_path = config_dir / "data.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def _image_names(output: Path, split: str) -> list[str]:
    return sorted(path.name for path in (output / "images" / split).rglob("*") if path.is_file())


def test_dataset_mixer_configuration_is_synchronized_and_loaded() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["dataset_mixer"])

    assert sections == [sections[0]] * len(sections)
    assert DatasetMixerSettings.from_config().publish_retry_attempts == 5
    assert DatasetMixerSettings.from_config(
        {
            "dataset_mixer": {
                "publish_retry_attempts": "3",
                "publish_retry_delay_seconds": "0.25",
            }
        }
    ) == DatasetMixerSettings(
        publish_retry_attempts=3,
        publish_retry_delay_seconds=0.25,
    )


@pytest.mark.parametrize(
    ("config", "error_type"),
    [
        ({}, ValueError),
        (object(), TypeError),
        (_mixer_config(attempts=True), ValueError),
        (_mixer_config(attempts=0), ValueError),
        (_mixer_config(attempts=1.5), ValueError),
        (_mixer_config(attempts=float("inf")), ValueError),
        (_mixer_config(attempts="bad"), ValueError),
        (_mixer_config(delay=True), ValueError),
        (_mixer_config(delay=-1), ValueError),
        (_mixer_config(delay=float("nan")), ValueError),
        (_mixer_config(delay="bad"), ValueError),
    ],
)
def test_dataset_mixer_configuration_rejects_invalid_values(
    config,
    error_type,
) -> None:
    with pytest.raises(error_type):
        DatasetMixerSettings.from_config(config)


def test_dataset_mixer_configuration_supports_keyword_only_getter() -> None:
    values = _mixer_config(attempts=2, delay=0)

    class KeywordOnlyConfig:
        @staticmethod
        def get(key, *, default):
            return values.get(key, default)

    assert DatasetMixerSettings.from_config(
        KeywordOnlyConfig()
    ) == DatasetMixerSettings(
        publish_retry_attempts=2,
        publish_retry_delay_seconds=0.0,
    )


def test_mix_is_transactional_weighted_reproducible_and_preserves_global_rng(
    tmp_path,
) -> None:
    first_yaml = _write_dataset(tmp_path / "first", train_count=5, val_count=2)
    second_yaml = _write_dataset(tmp_path / "second", train_count=5, val_count=2)
    sources = [
        DatasetSource(str(first_yaml), weight=3.0),
        DatasetSource(str(second_yaml), weight=1.0),
    ]
    first_output = tmp_path / "mixed-a"
    second_output = tmp_path / "mixed-b"
    first_output.mkdir()
    progress = []
    random.seed(917)
    rng_state = random.getstate()

    mixer = DatasetMixer()
    mixer.on_progress(lambda current, total, message: progress.append((current, total, message)))
    first = mixer.mix(
        sources,
        str(first_output),
        total_train_count=4,
        total_val_count=2,
        seed=19,
    )
    second = DatasetMixer().mix(
        sources,
        str(second_output),
        total_train_count=4,
        total_val_count=2,
        seed=19,
    )

    assert first.success is True
    assert second.success is True
    assert first.total_images == 6
    assert first.per_source_count["src0_data_train"] == 3
    assert first.per_source_count["src1_data_train"] == 1
    assert sum(
        count for key, count in first.per_source_count.items() if key.endswith("_val")
    ) == 2
    assert Path(first.output_yaml).is_file()
    assert len(list((first_output / "labels").rglob("*.txt"))) == 6
    assert _image_names(first_output, "train") == _image_names(second_output, "train")
    assert _image_names(first_output, "val") == _image_names(second_output, "val")
    assert random.getstate() == rng_state
    assert progress[-1][:2] == (6, 6)

    output_config = yaml.safe_load(Path(first.output_yaml).read_text(encoding="utf-8"))
    assert output_config["path"] == str(first_output.resolve())
    assert output_config["names"] == ["item"]
    assert output_config["nc"] == 1


def test_capacity_aware_allocation_redistributes_shortfall_and_handles_unlimited() -> None:
    assert DatasetMixer._allocate_counts([1, 100], [0.8, 0.2], 10) == [1, 9]
    assert DatasetMixer._allocate_counts([5, 5], [1.0, 1.0], 3) == [2, 1]
    assert DatasetMixer._allocate_counts([1, 100], [0.8, 0.2], 0) == [1, 0]
    assert DatasetMixer._allocate_counts([0, 0], [1.0, 1.0], 5) == [0, 0]
    with pytest.raises(ValueError, match="equal length"):
        DatasetMixer._allocate_counts([1], [1.0, 1.0], 1)


def test_nested_duplicate_names_are_copied_without_collision(tmp_path) -> None:
    source_root = tmp_path / "nested"
    _write_sample(source_root, "train", "a/same.jpg")
    _write_sample(source_root, "train", "b/same.jpg")
    config = _write_dataset(source_root, train_count=0, val_count=0)

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(tmp_path / "mixed"),
        total_train_count=2,
    )

    assert result.success is True
    assert result.total_images == 2
    copied_images = list((tmp_path / "mixed" / "images" / "train").rglob("*.jpg"))
    copied_labels = list((tmp_path / "mixed" / "labels" / "train").rglob("*.txt"))
    assert len(copied_images) == 2
    assert len(copied_labels) == 2
    assert len({path.name for path in copied_images}) == 2


def test_text_file_split_and_source_split_filter_are_supported(tmp_path) -> None:
    root = tmp_path / "listed"
    train_image = _write_sample(root, "train", "listed.jpg")
    val_image = _write_sample(root, "val", "listed.jpg")
    (root / "train.txt").write_text(
        f"# comment\n{train_image.relative_to(root)}\nmissing.jpg\n",
        encoding="utf-8",
    )
    (root / "val.txt").write_text(
        f"{val_image.relative_to(root)}\n",
        encoding="utf-8",
    )
    config = root / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "train.txt",
                "val": "val.txt",
                "names": {0: "item"},
            }
        ),
        encoding="utf-8",
    )

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0, split="train")],
        str(tmp_path / "mixed"),
        total_train_count=1,
        total_val_count=1,
    )

    assert result.success is True
    assert result.total_images == 1
    assert len(list((tmp_path / "mixed" / "images" / "val").rglob("*.*"))) == 0


def test_val_only_source_fails_cleanly_when_no_training_images_are_selected(tmp_path) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=1)
    output = tmp_path / "mixed"

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0, split="val")],
        str(output),
    )

    assert result.success is False
    assert "no training images" in result.error_msg
    assert not output.exists()


def test_mismatched_class_contract_fails_without_creating_output(tmp_path) -> None:
    first = _write_dataset(tmp_path / "first", names=["person"])
    second = _write_dataset(tmp_path / "second", names=["vehicle"])
    output = tmp_path / "mixed"

    result = DatasetMixer().mix(
        [DatasetSource(str(first), 1.0), DatasetSource(str(second), 1.0)],
        str(output),
    )

    assert result.success is False
    assert "class mappings differ" in result.error_msg
    assert not output.exists()


def test_yaml_without_path_uses_configuration_parent(tmp_path) -> None:
    _write_sample(tmp_path, "train", "sample.jpg")
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": None,
                "names": ["item"],
            }
        ),
        encoding="utf-8",
    )

    parsed = DatasetMixer()._parse_yaml(str(config))

    assert parsed is not None
    assert parsed["_base"] == tmp_path.resolve()
    assert parsed["_val_entries"] == []


@pytest.mark.parametrize(
    "names",
    [
        {1: "item"},
        {0: "item", 1: "item"},
        {-1: "item"},
        [],
        None,
    ],
)
def test_invalid_class_definitions_are_rejected(tmp_path, names) -> None:
    root = tmp_path / "dataset"
    _write_sample(root, "train", "sample.jpg")
    config = root / "data.yaml"
    config.write_text(
        yaml.safe_dump({"path": ".", "train": "images/train", "names": names}),
        encoding="utf-8",
    )

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(tmp_path / "mixed"),
    )

    assert result.success is False
    assert not (tmp_path / "mixed").exists()


def test_nc_mismatch_and_non_mapping_yaml_are_rejected(tmp_path) -> None:
    mismatch = _write_dataset(tmp_path / "mismatch", names=["item"], nc=2)
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    mismatch_result = DatasetMixer().mix(
        [DatasetSource(str(mismatch), 1.0)],
        str(tmp_path / "mismatch-output"),
    )
    invalid_result = DatasetMixer().mix(
        [DatasetSource(str(invalid), 1.0)],
        str(tmp_path / "invalid-output"),
    )

    assert mismatch_result.success is False
    assert invalid_result.success is False
    assert "unable to parse" in mismatch_result.error_msg
    assert "unable to parse" in invalid_result.error_msg


@pytest.mark.parametrize(
    ("sources", "output", "train_count", "val_count", "seed", "message"),
    [
        ([], "output", 0, 0, 1, "at least one"),
        ([DatasetSource("", 1.0)], "output", 0, 0, 1, "yaml_path"),
        ([DatasetSource("data.yaml", 0.0)], "output", 0, 0, 1, "weight"),
        ([DatasetSource("data.yaml", float("nan"))], "output", 0, 0, 1, "weight"),
        ([DatasetSource("data.yaml", 1.0, split="invalid")], "output", 0, 0, 1, "split"),
        ([object()], "output", 0, 0, 1, "DatasetSource"),
        ([DatasetSource("data.yaml", 1.0)], " ", 0, 0, 1, "output_dir"),
        ([DatasetSource("data.yaml", 1.0)], "output", -1, 0, 1, "non-negative"),
        ([DatasetSource("data.yaml", 1.0)], "output", 0, -1, 1, "non-negative"),
        ([DatasetSource("data.yaml", 1.0)], "output", True, 0, 1, "integer"),
        ([DatasetSource("data.yaml", 1.0)], "output", 0, 0, True, "integer"),
    ],
)
def test_request_validation_returns_actionable_failure(
    tmp_path,
    sources,
    output,
    train_count,
    val_count,
    seed,
    message,
) -> None:
    output_path = output if output.strip() == "" else str(tmp_path / output)

    result = DatasetMixer().mix(
        sources,
        output_path,
        total_train_count=train_count,
        total_val_count=val_count,
        seed=seed,
    )

    assert result.success is False
    assert message in result.error_msg


def test_nonempty_output_is_untouched_and_output_inside_source_is_rejected(tmp_path) -> None:
    config = _write_dataset(tmp_path / "source")
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    marker = nonempty / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    nonempty_result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(nonempty),
    )
    inside_result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(tmp_path / "source" / "images" / "train" / "mixed"),
    )

    assert nonempty_result.success is False
    assert marker.read_text(encoding="utf-8") == "keep"
    assert inside_result.success is False
    assert "inside a source split" in inside_result.error_msg


def test_output_file_and_symbolic_link_contracts(tmp_path, monkeypatch) -> None:
    output_file = tmp_path / "output"
    output_file.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        DatasetMixer._validate_output_path(output_file, [])

    output_dir = tmp_path / "symlink-like"
    output_dir.mkdir()
    original_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: self == output_dir or original_is_symlink(self),
    )
    with pytest.raises(ValueError, match="symbolic link"):
        DatasetMixer._validate_output_path(output_dir, [])


def test_split_entry_validation_single_images_and_duplicate_candidates(tmp_path) -> None:
    with pytest.raises(ValueError, match="non-empty local paths"):
        DatasetMixer._resolve_split_entries([""], tmp_path)
    with pytest.raises(ValueError, match="remote"):
        DatasetMixer._resolve_split_entries("https://example.com/train", tmp_path)

    image = tmp_path / "single.jpg"
    image.write_bytes(b"image")
    image.with_suffix(".txt").write_text(
        "0 0.5 0.5 0.5 0.5\n",
        encoding="utf-8",
    )
    candidates = DatasetMixer()._collect_candidates([image, image])

    assert len(candidates) == 1
    assert candidates[0].image_path == image
    assert candidates[0].label_path == image.with_suffix(".txt")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("0 0.5 0.5\n", "invalid label row"),
        ("0 x 0.5 0.5 0.5\n", "non-numeric"),
        ("0 nan 0.5 0.5 0.5\n", "non-finite"),
        ("2 0.5 0.5 0.5 0.5\n", "unknown class"),
    ],
)
def test_invalid_label_rolls_back_entire_output(tmp_path, content, message) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    label = tmp_path / "source" / "labels" / "train" / "train_0.txt"
    label.write_text(content, encoding="utf-8")
    output = tmp_path / "mixed"

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(output),
        total_train_count=1,
    )

    assert result.success is False
    assert message in result.error_msg
    assert not output.exists()
    assert list(tmp_path.glob(".mixed.mix-*")) == []


def test_copy_labels_false_allows_unlabelled_export(tmp_path) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    label = tmp_path / "source" / "labels" / "train" / "train_0.txt"
    label.write_text("invalid", encoding="utf-8")

    result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(tmp_path / "mixed"),
        total_train_count=1,
        copy_labels=False,
    )

    assert result.success is True
    assert list((tmp_path / "mixed" / "labels").rglob("*.txt")) == []


def test_blank_label_rows_are_accepted(tmp_path) -> None:
    label = tmp_path / "label.txt"
    label.write_text("\n0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    DatasetMixer._validate_label_file(label, {0})


def test_copy_progress_is_throttled_for_large_task_sets(tmp_path) -> None:
    tasks = []
    for index in range(101):
        source = tmp_path / "source" / f"{index}.jpg"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"image")
        tasks.append(
            mixer_module._CopyTask(
                image_source=source,
                image_destination=tmp_path / "output" / f"{index}.jpg",
                label_source=tmp_path / "labels" / f"{index}.txt",
                label_destination=tmp_path / "output-labels" / f"{index}.txt",
            )
        )
    progress = []
    mixer = DatasetMixer()
    mixer.on_progress(
        lambda current, total, message: progress.append(
            (current, total, message)
        )
    )

    mixer._copy_tasks(tasks, copy_labels=False, valid_class_ids={0})

    assert len(progress) < len(tasks)
    assert progress[-1][:2] == (101, 101)


def test_copy_and_publish_failures_roll_back_staging(tmp_path, monkeypatch) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    output = tmp_path / "mixed"

    monkeypatch.setattr(
        mixer_module.shutil,
        "copy2",
        lambda source, destination: (_ for _ in ()).throw(OSError("copy failed")),
    )
    copy_result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(output),
    )
    assert copy_result.success is False
    assert "copy failed" in copy_result.error_msg
    assert not output.exists()

    monkeypatch.undo()
    output.mkdir()
    monkeypatch.setattr(
        mixer_module.os,
        "replace",
        lambda source, destination: (_ for _ in ()).throw(OSError("publish failed")),
    )
    publish_result = DatasetMixer().mix(
        [DatasetSource(str(config), 1.0)],
        str(output),
    )
    assert publish_result.success is False
    assert "publish failed" in publish_result.error_msg
    assert not output.exists()
    assert list(tmp_path.glob(".mixed.mix-*")) == []


def test_publish_retries_transient_windows_directory_lock(
    tmp_path,
    monkeypatch,
) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    output = tmp_path / "mixed"
    replace = mixer_module.os.replace
    sleep = mixer_module.time.sleep
    attempts = 0
    delays = []

    def flaky_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OSError(errno.EACCES, "directory is temporarily locked")
        return replace(source, destination)

    def recording_sleep(seconds):
        delays.append(seconds)
        sleep(seconds)

    monkeypatch.setattr(mixer_module.os, "replace", flaky_replace)
    monkeypatch.setattr(mixer_module.time, "sleep", recording_sleep)
    result = DatasetMixer(
        config=_mixer_config(attempts=5, delay=0.02)
    ).mix(
        [DatasetSource(str(config), 1.0)],
        str(output),
    )

    assert result.success is True
    assert 3 <= attempts <= 5
    assert delays == [0.02] * (attempts - 1)
    assert Path(result.output_yaml).is_file()


def test_publish_retry_exhaustion_rolls_back_without_sleep(
    tmp_path,
    monkeypatch,
) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    output = tmp_path / "mixed"
    attempts = 0

    def locked_replace(_source, _destination):
        nonlocal attempts
        attempts += 1
        raise OSError(errno.EACCES, "directory remains locked")

    monkeypatch.setattr(mixer_module.os, "replace", locked_replace)
    monkeypatch.setattr(
        mixer_module.time,
        "sleep",
        lambda _seconds: pytest.fail("zero delay must not sleep"),
    )
    result = DatasetMixer(
        config=_mixer_config(attempts=2, delay=0)
    ).mix(
        [DatasetSource(str(config), 1.0)],
        str(output),
    )

    assert result.success is False
    assert "remains locked" in result.error_msg
    assert attempts == 2
    assert not output.exists()
    assert list(tmp_path.glob(".mixed.mix-*")) == []


def test_progress_callback_failure_does_not_fail_mix(tmp_path) -> None:
    config = _write_dataset(tmp_path / "source", train_count=1, val_count=0)
    mixer = DatasetMixer()
    with pytest.raises(TypeError, match="callable"):
        mixer.on_progress(None)
    mixer.on_progress(
        lambda current, total, message: (_ for _ in ()).throw(
            RuntimeError("progress failed")
        )
    )

    result = mixer.mix(
        [DatasetSource(str(config), 1.0)],
        str(tmp_path / "mixed"),
    )

    assert result.success is True
