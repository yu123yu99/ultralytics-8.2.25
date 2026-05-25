from pathlib import Path

from yolov8.core.hard_example_reviewer import HardExampleReviewer


def _write_sample(directory: Path, name: str) -> None:
    (directory / name).write_bytes(b"fake-image")
    (directory / Path(name).with_suffix(".txt").name).write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )


def test_hard_example_reviewer_commit_can_filter_allowed_filenames(tmp_path):
    _write_sample(tmp_path, "a.jpg")
    _write_sample(tmp_path, "b.jpg")

    reviewer = HardExampleReviewer(str(tmp_path))
    for idx in range(len(reviewer.get_samples())):
        reviewer.approve(idx)

    target_dir = tmp_path / "dataset_out"
    count = reviewer.commit_to_dataset(
        str(target_dir),
        allowed_filenames={"a.jpg"},
    )

    assert count == 1
    assert (target_dir / "images" / "train" / "a.jpg").is_file()
    assert not (target_dir / "images" / "train" / "b.jpg").exists()
