from pathlib import Path

from yolov8.utils.media_sources import iter_image_files, result_image_path


def test_result_image_path_preserves_input_tree_and_avoids_existing_outputs(tmp_path):
    source_root = tmp_path / "input"
    first = source_root / "camera_a" / "bus.jpg"
    second = source_root / "camera_b" / "bus.jpg"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"image-a")
    second.write_bytes(b"image-b")

    output_root = tmp_path / "output"
    first_output = result_image_path(first, output_root, relative_to=source_root)
    second_output = result_image_path(second, output_root, relative_to=source_root)

    assert first_output == output_root / "camera_a" / "bus_pred.jpg"
    assert second_output == output_root / "camera_b" / "bus_pred.jpg"

    first_output.parent.mkdir(parents=True)
    first_output.write_bytes(b"existing")
    assert result_image_path(first, output_root, relative_to=source_root) == output_root / "camera_a" / "bus_pred_001.jpg"


def test_iter_image_files_collects_supported_extensions_recursively(tmp_path):
    root = tmp_path / "images"
    (root / "nested").mkdir(parents=True)
    jpg = root / "a.jpg"
    webp = root / "nested" / "b.webp"
    txt = root / "nested" / "c.txt"
    jpg.write_bytes(b"a")
    webp.write_bytes(b"b")
    txt.write_text("ignore", encoding="utf-8")

    assert iter_image_files(root, recursive=True) == [jpg, webp]
    assert iter_image_files(root, recursive=False) == [jpg]
