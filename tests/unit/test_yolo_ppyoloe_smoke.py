from pathlib import Path
from io import BytesIO

import pytest
import yaml

from yolov8.utils import yolo_ppyoloe_smoke as smoke_module
from yolov8.utils.yolo_ppyoloe_smoke import (
    ensure_ppyoloe_smoke_weights,
    prepare_ppyoloe_smoke_dataset,
)


def test_prepare_ppyoloe_smoke_dataset_creates_detect_layout(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "auto_samples").mkdir(parents=True)
    for image_name in ("bus.jpg", "zidane.jpg"):
        (tmp_path / "data" / "samples" / image_name).write_bytes(b"fake-image")
    for label_name in ("bus.txt", "zidane.txt"):
        (tmp_path / "data" / "labels" / "auto_samples" / label_name).write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

    data_yaml = Path(prepare_ppyoloe_smoke_dataset(tmp_path))
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    assert payload["nc"] == 1
    assert payload["names"] == ["target"]
    assert (data_yaml.parent / "labels" / "train" / "bus.txt").exists()
    assert (data_yaml.parent / "images" / "val" / "zidane.jpg").exists()


def test_ensure_ppyoloe_smoke_weights_uses_case_mapping(tmp_path, monkeypatch):
    captured = {}

    def fake_download(url: str, target: Path, **kwargs):
        captured["url"] = url
        captured["target"] = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-weight", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("yolov8.utils.yolo_ppyoloe_smoke._download_file", fake_download)

    case, weight_path = ensure_ppyoloe_smoke_weights(project_root=tmp_path)

    assert case.display_name == "PP-YOLOE"
    assert case.weights_name == "ppyoloe_plus_crn_t_auxhead_320_300e_coco.pdparams"
    assert case.config_relpath.endswith("ppyoloe_plus_crn_t_auxhead_320_300e_coco.yml")
    assert captured["url"].endswith("/ppyoloe_plus_crn_t_auxhead_320_300e_coco.pdparams")
    assert Path(weight_path).name == "ppyoloe_plus_crn_t_auxhead_320_300e_coco.pdparams"


def test_download_file_rejects_truncated_weight_and_removes_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "model.pdparams"
    monkeypatch.setattr(
        smoke_module.urllib.request,
        "urlopen",
        lambda *args, **kwargs: BytesIO(b"short"),
    )

    with pytest.raises(RuntimeError, match="下载不完整"):
        smoke_module._download_file(
            "https://example.invalid/model.pdparams",
            target,
            timeout_seconds=1.0,
            minimum_bytes=10,
        )

    assert not target.exists()
    assert not target.with_suffix(".pdparams.part").exists()
