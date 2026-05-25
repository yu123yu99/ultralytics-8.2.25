from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_shape_dataset_generator_creates_minimal_yolo_dataset(monkeypatch, tmp_path):
    from scripts.generate_shape_dataset import generate_v3_professional

    for name in ("FACTORY_OUTPUT_DIR", "FACTORY_NUM_IMAGES", "FACTORY_VAL_RATIO", "FACTORY_BG_DIR"):
        monkeypatch.delenv(name, raising=False)

    out_dir = tmp_path / "shape"
    generate_v3_professional(output_dir=str(out_dir), num_images=1, img_size=128)

    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "train" / "images" / "img_0.jpg").is_file()
    assert (out_dir / "train" / "labels" / "img_0.txt").is_file()


def test_traffic_sign_dataset_generator_creates_minimal_yolo_dataset(monkeypatch, tmp_path):
    from scripts.generate_traffic_sign_dataset import generate_traffic_sign_dataset

    for name in ("FACTORY_OUTPUT_DIR", "FACTORY_NUM_IMAGES", "FACTORY_VAL_RATIO", "FACTORY_BG_DIR"):
        monkeypatch.delenv(name, raising=False)

    out_dir = tmp_path / "traffic_signs"
    generate_traffic_sign_dataset(output_dir=str(out_dir), num_images=1, img_size=128)

    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "train" / "images" / "img_00000.jpg").is_file()
    assert (out_dir / "train" / "labels" / "img_00000.txt").is_file()


def test_dataset_generator_help_does_not_create_default_outputs(tmp_path):
    scripts = [
        PROJECT_ROOT / "scripts" / "generate_shape_dataset.py",
        PROJECT_ROOT / "scripts" / "generate_traffic_sign_dataset.py",
    ]

    for script in scripts:
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        assert result.returncode == 0
        assert "usage:" in result.stdout

    assert not (tmp_path / "datasets").exists()


def test_dataset_generator_cli_accepts_minimal_arguments(tmp_path):
    shape_out = tmp_path / "shape_cli"
    sign_out = tmp_path / "sign_cli"
    commands = [
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "generate_shape_dataset.py"),
            "--output-dir",
            str(shape_out),
            "--num-images",
            "1",
            "--img-size",
            "128",
            "--classes",
            "red_circle",
        ],
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "generate_traffic_sign_dataset.py"),
            "--output-dir",
            str(sign_out),
            "--num-images",
            "1",
            "--img-size",
            "128",
            "--classes",
            "speed_30",
        ],
    ]

    for command in commands:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert result.returncode == 0, result.stderr

    assert (shape_out / "data.yaml").is_file()
    assert (sign_out / "data.yaml").is_file()
