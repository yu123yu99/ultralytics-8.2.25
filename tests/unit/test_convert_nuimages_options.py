from pathlib import Path

from scripts.convert_nuimages import (
    DEFAULT_DATAROOT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_VERSIONS,
    _parse_versions,
    _resolve_conversion_options,
)


def test_parse_versions_ignores_empty_items():
    assert _parse_versions("v1.0-val, ,v1.0-train") == ["v1.0-val", "v1.0-train"]
    assert _parse_versions(None) == list(DEFAULT_VERSIONS)


def test_resolve_conversion_options_uses_relative_defaults(monkeypatch):
    monkeypatch.delenv("NUIMAGES_ROOT", raising=False)
    monkeypatch.delenv("NUIMAGES_YOLO_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("NUIMAGES_VERSIONS", raising=False)
    monkeypatch.delenv("NUIMAGES_CONVERT_WORKERS", raising=False)

    dataroot, output_dir, versions, workers = _resolve_conversion_options()

    assert dataroot == Path(DEFAULT_DATAROOT)
    assert output_dir == Path(DEFAULT_OUTPUT_DIR)
    assert versions == list(DEFAULT_VERSIONS)
    assert workers == 8


def test_resolve_conversion_options_prefers_explicit_values(monkeypatch, tmp_path):
    monkeypatch.setenv("NUIMAGES_ROOT", "ignored/root")
    monkeypatch.setenv("NUIMAGES_YOLO_OUTPUT_DIR", "ignored/output")
    monkeypatch.setenv("NUIMAGES_VERSIONS", "ignored-version")
    monkeypatch.setenv("NUIMAGES_CONVERT_WORKERS", "3")

    dataroot, output_dir, versions, workers = _resolve_conversion_options(
        dataroot=tmp_path / "nuimages",
        output_dir=tmp_path / "converted",
        versions="v1.0-mini",
        max_workers=0,
    )

    assert dataroot == tmp_path / "nuimages"
    assert output_dir == tmp_path / "converted"
    assert versions == ["v1.0-mini"]
    assert workers == 1
