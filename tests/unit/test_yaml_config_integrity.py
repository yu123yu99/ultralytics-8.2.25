from __future__ import annotations

import json
from pathlib import Path

import yaml

try:
    import tomllib
except ImportError:
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_ROOTS = (
    ".github",
    "assets",
    "config",
    "data",
    "infrastructure",
    "tests",
    "tools",
    "yolov8",
)
_EXCLUDED_PARTS = {
    ".codegraph",
    "__pycache__",
    "deploy_package",
    "dist",
    "ecosystem_runtimes",
    "runs",
}


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            line = key_node.start_mark.line + 1
            raise AssertionError(f"duplicate YAML key {key!r} at line {line}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _is_source_yaml(path: Path) -> bool:
    relative = path.relative_to(PROJECT_ROOT)
    return not any(
        part in _EXCLUDED_PARTS
        or part.startswith("pytest_tmp")
        or part.startswith(".pytest_tmp")
        for part in relative.parts
    )


def _project_yaml_paths() -> list[Path]:
    paths = set(PROJECT_ROOT.glob("*.yaml")) | set(PROJECT_ROOT.glob("*.yml"))
    for directory in _SOURCE_ROOTS:
        source_root = PROJECT_ROOT / directory
        if not source_root.exists():
            continue
        paths.update(source_root.rglob("*.yaml"))
        paths.update(source_root.rglob("*.yml"))
    return sorted((path for path in paths if _is_source_yaml(path)), key=lambda path: path.as_posix())


def _load_unique_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)


def test_all_project_owned_yaml_files_parse_without_duplicate_keys() -> None:
    paths = _project_yaml_paths()
    assert paths

    for path in paths:
        try:
            _load_unique_yaml(path)
        except Exception as exc:
            relative = path.relative_to(PROJECT_ROOT)
            raise AssertionError(f"invalid YAML source {relative}: {exc}") from exc


def test_deployment_template_preserves_complete_workflow_contract() -> None:
    path = PROJECT_ROOT / "yolov8" / "deployment" / "package" / "configs" / "config.yaml"
    workflow = _load_unique_yaml(path)["workflow"]

    assert workflow["auto_data_prep"] is False
    assert workflow["auto_train"] is True
    assert workflow["auto_optimize"] is True
    assert workflow["auto_deploy"] is True
    assert workflow["scripts"] == {
        "python": "sys.executable",
        "main": "main.py",
    }
    assert workflow["timeout"]["optimization"] == 600


def _construct_unique_json_object(pairs):
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise AssertionError(f"duplicate JSON key {key!r}")
        mapping[key] = value
    return mapping


def test_project_owned_json_files_parse_without_duplicate_keys() -> None:
    paths = [
        *sorted((PROJECT_ROOT / "yolov8" / ".vscode").glob("*.json")),
        *sorted((PROJECT_ROOT / "yolov8" / "config").glob("*.json")),
        PROJECT_ROOT / "yolov8" / "inventory.json",
    ]
    assert paths

    for path in paths:
        try:
            json.loads(
                path.read_text(encoding="utf-8"),
                object_pairs_hook=_construct_unique_json_object,
            )
        except Exception as exc:
            relative = path.relative_to(PROJECT_ROOT)
            raise AssertionError(f"invalid JSON source {relative}: {exc}") from exc


def test_project_toml_configuration_parses() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)

    assert isinstance(data, dict)
    assert "tool" in data
