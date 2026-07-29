from pathlib import Path

from setuptools import find_packages

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_python_build_contract_matches_environment_constraints():
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)

    assert pyproject["build-system"]["requires"] == [
        "setuptools>=65.5.1,<67.0.0",
        "wheel",
    ]
    assert pyproject["project"]["scripts"]["yolov8"] == "yolov8.cli:cli"
    assert (
        pyproject["project"]["gui-scripts"]["yolov8-industrial"]
        == "yolov8.gui.main:main"
    )
    assert "optional-dependencies" in pyproject["project"]["dynamic"]
    assert pyproject["tool"]["setuptools"]["dynamic"]["optional-dependencies"][
        "gui"
    ] == {"file": ["requirements-gui.txt"]}


def test_wheel_contract_includes_runtime_assets_and_excludes_bytecode_packages():
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)

    package_data = pyproject["tool"]["setuptools"]["package-data"]["yolov8"]
    excludes = pyproject["tool"]["setuptools"]["packages"]["find"]["exclude"]
    manifest = (PROJECT_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "config.yaml" in package_data
    assert "gui/styles/*.qss" in package_data
    assert "weights/yolov8n.pt" in package_data
    assert "weights/_model_library_meta.json" in package_data
    assert "yolov8*.__pycache__*" in excludes
    assert "global-exclude *.py[cod]" in manifest


def test_declared_runtime_model_assets_are_versioned_by_the_source_tree():
    ignored_patterns = {
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    runtime_assets = (
        "yolov8/weights/_model_library_meta.json",
        "yolov8/weights/yolov8n.pt",
    )

    for relative_path in runtime_assets:
        assert f"!{relative_path}" in ignored_patterns
        assert (PROJECT_ROOT / relative_path).is_file()


def test_federated_runtime_is_discovered_as_a_wheel_package():
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)

    package_find = pyproject["tool"]["setuptools"]["packages"]["find"]
    packages = find_packages(
        where=str(PROJECT_ROOT),
        include=package_find["include"],
        exclude=package_find["exclude"],
    )

    assert "yolov8.core.experimental.federated" in packages


def test_source_archive_excludes_only_root_runtime_directories():
    attributes = {
        line.strip()
        for line in (PROJECT_ROOT / ".gitattributes").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    runtime_directories = {
        ".github",
        ".idea",
        ".vscode",
        "cache",
        "datasets",
        "htmlcov",
        "logs",
        "mlruns",
        "models",
        "output",
        "runs",
        "temp",
        "tests/pytest_tmp",
        "wandb",
        "weights",
    }

    for directory in runtime_directories:
        assert f"/{directory} export-ignore" in attributes
        assert f"{directory} export-ignore" not in attributes
