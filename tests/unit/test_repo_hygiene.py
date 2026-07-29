from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    import tomli as tomllib

from yolov8.utils.common.repo_hygiene import (
    iter_hardcoded_path_matches,
    iter_runtime_python_files,
    iter_text_encoding_issues,
    is_runtime_noise_path,
    load_hardcoded_path_guard_config,
    load_text_encoding_guard_config,
)


ROOT = Path(__file__).resolve().parents[2]


def test_runtime_noise_classifier_marks_package_cargo():
    assert is_runtime_noise_path(ROOT / "yolov8" / "tests" / "test_quality_systems.py")
    assert is_runtime_noise_path(ROOT / "yolov8" / "weights" / "hub" / "vendor" / "setup.py")
    assert is_runtime_noise_path(ROOT / "yolov8" / "utils" / "ops_feature_hub.bootstrap.bak.py")
    assert not is_runtime_noise_path(ROOT / "yolov8" / "core" / "unified_yolo.py")


def test_iter_runtime_python_files_skips_noise_subtrees(tmp_path):
    runtime_root = tmp_path / "yolov8"
    (runtime_root / "core").mkdir(parents=True)
    (runtime_root / "tests").mkdir()
    (runtime_root / "weights" / "hub").mkdir(parents=True)
    (runtime_root / "utils").mkdir()

    (runtime_root / "core" / "runtime.py").write_text("value = 1\n", encoding="utf-8")
    (runtime_root / "tests" / "legacy_test.py").write_text("value = 2\n", encoding="utf-8")
    (runtime_root / "weights" / "hub" / "vendor.py").write_text("value = 3\n", encoding="utf-8")
    (runtime_root / "utils" / "ops_feature_hub.bootstrap.bak.py").write_text("value = 4\n", encoding="utf-8")
    (runtime_root / "utils" / "kept.py").write_text("value = 5\n", encoding="utf-8")

    discovered = sorted(path.relative_to(runtime_root).as_posix() for path in iter_runtime_python_files(runtime_root))
    assert discovered == ["core/runtime.py", "utils/kept.py"]


def test_export_rules_cover_non_runtime_package_cargo():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for expected in (
        "datasets export-ignore",
        "runs export-ignore",
        "tests/pytest_tmp export-ignore",
        "weights export-ignore",
        "yolov8/tests export-ignore",
        "yolov8/test_assets export-ignore",
        "yolov8/weights/hub export-ignore",
        "yolov8/utils/ops_feature_hub.bootstrap.bak.py export-ignore",
    ):
        assert expected in attrs

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "target-version = ['py310']" in pyproject
    assert "yolov8/tests" in pyproject
    assert "yolov8/weights/hub" in pyproject


def test_local_artifact_ignore_rules_cover_training_outputs():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for expected in (
        "/tests/pytest_tmp*/",
        "datasets/**/*.cache",
        "datasets/**/*.npy",
        "!yolov8/weights/",
        "yolov8/weights/*",
        "!yolov8/weights/.gitkeep",
        "*.engine",
        "*.torchscript",
        "wandb/",
        "mlruns/",
    ):
        assert expected in gitignore
    assert (ROOT / "yolov8" / "weights" / ".gitkeep").is_file()

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for expected in ('"datasets"', '"runs"', '"weights"', '"output"'):
        assert expected in pyproject

    repo_hygiene = (ROOT / "config" / "repo_hygiene.yaml").read_text(encoding="utf-8")
    for expected in (
        "tracked_artifact_cleanup:",
        "require_gitignore_match: true",
        "- datasets",
        '- "tests/pytest_tmp*"',
        '- "*.engine"',
    ):
        assert expected in repo_hygiene


def test_pyproject_limits_setuptools_package_discovery():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)

    assert pyproject["build-system"]["build-backend"] == "setuptools.build_meta"
    assert pyproject["project"]["dynamic"] == [
        "version",
        "dependencies",
        "optional-dependencies",
    ]
    assert pyproject["project"]["gui-scripts"] == {
        "yolov8-industrial": "yolov8.gui.main:main"
    }

    setuptools = pyproject["tool"]["setuptools"]
    package_finder = setuptools["packages"]["find"]
    assert package_finder["where"] == ["."]
    assert package_finder["include"] == ["yolov8*"]
    assert package_finder["exclude"] == [
        "yolov8.tests*",
        "yolov8.test_assets*",
        "yolov8.test_data*",
        "yolov8.weights.hub*",
        "yolov8.__pycache__*",
        "yolov8*.__pycache__*",
    ]
    assert setuptools["dynamic"]["version"] == {"attr": "yolov8.version.__version__"}
    assert setuptools["dynamic"]["dependencies"] == {"file": ["requirements.txt"]}
    assert setuptools["dynamic"]["optional-dependencies"] == {
        "gui": {"file": ["requirements-gui.txt"]}
    }

    package_data = set(setuptools["package-data"]["yolov8"])
    assert {
        "config.yaml",
        "config/*.yaml",
        "gui/styles/*.qss",
        "inventory.json",
    } <= package_data
    assert not any(pattern.startswith("**/") or "tests/" in pattern for pattern in package_data)

    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for excluded_tree in (
        "yolov8/test_assets",
        "yolov8/test_data",
        "yolov8/tests",
        "yolov8/weights/hub",
    ):
        assert f"recursive-exclude {excluded_tree} *" in manifest


def test_hardcoded_path_guard_blocks_machine_local_project_paths(tmp_path):
    (tmp_path / "src").mkdir()
    leaking_file = tmp_path / "src" / "notes.md"
    leaking_file.write_text(
        "run D:\\YOLOv8\\ultralytics-8.2.25\\main.py\n",
        encoding="utf-8",
    )
    allowed_file = tmp_path / "src" / "dataset.md"
    allowed_file.write_text(
        "data D:\\YOLOv8\\ultralytics-8.2.25\\datasets\\bdd100k\n",
        encoding="utf-8",
    )
    config = {
        "forbidden_fragments": ["D:\\YOLOv8\\ultralytics-8.2.25"],
        "scan_roots": ["src"],
        "allowed_paths": ["src/dataset.md"],
    }

    matches = list(iter_hardcoded_path_matches(tmp_path, config))

    assert len(matches) == 1
    assert matches[0].path == leaking_file
    assert matches[0].line_number == 1


def test_project_hardcoded_path_guard_has_no_unapproved_matches():
    config = load_hardcoded_path_guard_config(ROOT / "config" / "repo_hygiene.yaml")

    matches = list(iter_hardcoded_path_matches(ROOT, config))

    assert matches == []


def test_text_encoding_guard_reports_invalid_and_suspicious_text(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "valid.py").write_text("message = '中文'\n", encoding="utf-8")
    (tmp_path / "src" / "invalid.py").write_bytes(b"value = '\xff'\n")
    (tmp_path / "src" / "replacement.md").write_text("bad: " + chr(0xFFFD), encoding="utf-8")
    (tmp_path / "src" / "private.md").write_text("bad: " + chr(0xE000), encoding="utf-8")
    (tmp_path / "src" / "control.md").write_text("bad: " + chr(0x0085), encoding="utf-8")
    (tmp_path / "src" / "mojibake.md").write_text("bad: " + chr(0x9225), encoding="utf-8")
    (tmp_path / "src" / "ignored.md").write_text("bad: " + chr(0x9225), encoding="utf-8")
    config = {
        "tracked_only": False,
        "scan_roots": ["src"],
        "text_suffixes": [".py", ".md"],
        "excluded_paths": ["src/ignored.md"],
        "known_mojibake_tokens": [chr(0x9225)],
    }

    issues = list(iter_text_encoding_issues(tmp_path, config))

    assert {(issue.path.name, issue.kind) for issue in issues} == {
        ("invalid.py", "invalid_utf8"),
        ("replacement.md", "replacement_character"),
        ("private.md", "private_use_character"),
        ("control.md", "c1_control_character"),
        ("mojibake.md", "known_mojibake"),
    }


def test_project_text_encoding_guard_has_no_unapproved_issues():
    config = load_text_encoding_guard_config(ROOT / "config" / "repo_hygiene.yaml")

    issues = list(iter_text_encoding_issues(ROOT, config))

    assert issues == []


def test_project_command_execution_avoids_shell_string_antipatterns():
    forbidden_tokens = (
        "shell=True",
        "os.system(",
        "subprocess.Popen(f",
        "subprocess.run(cmd, shell",
        "subprocess.check_call(f",
    )
    offenders = []

    for root_name in ("yolov8", "tools", "scripts"):
        for path in (ROOT / root_name).rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in forbidden_tokens:
                if token in text:
                    relative = path.relative_to(ROOT).as_posix()
                    offenders.append(f"{relative}: {token}")

    assert offenders == []


def test_recovery_bootstrap_moved_out_of_runtime_package():
    assert not (ROOT / "yolov8" / "utils" / "ops_feature_hub.bootstrap.bak.py").exists()
    assert (ROOT / "support" / "tools" / "ops_feature_hub.bootstrap.bak.py").exists()
