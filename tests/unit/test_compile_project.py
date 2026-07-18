from pathlib import Path
import subprocess
import sys

from tools.compile_project import compile_project, iter_python_sources

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_compile_project_skips_pytest_tmp_bad_fixtures(tmp_path):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests" / "pytest_tmp" / "bad").mkdir(parents=True)
    (tmp_path / "tests" / "pytest_tmp_custom" / "bad").mkdir(parents=True)
    (tmp_path / "yolov8" / "runtime.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "tools" / "helper.py").write_text("value = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "pytest_tmp" / "bad" / "fixture.py").write_text("    broken\n", encoding="utf-8")
    (tmp_path / "tests" / "pytest_tmp_custom" / "bad" / "fixture.py").write_text(
        "    broken\n", encoding="utf-8"
    )

    discovered = {path.relative_to(tmp_path).as_posix() for path in iter_python_sources(tmp_path)}

    assert discovered == {"tools/helper.py", "yolov8/runtime.py"}
    assert compile_project(tmp_path, quiet=True)


def test_compile_project_skips_runtime_weight_hub(tmp_path):
    source = tmp_path / "yolov8" / "runtime.py"
    cached_source = tmp_path / "yolov8" / "weights" / "hub" / "vendored.py"
    source.parent.mkdir(parents=True)
    cached_source.parent.mkdir(parents=True)
    source.write_text("value = 1\n", encoding="utf-8")
    cached_source.write_text("    broken\n", encoding="utf-8")

    discovered = {
        path.relative_to(tmp_path).as_posix()
        for path in iter_python_sources(tmp_path)
    }

    assert discovered == {"yolov8/runtime.py"}
    assert compile_project(tmp_path, quiet=True)


def test_compile_project_current_sources():
    assert compile_project(PROJECT_ROOT, quiet=True)


def test_legacy_check_compile_uses_project_discovery_without_file_list(tmp_path):
    script = PROJECT_ROOT / "dev_tools" / "check_compile.py"
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "yolov8" / "runtime.py").write_text("value = 1\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(tmp_path),
            "--quiet",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Total error files: 0" in result.stdout
    assert (tmp_path / "compile_errors.txt").is_file()
    assert not (PROJECT_ROOT / "compile_errors.txt").exists()
