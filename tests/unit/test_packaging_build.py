from setuptools import Distribution

from setup import RuntimeCleanBuildPy, remove_bytecode_artifacts, remove_test_modules


def test_remove_bytecode_artifacts_only_removes_bytecode_and_empty_cache_dirs(
    tmp_path,
):
    package_dir = tmp_path / "build" / "lib" / "sample"
    cache_dir = package_dir / "__pycache__"
    retained_cache_dir = package_dir / "nested" / "__pycache__"
    cache_dir.mkdir(parents=True)
    retained_cache_dir.mkdir(parents=True)

    source_file = package_dir / "module.py"
    resource_file = package_dir / "theme.qss"
    pyc_file = cache_dir / "module.cpython-310.pyc"
    pyo_file = package_dir / "legacy.pyo"
    retained_file = retained_cache_dir / "metadata.json"
    source_file.write_text("VALUE = 1\n", encoding="utf-8")
    resource_file.write_text("QWidget {}\n", encoding="utf-8")
    pyc_file.write_bytes(b"cached")
    pyo_file.write_bytes(b"optimized")
    retained_file.write_text("{}", encoding="utf-8")

    removed_files, removed_dirs = remove_bytecode_artifacts(tmp_path / "build" / "lib")

    assert (removed_files, removed_dirs) == (2, 1)
    assert not pyc_file.exists()
    assert not pyo_file.exists()
    assert not cache_dir.exists()
    assert retained_cache_dir.is_dir()
    assert source_file.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert resource_file.read_text(encoding="utf-8") == "QWidget {}\n"
    assert retained_file.read_text(encoding="utf-8") == "{}"


def test_remove_bytecode_artifacts_accepts_missing_build_tree(tmp_path):
    assert remove_bytecode_artifacts(tmp_path / "missing") == (0, 0)


def test_remove_test_modules_preserves_runtime_modules(tmp_path):
    package_dir = tmp_path / "build" / "lib" / "sample"
    package_dir.mkdir(parents=True)
    test_module = package_dir / "test_runtime_smoke.py"
    suffix_test_module = package_dir / "runtime_integration_test.py"
    runtime_module = package_dir / "contest_runner.py"
    test_module.write_text("def test_smoke(): pass\n", encoding="utf-8")
    suffix_test_module.write_text("def test_integration(): pass\n", encoding="utf-8")
    runtime_module.write_text("VALUE = 1\n", encoding="utf-8")

    assert remove_test_modules(tmp_path / "build" / "lib") == 2
    assert not test_module.exists()
    assert not suffix_test_module.exists()
    assert runtime_module.read_text(encoding="utf-8") == "VALUE = 1\n"


def test_remove_test_modules_accepts_missing_build_tree(tmp_path):
    assert remove_test_modules(tmp_path / "missing") == 0


def test_runtime_clean_build_removes_reused_tree_before_copy(tmp_path, monkeypatch):
    build_lib = tmp_path / "build" / "lib"
    stale_module = build_lib / "sample" / "removed_module.py"
    stale_module.parent.mkdir(parents=True)
    stale_module.write_text("STALE = True\n", encoding="utf-8")

    def copy_current_sources(command):
        assert not build_lib.exists()
        current_module = build_lib / "sample" / "current_module.py"
        current_module.parent.mkdir(parents=True)
        current_module.write_text("CURRENT = True\n", encoding="utf-8")

    monkeypatch.setattr("setup._BuildPy.run", copy_current_sources)
    command = RuntimeCleanBuildPy(Distribution())
    command.build_lib = str(build_lib)

    command.run()

    assert not stale_module.exists()
    assert (build_lib / "sample" / "current_module.py").is_file()
