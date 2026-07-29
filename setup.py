from __future__ import annotations

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _BuildPy


def remove_bytecode_artifacts(build_root: str | Path) -> tuple[int, int]:
    """Remove stale Python bytecode from a setuptools build tree."""
    root = Path(build_root).resolve()
    if not root.is_dir():
        return 0, 0

    removed_files = 0
    for artifact in root.rglob("*.py[co]"):
        if artifact.is_file():
            artifact.unlink()
            removed_files += 1

    removed_dirs = 0
    cache_dirs = sorted(
        (path for path in root.rglob("__pycache__") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for cache_dir in cache_dirs:
        try:
            cache_dir.rmdir()
        except OSError:
            continue
        removed_dirs += 1

    return removed_files, removed_dirs


def remove_test_modules(build_root: str | Path) -> int:
    """Remove source-only test modules from a wheel build tree."""
    root = Path(build_root).resolve()
    if not root.is_dir():
        return 0

    removed_files = 0
    test_modules = set(root.rglob("test_*.py"))
    test_modules.update(root.rglob("*_test.py"))
    for test_module in sorted(test_modules):
        if test_module.is_file():
            test_module.unlink()
            removed_files += 1
    return removed_files


class RuntimeCleanBuildPy(_BuildPy):
    """Keep wheel contents independent from a reused local build tree."""

    def run(self) -> None:
        build_root = Path(self.build_lib).resolve()
        if build_root.is_dir():
            shutil.rmtree(build_root)
        super().run()
        remove_bytecode_artifacts(self.build_lib)
        remove_test_modules(self.build_lib)


if __name__ == "__main__":
    setup(cmdclass={"build_py": RuntimeCleanBuildPy})
