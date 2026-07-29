"""Transactional filesystem scanner and indexes for the module registry."""

from __future__ import annotations

import fnmatch
import os
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Optional, Sequence, Union

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.common.repo_hygiene import is_runtime_noise_path
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.model.module_analyzer import (
    ModuleAnalysisError,
    ModuleAnalyzer,
)
from yolov8.utils.model.module_registry_types import (
    ModuleInfo,
    ModuleRegistrySettings,
    ModuleScanError,
)

logger = get_logger(__name__)

PathLike = Union[str, os.PathLike[str]]


@dataclass(frozen=True)
class _FileFingerprint:
    modified_ns: int
    size: int
    digest: str


class ModuleNameCollisionError(ValueError):
    """Raised when two source files resolve to the same registry module name."""


class ModuleRegistryScanner:
    """Own filesystem discovery, analysis cache, and derived indexes."""

    def __init__(
        self,
        settings: ModuleRegistrySettings | None = None,
        *,
        config: Any = None,
        analyzer: ModuleAnalyzer | None = None,
    ) -> None:
        if settings is not None and config is not None:
            raise ValueError("settings 与 config 不能同时提供")
        self.settings = settings or ModuleRegistrySettings.from_config(config)
        self.modules: dict[str, ModuleInfo] = {}
        self.function_map: dict[str, list[str]] = defaultdict(list)
        self.dependency_graph: dict[str, set[str]] = {}
        self.reverse_dependency_graph: dict[str, set[str]] = defaultdict(set)
        self.analyzer = analyzer or ModuleAnalyzer()
        self.last_scan_errors: dict[str, ModuleScanError] = {}

        self._scan_cache: dict[str, _FileFingerprint] = {}
        self._path_to_module: dict[str, str] = {}
        self._root_to_paths: dict[str, set[str]] = defaultdict(set)
        self._lock = threading.RLock()

    def scan_modules(
        self,
        base_paths: PathLike | Sequence[PathLike],
        exclude_patterns: Optional[Sequence[str]] = None,
        force_rescan: bool = False,
    ) -> dict[str, ModuleInfo]:
        """Scan roots and atomically replace their registry state."""
        roots = self._normalize_roots(base_paths)
        patterns = (
            self.settings.exclude_patterns
            if exclude_patterns is None
            else ModuleRegistrySettings._validate_patterns(exclude_patterns)
        )

        with self._lock:
            candidates_by_root: dict[str, dict[str, tuple[Path, str]]] = {}
            scan_errors: dict[str, ModuleScanError] = {}
            for root in roots:
                root_key = str(root)
                if not root.exists():
                    logger.warning("Base path does not exist: %s", root)
                    candidates_by_root[root_key] = {}
                    continue
                if not root.is_dir():
                    error = ModuleScanError(
                        path=root_key,
                        error_type="NotADirectoryError",
                        message="扫描根路径不是目录",
                    )
                    scan_errors[root_key] = error
                    logger.warning("%s: %s", error.message, root)
                    candidates_by_root[root_key] = {}
                    continue
                logger.info("Scanning modules in: %s", root)
                candidates = self._collect_candidates(
                    root,
                    patterns,
                    scan_errors,
                )
                if root_key not in scan_errors:
                    candidates_by_root[root_key] = candidates

            scanned = self._build_and_commit_scan(
                candidates_by_root,
                scan_errors,
                force_rescan=bool(force_rescan),
            )
            self.last_scan_errors.clear()
            self.last_scan_errors.update(scan_errors)

        logger.info(
            "Scanned %d modules (%d errors)",
            len(scanned),
            len(scan_errors),
        )
        return scanned

    def remove_module(self, module_name: str) -> bool:
        """Remove one module and every derived index entry."""
        with self._lock:
            module = self.modules.pop(module_name, None)
            if module is None:
                return False
            path_key = str(Path(module.path).resolve())
            self._path_to_module.pop(path_key, None)
            self._scan_cache.pop(path_key, None)
            for paths in self._root_to_paths.values():
                paths.discard(path_key)
            self.analyzer.clear_cache(path_key)
            self._rebuild_indexes()
            return True

    def clear(self) -> None:
        """Release registry, dependency, fingerprint, and AST state."""
        with self._lock:
            self.modules.clear()
            self.function_map.clear()
            self.dependency_graph.clear()
            self.reverse_dependency_graph.clear()
            self.last_scan_errors.clear()
            self._scan_cache.clear()
            self._path_to_module.clear()
            self._root_to_paths.clear()
            self.analyzer.clear_cache()

    @staticmethod
    def _normalize_roots(
        base_paths: PathLike | Sequence[PathLike],
    ) -> list[Path]:
        if isinstance(base_paths, (str, os.PathLike)):
            values: Iterable[PathLike] = (base_paths,)
        elif isinstance(base_paths, Sequence):
            values = base_paths
        else:
            raise TypeError("base_paths 必须是路径或路径序列")

        roots: list[Path] = []
        seen: set[str] = set()
        for value in values:
            if not isinstance(value, (str, os.PathLike)):
                raise TypeError("base_paths 中的每一项都必须是路径")
            root = Path(value).expanduser().resolve()
            root_key = os.path.normcase(str(root))
            if root_key not in seen:
                seen.add(root_key)
                roots.append(root)
        return roots

    def _collect_candidates(
        self,
        root: Path,
        patterns: Sequence[str],
        scan_errors: dict[str, ModuleScanError],
    ) -> dict[str, tuple[Path, str]]:
        candidates: dict[str, tuple[Path, str]] = {}
        names: dict[str, str] = {}
        root_is_package = (root / "__init__.py").is_file()

        try:
            python_files = sorted(
                root.rglob("*.py"),
                key=lambda path: str(path).lower(),
            )
        except OSError as exc:
            scan_errors[str(root)] = self._scan_error(root, exc)
            return candidates

        for discovered_path in python_files:
            try:
                resolved_path = discovered_path.resolve(strict=True)
                relative_path = resolved_path.relative_to(root)
            except (OSError, ValueError) as exc:
                scan_errors[str(discovered_path)] = self._scan_error(
                    discovered_path,
                    exc,
                )
                continue
            if is_runtime_noise_path(resolved_path):
                continue
            if self._matches_exclusion(relative_path, patterns):
                continue
            if (
                resolved_path.name.startswith("__")
                and resolved_path.name != "__init__.py"
            ):
                continue

            path_key = str(resolved_path)
            module_name = self._get_module_name(
                resolved_path,
                root,
                root_is_package=root_is_package,
            )
            previous_path = names.get(module_name)
            if previous_path is not None and previous_path != path_key:
                raise ModuleNameCollisionError(
                    f"模块名冲突 {module_name!r}: {previous_path} 与 {path_key}"
                )
            names[module_name] = path_key
            candidates[path_key] = (resolved_path, module_name)
        return candidates

    def _build_and_commit_scan(
        self,
        candidates_by_root: dict[str, dict[str, tuple[Path, str]]],
        scan_errors: dict[str, ModuleScanError],
        *,
        force_rescan: bool,
    ) -> dict[str, ModuleInfo]:
        working_modules = dict(self.modules)
        working_path_to_module = dict(self._path_to_module)
        working_cache = dict(self._scan_cache)
        working_roots = {
            root: set(paths) for root, paths in self._root_to_paths.items()
        }
        scanned: dict[str, ModuleInfo] = {}

        requested_previous_paths: set[str] = set()
        for root_key in candidates_by_root:
            requested_previous_paths.update(working_roots.get(root_key, set()))
        for path_key in requested_previous_paths:
            old_name = working_path_to_module.pop(path_key, None)
            if old_name is not None:
                working_modules.pop(old_name, None)

        self._validate_candidate_identity(
            candidates_by_root,
            working_modules,
            working_path_to_module,
        )

        for root_key, candidates in candidates_by_root.items():
            valid_paths: set[str] = set()
            for path_key, (path, module_name) in candidates.items():
                previous_name = self._path_to_module.get(path_key)
                previous_module = (
                    self.modules.get(previous_name)
                    if previous_name is not None
                    else None
                )
                try:
                    fingerprint_before = self._fingerprint(path)
                except OSError as exc:
                    scan_errors[path_key] = self._scan_error(path, exc)
                    working_cache.pop(path_key, None)
                    self.analyzer.clear_cache(path_key)
                    continue

                if (
                    not force_rescan
                    and previous_module is not None
                    and previous_name == module_name
                    and self._scan_cache.get(path_key) == fingerprint_before
                ):
                    working_modules[module_name] = previous_module
                    working_path_to_module[path_key] = module_name
                    working_cache[path_key] = fingerprint_before
                    valid_paths.add(path_key)
                    continue

                try:
                    module_info = self._scan_single_module(module_name, path)
                    fingerprint_after = self._fingerprint(path)
                    if fingerprint_before != fingerprint_after:
                        raise ModuleAnalysisError(
                            f"扫描期间文件发生变化，已放弃本次结果: {path}"
                        )
                except (ModuleAnalysisError, OSError) as exc:
                    scan_errors[path_key] = self._scan_error(path, exc)
                    working_cache.pop(path_key, None)
                    self.analyzer.clear_cache(path_key)
                    continue

                working_modules[module_name] = module_info
                working_path_to_module[path_key] = module_name
                working_cache[path_key] = fingerprint_after
                valid_paths.add(path_key)
                scanned[module_name] = module_info

            old_paths = working_roots.get(root_key, set())
            for removed_path in old_paths - valid_paths:
                working_cache.pop(removed_path, None)
                self.analyzer.clear_cache(removed_path)
            working_roots[root_key] = valid_paths

        self.modules.clear()
        self.modules.update(working_modules)
        self._path_to_module.clear()
        self._path_to_module.update(working_path_to_module)
        self._scan_cache.clear()
        self._scan_cache.update(working_cache)
        self._root_to_paths.clear()
        self._root_to_paths.update(working_roots)
        self._rebuild_indexes()
        return scanned

    @staticmethod
    def _validate_candidate_identity(
        candidates_by_root: dict[str, dict[str, tuple[Path, str]]],
        existing_modules: dict[str, ModuleInfo],
        existing_paths: dict[str, str],
    ) -> None:
        candidate_names: dict[str, str] = {}
        candidate_paths: dict[str, str] = {}
        for root_key, candidates in candidates_by_root.items():
            for path_key, (_, module_name) in candidates.items():
                previous_root = candidate_paths.get(path_key)
                if previous_root is not None and previous_root != root_key:
                    raise ModuleNameCollisionError(
                        f"扫描根路径重叠，文件被重复收集: {path_key}"
                    )
                previous_path = candidate_names.get(module_name)
                if previous_path is not None and previous_path != path_key:
                    raise ModuleNameCollisionError(
                        f"模块名冲突 {module_name!r}: {previous_path} 与 {path_key}"
                    )
                existing_name = existing_paths.get(path_key)
                if existing_name is not None and existing_name != module_name:
                    raise ModuleNameCollisionError(
                        f"文件 {path_key} 已注册为 {existing_name!r}，"
                        f"不能再次注册为 {module_name!r}"
                    )
                existing_module = existing_modules.get(module_name)
                if (
                    existing_module is not None
                    and str(Path(existing_module.path).resolve()) != path_key
                ):
                    raise ModuleNameCollisionError(
                        f"模块名冲突 {module_name!r}: "
                        f"{existing_module.path} 与 {path_key}"
                    )
                candidate_paths[path_key] = root_key
                candidate_names[module_name] = path_key

    @staticmethod
    def _matches_exclusion(
        relative_path: Path,
        patterns: Sequence[str],
    ) -> bool:
        posix_path = PurePosixPath(relative_path.as_posix())
        path_text = os.path.normcase(posix_path.as_posix()).replace("\\", "/")
        parts = tuple(os.path.normcase(part) for part in posix_path.parts)
        for raw_pattern in patterns:
            pattern = os.path.normcase(raw_pattern).replace("\\", "/")
            if "/" in pattern:
                if fnmatch.fnmatchcase(path_text, pattern) or posix_path.match(
                    raw_pattern.replace("\\", "/")
                ):
                    return True
            elif any(fnmatch.fnmatchcase(part, pattern) for part in parts):
                return True
        return False

    @staticmethod
    def _fingerprint(path: Path) -> _FileFingerprint:
        stat_result = path.stat()
        return _FileFingerprint(
            modified_ns=stat_result.st_mtime_ns,
            size=stat_result.st_size,
            digest=hash_file(path),
        )

    def _should_skip_scan(self, py_file: Path) -> bool:
        """Compatibility helper that does not mutate cache state."""
        try:
            fingerprint = self._fingerprint(py_file)
        except OSError:
            return False
        return self._scan_cache.get(str(py_file.resolve())) == fingerprint

    @staticmethod
    def _get_module_name(
        py_file: Path,
        base_path: Path,
        *,
        root_is_package: bool | None = None,
    ) -> str:
        relative_path = py_file.relative_to(base_path)
        package_root = (
            (base_path / "__init__.py").is_file()
            if root_is_package is None
            else root_is_package
        )
        module_parts = [base_path.name] if package_root else []
        module_parts.extend(relative_path.parts[:-1])
        if py_file.name != "__init__.py":
            module_parts.append(py_file.stem)
        return ".".join(module_parts) if module_parts else py_file.stem

    def _scan_single_module(
        self,
        module_name: str,
        file_path: PathLike,
    ) -> ModuleInfo:
        functions, classes, dependencies, imports, lines_of_code = (
            self.analyzer.analyze_file(file_path)
        )
        return ModuleInfo(
            name=module_name,
            path=str(Path(file_path).resolve()),
            functions=functions,
            classes=classes,
            dependencies=self._resolve_dependencies(
                dependencies,
                module_name,
                is_package=Path(file_path).name == "__init__.py",
            ),
            imports=imports,
            description=self._get_module_description(file_path),
            lines_of_code=lines_of_code,
        )

    def _get_module_description(self, file_path: PathLike) -> str:
        return self.analyzer.get_module_description(file_path)

    @staticmethod
    def _resolve_dependencies(
        dependencies: set[str],
        module_name: str,
        *,
        is_package: bool,
    ) -> set[str]:
        resolved: set[str] = set()
        package_parts = module_name.split(".")
        if not is_package:
            package_parts = package_parts[:-1]

        for dependency in dependencies:
            if not dependency.startswith("."):
                resolved.add(dependency)
                continue
            level = len(dependency) - len(dependency.lstrip("."))
            suffix = dependency[level:]
            keep_count = max(len(package_parts) - (level - 1), 0)
            parts = package_parts[:keep_count]
            if suffix:
                parts.extend(part for part in suffix.split(".") if part)
            if parts:
                resolved.add(".".join(parts))
        return resolved

    @staticmethod
    def _scan_error(path: Path, exc: BaseException) -> ModuleScanError:
        return ModuleScanError(
            path=str(path),
            error_type=type(exc).__name__,
            message=str(exc),
        )

    def _rebuild_indexes(self) -> None:
        function_map: dict[str, list[str]] = defaultdict(list)
        dependency_graph: dict[str, set[str]] = {}
        reverse_graph: dict[str, set[str]] = defaultdict(set)

        for module_name in sorted(self.modules):
            module = self.modules[module_name]
            for function_name in sorted({func.name for func in module.functions}):
                function_map[function_name].append(module_name)
            dependencies = set(module.dependencies)
            dependency_graph[module_name] = dependencies
            for dependency in dependencies:
                reverse_graph[dependency].add(module_name)

        self.function_map.clear()
        self.function_map.update(function_map)
        self.dependency_graph.clear()
        self.dependency_graph.update(dependency_graph)
        self.reverse_dependency_graph.clear()
        self.reverse_dependency_graph.update(reverse_graph)


__all__ = [
    "ModuleNameCollisionError",
    "ModuleRegistryScanner",
    "PathLike",
]
