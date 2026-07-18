"""Configuration and result models for isolated wheel acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class ConfigReader(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...


def _required(config: ConfigReader, key: str) -> Any:
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"Missing isolated-install configuration: {key}")
    return value


def _child_directory_name(value: Any, key: str) -> str:
    text = str(value).strip()
    path = Path(text)
    if not text or path.is_absolute() or path.name != text:
        raise ValueError(f"{key} must be a single relative directory name")
    return text


@dataclass(frozen=True)
class IsolatedInstallSettings:
    """All configurable process and acceptance thresholds."""

    pip_timeout_seconds: float
    probe_timeout_seconds: float
    terminate_timeout_seconds: float
    output_max_chars: int
    minimum_stylesheet_characters: int
    stylesheet_name: str
    qt_platform: str
    site_packages_directory: str
    runtime_directory: str
    report_filename: str
    temporary_prefix: str
    required_gui_entrypoint: str
    required_gui_entrypoint_target: str
    required_navigation_pages: tuple[str, ...]
    event_process_iterations: int
    event_process_interval_ms: int
    disable_auto_install: bool
    enable_system_tray: bool

    @classmethod
    def from_config(cls, config: ConfigReader | None = None) -> "IsolatedInstallSettings":
        if config is None:
            from yolov8.utils.config import get_config_manager

            config = get_config_manager()
        prefix = "release.isolated_install"
        settings = cls(
            pip_timeout_seconds=float(_required(config, f"{prefix}.pip_timeout_seconds")),
            probe_timeout_seconds=float(_required(config, f"{prefix}.probe_timeout_seconds")),
            terminate_timeout_seconds=float(_required(config, f"{prefix}.terminate_timeout_seconds")),
            output_max_chars=int(_required(config, f"{prefix}.output_max_chars")),
            minimum_stylesheet_characters=int(
                _required(config, f"{prefix}.minimum_stylesheet_characters")
            ),
            stylesheet_name=str(_required(config, f"{prefix}.stylesheet_name")).strip(),
            qt_platform=str(_required(config, f"{prefix}.qt_platform")).strip(),
            site_packages_directory=_child_directory_name(
                _required(config, f"{prefix}.site_packages_directory"),
                f"{prefix}.site_packages_directory",
            ),
            runtime_directory=_child_directory_name(
                _required(config, f"{prefix}.runtime_directory"),
                f"{prefix}.runtime_directory",
            ),
            report_filename=_child_directory_name(
                _required(config, f"{prefix}.report_filename"),
                f"{prefix}.report_filename",
            ),
            temporary_prefix=str(_required(config, f"{prefix}.temporary_prefix")).strip(),
            required_gui_entrypoint=str(
                _required(config, f"{prefix}.required_gui_entrypoint")
            ).strip(),
            required_gui_entrypoint_target=str(
                _required(config, f"{prefix}.required_gui_entrypoint_target")
            ).strip(),
            required_navigation_pages=tuple(
                str(item).strip()
                for item in _required(config, f"{prefix}.required_navigation_pages")
                if str(item).strip()
            ),
            event_process_iterations=int(
                _required(config, f"{prefix}.event_process_iterations")
            ),
            event_process_interval_ms=int(
                _required(config, f"{prefix}.event_process_interval_ms")
            ),
            disable_auto_install=bool(_required(config, f"{prefix}.disable_auto_install")),
            enable_system_tray=bool(_required(config, f"{prefix}.enable_system_tray")),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        positive_numbers = {
            "pip_timeout_seconds": self.pip_timeout_seconds,
            "probe_timeout_seconds": self.probe_timeout_seconds,
            "output_max_chars": self.output_max_chars,
            "minimum_stylesheet_characters": self.minimum_stylesheet_characters,
            "event_process_iterations": self.event_process_iterations,
        }
        for name, value in positive_numbers.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.terminate_timeout_seconds < 0 or self.event_process_interval_ms < 0:
            raise ValueError("termination and event intervals must not be negative")
        if not all(
            (
                self.stylesheet_name,
                self.qt_platform,
                self.temporary_prefix,
                self.required_gui_entrypoint,
                self.required_gui_entrypoint_target,
                self.required_navigation_pages,
            )
        ):
            raise ValueError("isolated-install string and list settings must not be empty")


@dataclass(frozen=True)
class IsolatedInstallReport:
    """Serializable observations produced from the installed wheel."""

    successful: bool
    package_file: str
    probe_file: str
    gui_entrypoints: tuple[tuple[str, str], ...]
    stylesheet_characters: int
    config_theme: str
    main_window_visible: bool
    main_window_closed: bool
    navigation_page_ids: tuple[str, ...]
    project_health_loaded: bool
    simulation_acceptance_state: str
    simulation_acceptance_message: str
    non_daemon_threads_after_close: tuple[str, ...]
    child_processes_after_close: tuple[int, ...]
    errors: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IsolatedInstallReport":
        return cls(
            successful=bool(payload.get("successful", False)),
            package_file=str(payload.get("package_file", "")),
            probe_file=str(payload.get("probe_file", "")),
            gui_entrypoints=tuple(
                (str(item[0]), str(item[1]))
                for item in payload.get("gui_entrypoints", ())
                if isinstance(item, (list, tuple)) and len(item) == 2
            ),
            stylesheet_characters=int(payload.get("stylesheet_characters", 0)),
            config_theme=str(payload.get("config_theme", "")),
            main_window_visible=bool(payload.get("main_window_visible", False)),
            main_window_closed=bool(payload.get("main_window_closed", False)),
            navigation_page_ids=tuple(payload.get("navigation_page_ids", ())),
            project_health_loaded=bool(payload.get("project_health_loaded", False)),
            simulation_acceptance_state=str(payload.get("simulation_acceptance_state", "")),
            simulation_acceptance_message=str(payload.get("simulation_acceptance_message", "")),
            non_daemon_threads_after_close=tuple(payload.get("non_daemon_threads_after_close", ())),
            child_processes_after_close=tuple(
                int(pid) for pid in payload.get("child_processes_after_close", ())
            ),
            errors=tuple(str(error) for error in payload.get("errors", ())),
        )

    def validate(self, expected_package_root: Path, settings: IsolatedInstallSettings) -> None:
        expected_root = expected_package_root.resolve()
        issues = list(self.errors)
        for label, value in (("package", self.package_file), ("probe", self.probe_file)):
            try:
                if not Path(value).resolve().is_relative_to(expected_root):
                    issues.append(f"{label} imported outside isolated target: {value}")
            except (OSError, ValueError):
                issues.append(f"{label} import path is invalid: {value}")
        entrypoints = dict(self.gui_entrypoints)
        actual_target = entrypoints.get(settings.required_gui_entrypoint)
        if actual_target != settings.required_gui_entrypoint_target:
            issues.append(
                "invalid GUI entrypoint: "
                f"{settings.required_gui_entrypoint}={actual_target or '<missing>'}"
            )
        if self.stylesheet_characters < settings.minimum_stylesheet_characters:
            issues.append("packaged stylesheet is missing or truncated")
        if not self.config_theme:
            issues.append("packaged default configuration did not load")
        if not self.main_window_visible or not self.main_window_closed:
            issues.append("PySide6 main window did not complete its show/close lifecycle")
        missing_pages = sorted(set(settings.required_navigation_pages) - set(self.navigation_page_ids))
        if missing_pages:
            issues.append(f"missing navigation pages: {', '.join(missing_pages)}")
        if not self.project_health_loaded:
            issues.append("Project Health page failed to load")
        if self.simulation_acceptance_state != "source_required":
            issues.append("installed Project Health did not report the source-only acceptance boundary")
        if self.non_daemon_threads_after_close:
            issues.append("non-daemon Python threads remained after close")
        if self.child_processes_after_close:
            issues.append("child processes remained after close")
        if not self.successful:
            issues.append("installed probe reported failure")
        if issues:
            raise ValueError("; ".join(dict.fromkeys(issues)))


__all__ = ["IsolatedInstallReport", "IsolatedInstallSettings"]
