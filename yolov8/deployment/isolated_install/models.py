"""Configuration and result models for isolated wheel acceptance."""

from __future__ import annotations

import math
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


def _finite_float(
    config: ConfigReader,
    key: str,
    *,
    allow_zero: bool = False,
) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be {qualifier}")
    return number


def _integer(
    config: ConfigReader,
    key: str,
    *,
    allow_zero: bool = False,
) -> int:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        number = int(value)
        raw_number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if (
        not math.isfinite(raw_number)
        or raw_number != number
        or (number < 0 if allow_zero else number <= 0)
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be a {qualifier} integer")
    return number


def _boolean(config: ConfigReader, key: str) -> bool:
    value = _required(config, key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{key} must be a boolean")


def _string(config: ConfigReader, key: str) -> str:
    value = _required(config, key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    text = value.strip()
    if any(ord(character) < 32 for character in text):
        raise ValueError(f"{key} must not contain control characters")
    return text


_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


def _child_name(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a single relative name")
    text = value.strip()
    stem = text.split(".", 1)[0].upper()
    if (
        not text
        or text in {".", ".."}
        or text.endswith((" ", "."))
        or "/" in text
        or "\\" in text
        or ":" in text
        or any(ord(character) < 32 for character in text)
        or stem in _WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"{key} must be a single relative name")
    return text


def _child_directory_name(value: Any, key: str) -> str:
    try:
        return _child_name(value, key)
    except ValueError as exc:
        raise ValueError(f"{key} must be a single relative directory name") from exc


def _string_sequence(config: ConfigReader, key: str) -> tuple[str, ...]:
    value = _required(config, key)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list of strings")
    normalized = []
    for item in value:
        name = _child_name(item, key)
        if name not in normalized:
            normalized.append(name)
    if not normalized:
        raise ValueError(f"{key} must not be empty")
    return tuple(normalized)


@dataclass(frozen=True)
class IsolatedInstallSettings:
    """All configurable process and acceptance thresholds."""

    pip_timeout_seconds: float
    probe_timeout_seconds: float
    terminate_timeout_seconds: float
    output_max_chars: int
    minimum_stylesheet_characters: int
    max_wheel_bytes: int
    max_report_bytes: int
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
    def from_config(
        cls,
        config: ConfigReader | None = None,
    ) -> "IsolatedInstallSettings":
        if config is None:
            from yolov8.utils.config import get_config_manager

            config = get_config_manager()
        prefix = "release.isolated_install"
        settings = cls(
            pip_timeout_seconds=_finite_float(
                config,
                f"{prefix}.pip_timeout_seconds",
            ),
            probe_timeout_seconds=_finite_float(
                config,
                f"{prefix}.probe_timeout_seconds",
            ),
            terminate_timeout_seconds=_finite_float(
                config,
                f"{prefix}.terminate_timeout_seconds",
                allow_zero=True,
            ),
            output_max_chars=_integer(
                config,
                f"{prefix}.output_max_chars",
            ),
            minimum_stylesheet_characters=_integer(
                config,
                f"{prefix}.minimum_stylesheet_characters",
            ),
            max_wheel_bytes=_integer(
                config,
                f"{prefix}.max_wheel_bytes",
            ),
            max_report_bytes=_integer(
                config,
                f"{prefix}.max_report_bytes",
            ),
            stylesheet_name=_child_name(
                _required(config, f"{prefix}.stylesheet_name"),
                f"{prefix}.stylesheet_name",
            ),
            qt_platform=_child_name(
                _required(config, f"{prefix}.qt_platform"),
                f"{prefix}.qt_platform",
            ),
            site_packages_directory=_child_directory_name(
                _required(config, f"{prefix}.site_packages_directory"),
                f"{prefix}.site_packages_directory",
            ),
            runtime_directory=_child_directory_name(
                _required(config, f"{prefix}.runtime_directory"),
                f"{prefix}.runtime_directory",
            ),
            report_filename=_child_name(
                _required(config, f"{prefix}.report_filename"),
                f"{prefix}.report_filename",
            ),
            temporary_prefix=_child_name(
                _required(config, f"{prefix}.temporary_prefix"),
                f"{prefix}.temporary_prefix",
            ),
            required_gui_entrypoint=_child_name(
                _required(config, f"{prefix}.required_gui_entrypoint"),
                f"{prefix}.required_gui_entrypoint",
            ),
            required_gui_entrypoint_target=_string(
                config,
                f"{prefix}.required_gui_entrypoint_target",
            ),
            required_navigation_pages=_string_sequence(
                config,
                f"{prefix}.required_navigation_pages",
            ),
            event_process_iterations=_integer(
                config,
                f"{prefix}.event_process_iterations",
            ),
            event_process_interval_ms=_integer(
                config,
                f"{prefix}.event_process_interval_ms",
                allow_zero=True,
            ),
            disable_auto_install=_boolean(
                config,
                f"{prefix}.disable_auto_install",
            ),
            enable_system_tray=_boolean(
                config,
                f"{prefix}.enable_system_tray",
            ),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        numeric_values = {
            "pip_timeout_seconds": self.pip_timeout_seconds,
            "probe_timeout_seconds": self.probe_timeout_seconds,
            "terminate_timeout_seconds": self.terminate_timeout_seconds,
            "output_max_chars": self.output_max_chars,
            "minimum_stylesheet_characters": (self.minimum_stylesheet_characters),
            "max_wheel_bytes": self.max_wheel_bytes,
            "max_report_bytes": self.max_report_bytes,
            "event_process_iterations": self.event_process_iterations,
            "event_process_interval_ms": self.event_process_interval_ms,
        }
        for name, value in numeric_values.items():
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        integer_values = {
            "output_max_chars": self.output_max_chars,
            "minimum_stylesheet_characters": (self.minimum_stylesheet_characters),
            "max_wheel_bytes": self.max_wheel_bytes,
            "max_report_bytes": self.max_report_bytes,
            "event_process_iterations": self.event_process_iterations,
            "event_process_interval_ms": self.event_process_interval_ms,
        }
        for name, value in integer_values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if (
            self.pip_timeout_seconds <= 0
            or self.probe_timeout_seconds <= 0
            or self.output_max_chars <= 0
            or self.minimum_stylesheet_characters <= 0
            or self.max_wheel_bytes <= 0
            or self.max_report_bytes <= 0
            or self.event_process_iterations <= 0
        ):
            raise ValueError("isolated-install resource limits must be positive")
        if self.terminate_timeout_seconds < 0 or self.event_process_interval_ms < 0:
            raise ValueError("termination and event intervals must not be negative")
        if self.site_packages_directory.casefold() == self.runtime_directory.casefold():
            raise ValueError(
                "site_packages_directory and runtime_directory must differ"
            )
        _child_name(self.stylesheet_name, "stylesheet_name")
        _child_name(self.qt_platform, "qt_platform")
        _child_directory_name(
            self.site_packages_directory,
            "site_packages_directory",
        )
        _child_directory_name(
            self.runtime_directory,
            "runtime_directory",
        )
        _child_name(self.report_filename, "report_filename")
        _child_name(self.temporary_prefix, "temporary_prefix")
        _child_name(
            self.required_gui_entrypoint,
            "required_gui_entrypoint",
        )
        if (
            not isinstance(self.required_navigation_pages, tuple)
            or not self.required_navigation_pages
        ):
            raise ValueError("required_navigation_pages must be a non-empty tuple")
        for page_id in self.required_navigation_pages:
            _child_name(page_id, "required_navigation_pages")
        if not isinstance(self.disable_auto_install, bool) or not isinstance(
            self.enable_system_tray,
            bool,
        ):
            raise ValueError("isolated-install flags must be booleans")
        target = self.required_gui_entrypoint_target
        if not isinstance(target, str) or (
            target.count(":") != 1 or any(character.isspace() for character in target)
        ):
            raise ValueError("required_gui_entrypoint_target must use module:function")


def _payload_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _payload_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _payload_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _payload_string_tuple(
    payload: dict[str, Any],
    key: str,
) -> tuple[str, ...]:
    value = payload.get(key, ())
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list of strings")
    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be a list of strings")
    return tuple(value)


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
        if not isinstance(payload, dict):
            raise ValueError("isolated install report must be an object")
        raw_entrypoints = payload.get("gui_entrypoints", ())
        if isinstance(raw_entrypoints, (str, bytes)) or not isinstance(
            raw_entrypoints, (list, tuple)
        ):
            raise ValueError("gui_entrypoints must be a list of pairs")
        entrypoints = []
        for item in raw_entrypoints:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not all(isinstance(value, str) for value in item)
            ):
                raise ValueError("gui_entrypoints must contain string pairs")
            entrypoints.append((item[0], item[1]))

        raw_processes = payload.get("child_processes_after_close", ())
        if (
            isinstance(raw_processes, (str, bytes))
            or not isinstance(raw_processes, (list, tuple))
            or any(
                isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
                for pid in raw_processes
            )
        ):
            raise ValueError(
                "child_processes_after_close must contain positive integers"
            )

        return cls(
            successful=_payload_bool(payload, "successful"),
            package_file=_payload_string(payload, "package_file"),
            probe_file=_payload_string(payload, "probe_file"),
            gui_entrypoints=tuple(entrypoints),
            stylesheet_characters=_payload_int(
                payload,
                "stylesheet_characters",
            ),
            config_theme=_payload_string(payload, "config_theme"),
            main_window_visible=_payload_bool(
                payload,
                "main_window_visible",
            ),
            main_window_closed=_payload_bool(
                payload,
                "main_window_closed",
            ),
            navigation_page_ids=_payload_string_tuple(
                payload,
                "navigation_page_ids",
            ),
            project_health_loaded=_payload_bool(
                payload,
                "project_health_loaded",
            ),
            simulation_acceptance_state=_payload_string(
                payload,
                "simulation_acceptance_state",
            ),
            simulation_acceptance_message=_payload_string(
                payload,
                "simulation_acceptance_message",
            ),
            non_daemon_threads_after_close=_payload_string_tuple(
                payload,
                "non_daemon_threads_after_close",
            ),
            child_processes_after_close=tuple(raw_processes),
            errors=_payload_string_tuple(payload, "errors"),
        )

    def validate(
        self,
        expected_package_root: Path,
        settings: IsolatedInstallSettings,
    ) -> None:
        settings.validate()
        try:
            expected_root = expected_package_root.expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"isolated package root is invalid: {expected_package_root}"
            ) from exc
        if not expected_root.is_dir():
            raise ValueError(
                f"isolated package root is not a directory: {expected_root}"
            )

        issues = list(self.errors)
        for label, value in (
            ("package", self.package_file),
            ("probe", self.probe_file),
        ):
            if not value:
                issues.append(f"{label} import path is empty")
                continue
            raw_path = Path(value).expanduser()
            try:
                lexical_target = raw_path.resolve(strict=False)
            except (OSError, RuntimeError):
                issues.append(f"{label} import path is invalid: {value}")
                continue
            if not lexical_target.is_relative_to(expected_root):
                issues.append(f"{label} imported outside isolated target: {value}")
                continue
            if raw_path.is_symlink():
                issues.append(f"{label} import path is a symlink: {value}")
                continue
            try:
                resolved = raw_path.resolve(strict=True)
            except (OSError, RuntimeError):
                issues.append(f"{label} import path does not exist: {value}")
                continue
            if not resolved.is_file():
                issues.append(f"{label} import path is not a regular file: {value}")
                continue
            try:
                if resolved.stat().st_size <= 0:
                    issues.append(f"{label} import file is empty: {value}")
            except OSError:
                issues.append(f"{label} import file is unreadable: {value}")

        entrypoint_names = [name for name, _target in self.gui_entrypoints]
        if len(entrypoint_names) != len(set(entrypoint_names)):
            issues.append("duplicate GUI entrypoint names were reported")
        entrypoints = dict(self.gui_entrypoints)
        actual_target = entrypoints.get(settings.required_gui_entrypoint)
        if actual_target != settings.required_gui_entrypoint_target:
            issues.append(
                "invalid GUI entrypoint: "
                f"{settings.required_gui_entrypoint}="
                f"{actual_target or '<missing>'}"
            )
        if self.stylesheet_characters < settings.minimum_stylesheet_characters:
            issues.append("packaged stylesheet is missing or truncated")
        if not self.config_theme:
            issues.append("packaged default configuration did not load")
        if not self.main_window_visible or not self.main_window_closed:
            issues.append(
                "PySide6 main window did not complete its show/close lifecycle"
            )
        missing_pages = sorted(
            set(settings.required_navigation_pages) - set(self.navigation_page_ids)
        )
        if missing_pages:
            issues.append(f"missing navigation pages: {', '.join(missing_pages)}")
        if not self.project_health_loaded:
            issues.append("Project Health page failed to load")
        if self.simulation_acceptance_state != "source_required":
            issues.append(
                "installed Project Health did not report the source-only "
                "acceptance boundary"
            )
        if not self.simulation_acceptance_message:
            issues.append("simulation acceptance message is empty")
        if self.non_daemon_threads_after_close:
            issues.append("non-daemon Python threads remained after close")
        if self.child_processes_after_close:
            issues.append("child processes remained after close")
        if not self.successful:
            issues.append("installed probe reported failure")
        if issues:
            raise ValueError("; ".join(dict.fromkeys(issues)))


__all__ = ["IsolatedInstallReport", "IsolatedInstallSettings"]
