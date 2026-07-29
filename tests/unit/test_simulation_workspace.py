from pathlib import Path

from yolov8.simulation.workspace import resolve_simulation_profile_location


def test_profile_resolution_prefers_explicit_project_root(tmp_path):
    explicit_root = tmp_path / "explicit"
    current_root = tmp_path / "current"
    package_root = tmp_path / "package"
    for root in (explicit_root, current_root, package_root):
        (root / "config").mkdir(parents=True)
        (root / "config" / "simulation.yaml").write_text(
            "profile: test", encoding="utf-8"
        )

    location = resolve_simulation_profile_location(
        "config/simulation.yaml",
        explicit_project_root=explicit_root,
        current_directory=current_root,
        package_project_root=package_root,
    )

    assert location.path == explicit_root / "config" / "simulation.yaml"
    assert location.source_workspace_required is False


def test_missing_profile_under_non_source_explicit_root_requires_workspace(tmp_path):
    explicit_root = tmp_path / "runtime-data"
    explicit_root.mkdir()

    location = resolve_simulation_profile_location(
        "config/simulation.yaml",
        explicit_project_root=explicit_root,
    )

    assert location.path == explicit_root / "config" / "simulation.yaml"
    assert location.source_workspace_required is True


def test_missing_profile_under_source_explicit_root_remains_config_error(tmp_path):
    explicit_root = tmp_path / "source"
    (explicit_root / "yolov8").mkdir(parents=True)
    (explicit_root / "tests").mkdir()

    location = resolve_simulation_profile_location(
        "config/simulation.yaml",
        explicit_project_root=explicit_root,
    )

    assert location.path == explicit_root / "config" / "simulation.yaml"
    assert location.source_workspace_required is False


def test_profile_resolution_uses_package_source_root_when_cwd_has_no_profile(tmp_path):
    current_root = tmp_path / "runtime"
    package_root = tmp_path / "source"
    current_root.mkdir()
    (package_root / "config").mkdir(parents=True)
    profile = package_root / "config" / "simulation.yaml"
    profile.write_text("profile: test", encoding="utf-8")

    location = resolve_simulation_profile_location(
        Path("config/simulation.yaml"),
        current_directory=current_root,
        package_project_root=package_root,
    )

    assert location.path == profile
    assert location.source_workspace_required is False


def test_profile_resolution_marks_installed_runtime_without_source_assets(tmp_path):
    runtime = tmp_path / "runtime"
    site_packages = tmp_path / "site-packages"
    runtime.mkdir()
    site_packages.mkdir()

    location = resolve_simulation_profile_location(
        "config/simulation.yaml",
        current_directory=runtime,
        package_project_root=site_packages,
    )

    assert location.path == runtime / "config" / "simulation.yaml"
    assert location.source_workspace_required is True


def test_missing_absolute_profile_is_configuration_error_not_source_boundary(tmp_path):
    profile = tmp_path / "missing.yaml"

    location = resolve_simulation_profile_location(profile)

    assert location.path == profile
    assert location.source_workspace_required is False
