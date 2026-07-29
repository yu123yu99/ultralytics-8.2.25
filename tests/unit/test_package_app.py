from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

import package_app


def _write_config(project_root: Path) -> Path:
    config_path = project_root / "packaging.yaml"
    payload = {
        "default_profile": "core",
        "entry_point": "entry.py",
        "runtime_config": "config.yaml",
        "styles_source": "styles",
        "output_root": "dist/gui",
        "work_root": "build/pyinstaller",
        "profiles": {
            "core": {
                "application_name": "Demo_Core",
                "excludes": ["pytest", "torch.testing"],
                "collect_binaries": ["nvidia.cudnn"],
                "runtime_overrides": {
                    "prediction": {
                        "backend": "torch",
                    }
                },
            }
        },
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def test_packaging_settings_and_command_are_profile_scoped(tmp_path: Path) -> None:
    for relative in ("entry.py", "config.yaml"):
        (tmp_path / relative).touch()
    (tmp_path / "styles").mkdir()
    settings = package_app.load_packaging_settings(
        _write_config(tmp_path),
        project_root=tmp_path,
    )

    command = package_app.build_pyinstaller_command(
        settings,
        ["demo.hidden"],
    )

    assert settings.app_output_dir == tmp_path / "dist" / "gui" / "core" / "Demo_Core"
    assert f"--distpath={tmp_path / 'dist' / 'gui' / 'core'}" in command
    assert f"--workpath={tmp_path / 'build' / 'pyinstaller' / 'core' / 'work'}" in command
    assert "--exclude-module=torch.testing" in command
    assert "--collect-binaries=nvidia.cudnn" in command
    assert "--hidden-import=demo.hidden" in command
    assert command[0] == sys.executable


def test_profile_cleanup_preserves_unrelated_release_artifacts(tmp_path: Path) -> None:
    settings = package_app.load_packaging_settings(
        _write_config(tmp_path),
        project_root=tmp_path,
    )
    release_file = tmp_path / "dist" / "release-1.0.0" / "package.whl"
    release_file.parent.mkdir(parents=True)
    release_file.touch()
    settings.app_output_dir.mkdir(parents=True)
    settings.work_profile_dir.mkdir(parents=True)

    package_app.clean_previous_profile(settings)

    assert release_file.is_file()
    assert not settings.app_output_dir.exists()
    assert not settings.work_profile_dir.exists()


def test_runtime_overrides_are_applied_only_to_packaged_config(tmp_path: Path) -> None:
    (tmp_path / "entry.py").touch()
    (tmp_path / "styles").mkdir()
    source_config = {
        "prediction": {
            "backend": "tensorrt",
            "tensorrt": {"enabled": True, "precision": "fp16"},
        }
    }
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(source_config),
        encoding="utf-8",
    )
    settings = package_app.load_packaging_settings(
        _write_config(tmp_path),
        project_root=tmp_path,
    )
    settings.app_output_dir.mkdir(parents=True)

    destination_config, _styles = package_app._copy_runtime_files(settings)

    packaged = yaml.safe_load(destination_config.read_text(encoding="utf-8"))
    original = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert packaged["prediction"]["backend"] == "torch"
    assert packaged["prediction"]["tensorrt"]["enabled"] is True
    assert original == source_config


def test_safe_remove_tree_rejects_root_and_escape(tmp_path: Path) -> None:
    allowed_root = tmp_path / "dist" / "gui"
    allowed_root.mkdir(parents=True)

    with pytest.raises(ValueError, match="unsafe path"):
        package_app.safe_remove_tree(allowed_root, allowed_root=allowed_root)
    with pytest.raises(ValueError, match="unsafe path"):
        package_app.safe_remove_tree(tmp_path / "dist", allowed_root=allowed_root)


def test_packaging_settings_reject_unknown_profile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown packaging profile"):
        package_app.load_packaging_settings(
            _write_config(tmp_path),
            profile_name="missing",
            project_root=tmp_path,
        )


def test_real_profiles_keep_torch_top_level_import_contract() -> None:
    config_path = Path(package_app.__file__).resolve().parent / "config" / "packaging.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    for profile_name, profile in payload["profiles"].items():
        assert "torch.testing" not in profile["excludes"], profile_name
