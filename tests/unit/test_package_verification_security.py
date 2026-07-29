from pathlib import Path
import shutil
import stat
import zipfile

import pytest

from yolov8.deployment import package_verification
from yolov8.deployment.package_verification import (
    _verification_package_root,
    run_package_verification,
    verification_checks,
)
from yolov8.deployment.package_verification_config import (
    PackageVerificationConfig,
    resolve_package_verification_config,
)


def _config(**verification):
    return {
        "deployment": {
            "verify_process_timeout_sec": 5.0,
            "verify_terminate_timeout_sec": 0.5,
            "verification": {
                "max_archive_entries": 100,
                "max_archive_uncompressed_bytes": 1024 * 1024,
                **verification,
            },
        }
    }


def _package(tmp_path: Path, source: str) -> Path:
    root = tmp_path / "package"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "verify_deployment.py").write_text(source, encoding="utf-8")
    return root


def _zip_only(package: Path) -> Path:
    archive = Path(
        shutil.make_archive(
            str(package),
            "zip",
            package.parent,
            package.name,
        )
    )
    shutil.rmtree(package)
    return archive


def test_verification_config_supports_nested_values_and_rejects_nonfinite():
    assert resolve_package_verification_config(_config()) == PackageVerificationConfig(
        process_timeout_sec=5.0,
        terminate_timeout_sec=0.5,
        max_archive_entries=100,
        max_archive_uncompressed_bytes=1024 * 1024,
    )
    bad = _config()
    bad["deployment"]["verify_process_timeout_sec"] = float("inf")
    with pytest.raises(ValueError, match="positive finite"):
        resolve_package_verification_config(bad)


def test_zip_package_is_verified_without_an_expanded_directory(tmp_path):
    archive = _zip_only(_package(tmp_path, "print('[OK] zip package')\n"))

    result = run_package_verification(str(archive), _config())

    assert result["status"] == "success"
    assert result["exit_code"] == 0
    assert result["package_root"] == str(archive)
    assert "!/scripts/verify_deployment.py" in result["script"]


def test_zip_with_direct_package_root_is_supported(tmp_path):
    archive = tmp_path / "direct.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("scripts/", "")
        output.writestr(
            "scripts/verify_deployment.py",
            "print('[OK] direct root')\n",
        )

    result = run_package_verification(str(archive), _config())

    assert result["status"] == "success"
    assert "[OK] direct root" in result["output"]


def test_archive_root_must_be_unique_and_contain_verifier(tmp_path):
    missing = tmp_path / "missing-root.zip"
    with zipfile.ZipFile(missing, "w") as output:
        output.writestr("package/model.pt", "model")
    missing_result = run_package_verification(str(missing), _config())
    assert missing_result["status"] == "failed"
    assert "exactly one package root" in missing_result["output"]

    ambiguous = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(ambiguous, "w") as output:
        output.writestr("one/scripts/verify_deployment.py", "print('one')")
        output.writestr("two/scripts/verify_deployment.py", "print('two')")
    ambiguous_result = run_package_verification(str(ambiguous), _config())
    assert ambiguous_result["status"] == "failed"
    assert "exactly one package root" in ambiguous_result["output"]


def test_verification_reports_missing_script_and_expanded_zip_root(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    missing = run_package_verification(str(package), _config())
    assert missing["status"] == "failed"
    assert "unavailable or unsafe" in missing["summary"]

    archive = tmp_path / "expanded.zip"
    archive.write_bytes(b"not-used")
    expanded = archive.with_suffix("")
    expanded.mkdir()
    assert _verification_package_root(expanded) == expanded
    assert _verification_package_root(archive) == expanded
    plain = tmp_path / "artifact.bin"
    plain.write_bytes(b"x")
    assert _verification_package_root(plain) == plain


@pytest.mark.parametrize(
    "member_name",
    ["../escape.py", "/absolute.py", r"..\\escape.py", "C:/escape.py"],
)
def test_zip_verification_rejects_unsafe_member_paths(tmp_path, member_name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr(member_name, "bad")

    result = run_package_verification(str(archive), _config())

    assert result["status"] == "failed"
    assert "Unsafe archive entry path" in result["output"]
    assert not (tmp_path / "escape.py").exists()


def test_zip_verification_rejects_symlinks_and_case_collisions(tmp_path):
    symlink_archive = tmp_path / "symlink.zip"
    symlink = zipfile.ZipInfo("package/scripts/verify_deployment.py")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(symlink_archive, "w") as output:
        output.writestr(symlink, "../../outside.py")
    symlink_result = run_package_verification(str(symlink_archive), _config())
    assert symlink_result["status"] == "failed"
    assert "Special archive entry" in symlink_result["output"]

    collision_archive = tmp_path / "collision.zip"
    with zipfile.ZipFile(collision_archive, "w") as output:
        output.writestr("package/scripts/verify_deployment.py", "print('a')")
        output.writestr("PACKAGE/SCRIPTS/VERIFY_DEPLOYMENT.PY", "print('b')")
    collision_result = run_package_verification(str(collision_archive), _config())
    assert collision_result["status"] == "failed"
    assert "Duplicate archive entry" in collision_result["output"]


def test_zip_verification_enforces_entry_and_uncompressed_size_limits(tmp_path):
    archive = tmp_path / "large.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("package/scripts/verify_deployment.py", "print('ok')")
        output.writestr("package/model.bin", b"x" * 32)

    too_many = run_package_verification(
        str(archive),
        _config(max_archive_entries=1),
    )
    too_large = run_package_verification(
        str(archive),
        _config(max_archive_uncompressed_bytes=8),
    )

    assert "too many entries" in too_many["output"]
    assert "too large after extraction" in too_large["output"]


def test_verification_reports_spawn_failure_and_error_output(
    monkeypatch,
    tmp_path,
):
    package = _package(tmp_path, "print('[OK] unused')\n")
    monkeypatch.setattr(
        package_verification.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("spawn denied")
        ),
    )
    spawn_failure = run_package_verification(str(package), _config())
    assert spawn_failure["status"] == "failed"
    assert "spawn denied" in spawn_failure["summary"]

    monkeypatch.undo()
    (package / "scripts" / "verify_deployment.py").write_text(
        "print('[ERROR] logical failure')\n",
        encoding="utf-8",
    )
    logical_failure = run_package_verification(str(package), _config())
    assert logical_failure["status"] == "failed"
    assert logical_failure["exit_code"] == 0
    assert logical_failure["summary"] == "[ERROR] logical failure"


def test_verification_returns_structured_failure_for_bad_config(tmp_path):
    package = _package(tmp_path, "print('[OK] unused')\n")
    config = _config()
    config["deployment"]["verify_process_timeout_sec"] = float("nan")

    result = run_package_verification(str(package), config)

    assert result["status"] == "failed"
    assert result["exit_code"] is None
    assert "positive finite" in result["output"]


def test_verification_output_classification_covers_all_levels():
    checks = verification_checks(
        "\n[OK] ready\n[WARN] caution\n[ERROR] failed\n"
        "Install with: pip install runtime\nplain info\n"
    )

    assert [item["level"] for item in checks] == [
        "ok",
        "warn",
        "error",
        "fix",
        "info",
    ]
