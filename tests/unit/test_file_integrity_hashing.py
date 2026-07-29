import hashlib

from yolov8.utils.common.file import calculate_file_hash, validate_file_integrity


def test_calculate_file_hash_defaults_to_sha256(tmp_path):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"artifact")

    digest = calculate_file_hash(target)

    assert digest == hashlib.sha256(b"artifact").hexdigest()


def test_validate_file_integrity_accepts_sha256_checksum(tmp_path):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"artifact")

    valid, message = validate_file_integrity(
        target, checksum=hashlib.sha256(b"artifact").hexdigest()
    )

    assert valid is True
    assert message == ""


def test_validate_file_integrity_keeps_legacy_md5_compatibility(tmp_path):
    target = tmp_path / "legacy.bin"
    target.write_bytes(b"legacy")
    checksum = hashlib.md5(b"legacy", usedforsecurity=False).hexdigest()

    valid, message = validate_file_integrity(target, checksum=checksum)

    assert valid is True
    assert message == ""


def test_validate_file_integrity_rejects_malformed_checksum(tmp_path):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"artifact")

    valid, message = validate_file_integrity(target, checksum="a" * 48)

    assert valid is False
    assert "校验和格式无效" in message
