import hashlib

import pytest

from yolov8.utils.common.hashing import (
    create_hasher,
    hash_file,
    hash_text,
    infer_digest_algorithm,
)


def test_secure_hasher_rejects_weak_algorithms():
    with pytest.raises(ValueError, match="弱哈希算法"):
        create_hasher("md5")


def test_legacy_hashing_requires_explicit_nonsecurity_mode():
    expected = hashlib.md5(b"legacy", usedforsecurity=False).hexdigest()

    assert hash_text("legacy", "md5", used_for_security=False) == expected


def test_hash_file_streams_sha256_by_default(tmp_path):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"verified artifact")

    assert hash_file(target) == hashlib.sha256(target.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("length", "algorithm"),
    [(32, "md5"), (40, "sha1"), (64, "sha256"), (96, "sha384"), (128, "sha512")],
)
def test_infer_digest_algorithm(length, algorithm):
    assert infer_digest_algorithm("a" * length) == algorithm


@pytest.mark.parametrize("digest", ["", "not-hex", "a" * 48])
def test_infer_digest_algorithm_rejects_malformed_values(digest):
    with pytest.raises(ValueError):
        infer_digest_algorithm(digest)
