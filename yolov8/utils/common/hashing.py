"""Centralized cryptographic and compatibility hashing helpers."""

from __future__ import annotations

import hashlib
import string
from pathlib import Path
from typing import BinaryIO

DEFAULT_SECURE_HASH = "sha256"
SECURE_HASH_ALGORITHMS = frozenset(
    {
        "blake2b",
        "blake2s",
        "sha256",
        "sha384",
        "sha3_256",
        "sha3_384",
        "sha3_512",
        "sha512",
    }
)
_DIGEST_LENGTH_ALGORITHMS = {
    32: "md5",
    40: "sha1",
    64: "sha256",
    96: "sha384",
    128: "sha512",
}


def create_hasher(
    algorithm: str = DEFAULT_SECURE_HASH,
    *,
    used_for_security: bool = True,
):
    """Create a hasher and reject weak algorithms on security-sensitive paths."""
    normalized = str(algorithm or "").strip().lower()
    if used_for_security and normalized not in SECURE_HASH_ALGORITHMS:
        raise ValueError(f"不允许将弱哈希算法用于安全校验: {normalized or '<empty>'}")
    try:
        return hashlib.new(normalized, usedforsecurity=used_for_security)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"不支持的哈希算法: {normalized or '<empty>'}") from exc


def update_hasher_from_stream(
    hasher,
    stream: BinaryIO,
    *,
    chunk_size: int = 1024 * 1024,
) -> None:
    """Update a hasher from a binary stream without loading the whole file."""
    for chunk in iter(lambda: stream.read(chunk_size), b""):
        hasher.update(chunk)


def hash_file(
    path: str | Path,
    algorithm: str = DEFAULT_SECURE_HASH,
    *,
    used_for_security: bool = True,
) -> str:
    """Return a streaming digest for one file."""
    hasher = create_hasher(algorithm, used_for_security=used_for_security)
    with Path(path).open("rb") as stream:
        update_hasher_from_stream(hasher, stream)
    return hasher.hexdigest()


def hash_text(
    value: str,
    algorithm: str = DEFAULT_SECURE_HASH,
    *,
    used_for_security: bool = True,
) -> str:
    """Return a UTF-8 text digest."""
    hasher = create_hasher(algorithm, used_for_security=used_for_security)
    hasher.update(value.encode("utf-8", errors="ignore"))
    return hasher.hexdigest()


def infer_digest_algorithm(digest: str) -> str:
    """Infer a common checksum algorithm from a validated hexadecimal digest."""
    normalized = str(digest or "").strip().lower()
    if not normalized or any(char not in string.hexdigits for char in normalized):
        raise ValueError("校验和必须是十六进制字符串")
    try:
        return _DIGEST_LENGTH_ALGORITHMS[len(normalized)]
    except KeyError as exc:
        raise ValueError(f"无法根据长度识别校验和算法: {len(normalized)}") from exc


__all__ = [
    "DEFAULT_SECURE_HASH",
    "SECURE_HASH_ALGORITHMS",
    "create_hasher",
    "hash_file",
    "hash_text",
    "infer_digest_algorithm",
    "update_hasher_from_stream",
]
