from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest


def test_model_encryption_rejects_truncated_headers_before_crypto_import(tmp_path) -> None:
    from yolov8.deployment import model_encryption as module

    enc = object.__new__(module.ModelEncryption)
    truncated = tmp_path / "truncated.pt.enc"
    truncated.write_bytes(b"YVMC")

    with pytest.raises(module.ModelEncryptionError, match="header is truncated"):
        module.ModelEncryption._decrypt_to_bytes(enc, truncated)

    missing_salt = tmp_path / "missing_salt.pt.enc"
    missing_salt.write_bytes(
        module._MAGIC
        + module._VERSION
        + b"n" * module._NONCE_LEN
        + b"t" * module._TAG_LEN
        + struct.pack(">I", module._SALT_LEN)
    )
    with pytest.raises(module.ModelEncryptionError, match="salt section"):
        module.ModelEncryption._decrypt_to_bytes(enc, missing_salt)

    empty_ciphertext = tmp_path / "empty_ciphertext.pt.enc"
    empty_ciphertext.write_bytes(
        module._MAGIC
        + module._VERSION
        + b"n" * module._NONCE_LEN
        + b"t" * module._TAG_LEN
        + struct.pack(">I", module._SALT_LEN)
        + b"s" * module._SALT_LEN
    )
    with pytest.raises(module.ModelEncryptionError, match="ciphertext is empty"):
        module.ModelEncryption._decrypt_to_bytes(enc, empty_ciphertext)


def test_semantic_search_handles_missing_directory_and_non_positive_top_k(tmp_path) -> None:
    from yolov8.vlm.semantic_search_engine import IndexEntry, SemanticSearchEngine

    engine = SemanticSearchEngine(index_dir=str(tmp_path / "index"))
    assert engine.rebuild_index_from_dir(str(tmp_path / "missing")) == 0

    engine._meta = {
        0: IndexEntry(0, "frame-0", "person near forklift", source_path="frame-0.jpg")
    }
    engine._encode_text = lambda _text: (_ for _ in ()).throw(AssertionError("encode should not run"))
    engine._encode_image = lambda **_kwargs: (_ for _ in ()).throw(AssertionError("encode should not run"))

    assert engine.search_by_query("person", top_k=0) == []
    assert engine.search_by_image(image_path="frame.jpg", top_k=-1) == []


def test_dataset_augmenter_rejects_negative_augmentation_count() -> None:
    from yolov8.data.dataset_augmenter import DatasetAugmenter

    logger = SimpleNamespace(info=lambda *_args, **_kwargs: None)
    augmenter = object.__new__(DatasetAugmenter)
    augmenter.logger = logger

    with pytest.raises(ValueError, match="non-negative"):
        DatasetAugmenter.augment_dataset(augmenter, num_augmentations_per_image=-1)
