from __future__ import annotations

import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from yolov8.deployment import model_encryption as module
from yolov8.deployment.model_encryption import (
    ModelEncryption,
    ModelEncryptionError,
    load_encrypted_model,
)
from yolov8.deployment.model_encryption_config import (
    load_model_encryption_config,
)


PASSPHRASE = "correct-horse-battery-staple"


def _config(**overrides):
    values = {
        "minimum_passphrase_bytes": 16,
        "max_model_bytes": 1024 * 1024,
        "temporary_plaintext_directory": "",
    }
    values.update(overrides)
    return {"model_encryption": values}


def test_real_encryption_round_trip_and_authenticated_header(tmp_path) -> None:
    source = tmp_path / "model.pt"
    encrypted = tmp_path / "model.pt.enc"
    restored = tmp_path / "restored.pt"
    plaintext = b"real-model-payload" * 128
    source.write_bytes(plaintext)

    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())
    assert encryptor.encrypt_file(source, encrypted) == encrypted
    data = encrypted.read_bytes()

    assert data[:4] == module._MAGIC
    assert data[4:5] == module._VERSION
    salt_offset = 5 + module._NONCE_LEN + module._TAG_LEN
    assert struct.unpack(">I", data[salt_offset : salt_offset + 4])[0] == 32
    assert encryptor.decrypt_file(encrypted, restored) == restored
    assert restored.read_bytes() == plaintext


def test_wrong_password_and_tampering_are_rejected(tmp_path) -> None:
    source = tmp_path / "model.onnx"
    encrypted = tmp_path / "model.onnx.enc"
    source.write_bytes(b"authenticated-model")
    ModelEncryption(PASSPHRASE, cfg=_config()).encrypt_file(source, encrypted)

    with pytest.raises(ModelEncryptionError, match="认证失败"):
        ModelEncryption("another-long-passphrase", cfg=_config()).decrypt_file(
            encrypted, tmp_path / "wrong.onnx"
        )

    tampered = bytearray(encrypted.read_bytes())
    tampered[-1] ^= 1
    encrypted.write_bytes(tampered)
    with pytest.raises(ModelEncryptionError, match="认证失败"):
        ModelEncryption(PASSPHRASE, cfg=_config()).decrypt_file(
            encrypted, tmp_path / "tampered.onnx"
        )


def test_same_path_is_rejected_without_destroying_input(tmp_path) -> None:
    source = tmp_path / "model.pt"
    plaintext = b"keep-this-plaintext"
    source.write_bytes(plaintext)
    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())

    with pytest.raises(ValueError, match="同一路径"):
        encryptor.encrypt_file(source, source)
    assert source.read_bytes() == plaintext

    encrypted = tmp_path / "model.pt.enc"
    encryptor.encrypt_file(source, encrypted)
    ciphertext = encrypted.read_bytes()
    with pytest.raises(ValueError, match="同一路径"):
        encryptor.decrypt_file(encrypted, encrypted)
    assert encrypted.read_bytes() == ciphertext


def test_plaintext_source_must_be_nonempty_regular_file(tmp_path) -> None:
    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())

    with pytest.raises(FileNotFoundError):
        encryptor.encrypt_file(tmp_path / "missing.pt", tmp_path / "out.enc")

    empty = tmp_path / "empty.pt"
    empty.touch()
    with pytest.raises(ValueError, match="不能为空"):
        encryptor.encrypt_file(empty, tmp_path / "empty.enc")

    directory = tmp_path / "directory.pt"
    directory.mkdir()
    with pytest.raises(ValueError, match="常规文件"):
        encryptor.encrypt_file(directory, tmp_path / "directory.enc")


def test_plaintext_and_encrypted_size_limits_are_enforced(tmp_path) -> None:
    source = tmp_path / "large.pt"
    source.write_bytes(b"1234")
    encryptor = ModelEncryption(PASSPHRASE, cfg=_config(max_model_bytes=3))
    with pytest.raises(ValueError, match="超过配置上限"):
        encryptor.encrypt_file(source, tmp_path / "large.enc")

    oversized = tmp_path / "oversized.enc"
    maximum = 3 + module._HDR_FIXED + module._SALT_LEN
    oversized.write_bytes(b"x" * (maximum + 1))
    with pytest.raises(ValueError, match="超过配置上限"):
        encryptor.decrypt_file(oversized, tmp_path / "restored.pt")


def test_symlink_inputs_are_rejected_when_supported(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    link = tmp_path / "model-link.pt"
    try:
        os.symlink(source, link)
    except OSError:
        link.write_bytes(source.read_bytes())
        path_type = type(link)
        original_is_symlink = path_type.is_symlink
        monkeypatch.setattr(
            path_type,
            "is_symlink",
            lambda path: path == link or original_is_symlink(path),
        )

    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())
    with pytest.raises(ValueError, match="符号链接"):
        encryptor.encrypt_file(link, tmp_path / "out.enc")


def test_atomic_replace_failure_preserves_existing_destination(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "model.pt"
    destination = tmp_path / "model.pt.enc"
    source.write_bytes(b"new-model")
    destination.write_bytes(b"existing-encrypted-model")
    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())

    def fail_replace(_source, _destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replace failure"):
        encryptor.encrypt_file(source, destination)

    assert destination.read_bytes() == b"existing-encrypted-model"
    assert list(tmp_path.glob(".model.pt.enc.staging-*")) == []


@pytest.mark.parametrize("passphrase", [None, 123, bytearray(b"x" * 16)])
def test_passphrase_type_is_strict(passphrase) -> None:
    with pytest.raises(TypeError, match="str or bytes"):
        ModelEncryption(passphrase, cfg=_config())


def test_passphrase_minimum_and_bind_machine_type_are_strict() -> None:
    with pytest.raises(ValueError, match="at least 16"):
        ModelEncryption("too-short", cfg=_config())
    with pytest.raises(TypeError, match="boolean"):
        ModelEncryption(PASSPHRASE, bind_machine="false", cfg=_config())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("minimum_passphrase_bytes", True),
        ("minimum_passphrase_bytes", 7),
        ("minimum_passphrase_bytes", 16.5),
        ("max_model_bytes", 0),
        ("max_model_bytes", float("nan")),
        ("max_model_bytes", "not-a-number"),
    ],
)
def test_model_encryption_numeric_config_is_strict(key, value) -> None:
    with pytest.raises(ValueError):
        load_model_encryption_config(_config(**{key: value}))


def test_model_encryption_directory_config_is_strict() -> None:
    with pytest.raises(ValueError, match="path string"):
        load_model_encryption_config(_config(temporary_plaintext_directory=False))


def test_machine_binding_changes_the_derived_key(tmp_path, monkeypatch) -> None:
    source = tmp_path / "model.pt"
    encrypted = tmp_path / "model.pt.enc"
    source.write_bytes(b"machine-bound-model")

    monkeypatch.setattr(
        ModelEncryption,
        "get_machine_fingerprint",
        staticmethod(lambda: "machine-a"),
    )
    ModelEncryption(PASSPHRASE, bind_machine=True, cfg=_config()).encrypt_file(
        source, encrypted
    )

    monkeypatch.setattr(
        ModelEncryption,
        "get_machine_fingerprint",
        staticmethod(lambda: "machine-b"),
    )
    with pytest.raises(ModelEncryptionError, match="认证失败"):
        ModelEncryption(PASSPHRASE, bind_machine=True, cfg=_config()).decrypt_file(
            encrypted, tmp_path / "restored.pt"
        )


def test_ultralytics_temporary_plaintext_is_deleted_after_success(
    tmp_path, monkeypatch
) -> None:
    import yolov8.core.unified_yolo as unified_yolo
    import yolov8.utils.security as security

    temporary_directory = tmp_path / "private-temp"
    encryptor = ModelEncryption(
        PASSPHRASE,
        cfg=_config(temporary_plaintext_directory=str(temporary_directory)),
    )
    monkeypatch.setattr(encryptor, "_decrypt_to_bytes", lambda _path: b"model")
    monkeypatch.setattr(security, "require_trusted_model_path", lambda _path: None)
    observed_paths = []

    def fake_load_model(path, *, task, verbose):
        candidate = Path(path)
        assert candidate.exists()
        assert candidate.read_bytes() == b"model"
        assert task == "detect"
        assert verbose is False
        observed_paths.append(candidate)
        return object()

    monkeypatch.setattr(unified_yolo, "load_model", fake_load_model)
    assert encryptor.load_ultralytics_model(tmp_path / "trusted.enc") is not None
    assert len(observed_paths) == 1
    assert not observed_paths[0].exists()
    assert list(temporary_directory.iterdir()) == []


def test_ultralytics_temporary_plaintext_is_deleted_after_failure(
    tmp_path, monkeypatch
) -> None:
    import yolov8.core.unified_yolo as unified_yolo
    import yolov8.utils.security as security

    temporary_directory = tmp_path / "private-temp"
    encryptor = ModelEncryption(
        PASSPHRASE,
        cfg=_config(temporary_plaintext_directory=str(temporary_directory)),
    )
    monkeypatch.setattr(encryptor, "_decrypt_to_bytes", lambda _path: b"model")
    monkeypatch.setattr(security, "require_trusted_model_path", lambda _path: None)
    observed_paths = []

    def fail_load_model(path, **_kwargs):
        observed_paths.append(Path(path))
        raise RuntimeError("injected load failure")

    monkeypatch.setattr(unified_yolo, "load_model", fail_load_model)
    with pytest.raises(RuntimeError, match="injected load failure"):
        encryptor.load_ultralytics_model(tmp_path / "trusted.enc")
    assert len(observed_paths) == 1
    assert not observed_paths[0].exists()
    assert list(temporary_directory.iterdir()) == []


def test_torch_loader_uses_memory_buffer_and_trusted_path_guard(
    tmp_path, monkeypatch
) -> None:
    import torch
    import yolov8.utils.security as security

    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())
    monkeypatch.setattr(encryptor, "_decrypt_to_bytes", lambda _path: b"torch-model")
    guarded = []
    monkeypatch.setattr(
        security,
        "require_trusted_model_path",
        lambda path: guarded.append(Path(path)),
    )

    def fake_torch_load(stream, *, map_location, weights_only):
        assert stream.read() == b"torch-model"
        assert map_location == "cpu"
        assert weights_only is False
        return "loaded"

    monkeypatch.setattr(torch, "load", fake_torch_load)
    encrypted = tmp_path / "model.pt.enc"
    assert encryptor.load_torch_model(encrypted) == "loaded"
    assert guarded == [encrypted]


def test_onnx_loader_preserves_explicit_empty_provider_list(
    tmp_path, monkeypatch
) -> None:
    calls = []

    def fake_session(payload, *, providers):
        calls.append((payload, providers))
        return "session"

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(InferenceSession=fake_session),
    )
    encryptor = ModelEncryption(PASSPHRASE, cfg=_config())
    monkeypatch.setattr(encryptor, "_decrypt_to_bytes", lambda _path: b"onnx-model")
    assert (
        encryptor.load_onnx_session(tmp_path / "model.enc", providers=[]) == "session"
    )
    assert calls == [(b"onnx-model", [])]


def test_load_encrypted_model_dispatch_is_strict(monkeypatch) -> None:
    monkeypatch.setattr(
        ModelEncryption,
        "load_torch_model",
        lambda self, path, **kwargs: ("torch", path, kwargs),
    )
    monkeypatch.setattr(
        ModelEncryption,
        "load_onnx_session",
        lambda self, path, **kwargs: ("onnx", path, kwargs),
    )
    monkeypatch.setattr(
        ModelEncryption,
        "load_ultralytics_model",
        lambda self, path, **kwargs: ("ultralytics", path, kwargs),
    )

    assert load_encrypted_model("a.enc", PASSPHRASE, backend=" TORCH ")[0] == "torch"
    assert load_encrypted_model("a.enc", PASSPHRASE, backend="onnx")[0] == "onnx"
    assert (
        load_encrypted_model("a.enc", PASSPHRASE, backend="ultralytics")[0]
        == "ultralytics"
    )
    with pytest.raises(ValueError, match="backend must be one of"):
        load_encrypted_model("a.enc", PASSPHRASE, backend="unknown")


def test_all_shipped_configs_define_the_same_encryption_limits() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "minimum_passphrase_bytes": 16,
        "max_model_bytes": 2_147_483_648,
        "temporary_plaintext_directory": "",
    }
    for relative in (
        "config.example.yaml",
        "config.yaml",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ):
        payload = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        section = payload["model_encryption"]
        assert {key: section[key] for key in expected} == expected


def test_ui_and_module_describe_ultralytics_tempfile_behavior_honestly() -> None:
    root = Path(__file__).resolve().parents[2]
    runtime_source = (root / "yolov8/deployment/model_encryption.py").read_text(
        encoding="utf-8"
    )
    ui_source = (
        root / "yolov8/gui/widgets/industrial_safety_model_encryption_tab.py"
    ).read_text(encoding="utf-8")

    assert "全生命周期明文不落盘" not in runtime_source
    assert "Ultralytics 兼容后端使用权限受限的临时明文文件" in runtime_source
    assert "兼容性临时明文已清理" in ui_source
