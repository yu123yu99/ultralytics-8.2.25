from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


def test_safe_torch_load_blocks_substring_trusted_directory_bypass(monkeypatch):
    from yolov8.utils.security import safe_torch_load

    monkeypatch.delenv("YOLO_TRUSTED_MODEL_DIRS", raising=False)
    with tempfile.TemporaryDirectory(prefix="codex_weights_bypass_") as tmp_dir:
        model_path = Path(tmp_dir) / "model.pt"
        model_path.write_bytes(b"not a torch checkpoint")

        with pytest.raises(PermissionError):
            safe_torch_load(str(model_path), weights_only=False)


def test_safe_torch_load_allows_configured_trusted_directory(monkeypatch, tmp_path):
    import torch

    from yolov8.utils.security import safe_torch_load

    model_path = tmp_path / "trusted.pt"
    model_path.write_bytes(b"placeholder")
    monkeypatch.setenv("YOLO_TRUSTED_MODEL_DIRS", str(tmp_path))

    calls = {}

    def fake_load(filepath, *, map_location, weights_only):
        calls["filepath"] = filepath
        calls["map_location"] = map_location
        calls["weights_only"] = weights_only
        return {"ok": True}

    monkeypatch.setattr(torch, "load", fake_load)

    assert safe_torch_load(str(model_path), map_location="cpu", weights_only=False) == {"ok": True}
    assert calls == {
        "filepath": str(model_path),
        "map_location": "cpu",
        "weights_only": False,
    }


def test_model_encryption_blocks_untrusted_decrypted_torch_load(monkeypatch):
    from yolov8.deployment.model_encryption import ModelEncryption

    enc = ModelEncryption.__new__(ModelEncryption)
    decrypt_called = False

    def fake_decrypt(_self, _path):
        nonlocal decrypt_called
        decrypt_called = True
        return b""

    monkeypatch.setattr(ModelEncryption, "_decrypt_to_bytes", fake_decrypt)

    with tempfile.TemporaryDirectory(prefix="codex_weights_encrypted_") as tmp_dir:
        enc_path = Path(tmp_dir) / "model.pt.enc"
        enc_path.write_bytes(b"encrypted")

        with pytest.raises(PermissionError):
            enc.load_torch_model(str(enc_path))

    assert decrypt_called is False
