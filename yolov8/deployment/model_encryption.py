#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/deployment/model_encryption.py — 模型资产加密与内存防盗加载

职责：
  - 使用 AES-256-GCM 对 .pt / .onnx 模型文件进行对称加密，输出 .enc 文件
  - 部署包下发时只携带 .enc 密文，密钥通过安全信道（环境变量/密钥服务器）下发
  - PyTorch / ONNX Runtime 后端在 RAM 内解密并直接从字节流加载
  - Ultralytics 兼容后端使用权限受限的临时明文文件，并在加载结束后立即删除
  - 可选：基于机器硬件指纹绑定（MAC + CPU-ID），防止密钥在其他机器上复用

加密方案：
  AES-256-GCM（AEAD 认证加密）
    - 128-bit 随机 Nonce（每次加密独立生成）
    - 16-byte GCM Auth Tag（防篡改）
  密钥派生：PBKDF2-HMAC-SHA256（100,000 次迭代）

磁盘格式（.enc 文件）::

    [4B MAGIC][1B VERSION][16B NONCE][16B TAG][4B SALT_LEN][SALT][CIPHERTEXT]
     b'YVMC'     b'\x01'

使用示例::

    # 加密
    enc = ModelEncryption(passphrase="your-secret-key")
    enc.encrypt_file("best.pt", "best.pt.enc")

    # 解密并加载（PyTorch）
    model = enc.load_torch_model("best.pt.enc", map_location="cuda")

    # 解密并加载（ONNX Runtime）
    sess = enc.load_onnx_session("best.onnx.enc")

严禁引入任何 Qt/GUI 依赖。
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import subprocess
import struct
import tempfile
from pathlib import Path
from typing import Optional, Union
from uuid import uuid4

from yolov8.deployment.model_encryption_config import (
    load_model_encryption_config,
)

logger = logging.getLogger(__name__)

# 磁盘格式常量
_MAGIC = b"YVMC"  # YOLOv8 Model Cipher
_VERSION = b"\x01"
_SALT_LEN = 32  # PBKDF2 Salt 长度（字节）
_NONCE_LEN = 16  # AES-GCM Nonce 长度
_TAG_LEN = 16  # GCM Auth Tag 长度
_KEY_LEN = 32  # AES-256 密钥长度
_PBKDF2_ITER = 100_000

# Header 固定部分长度（不含 salt）
_HDR_FIXED = len(_MAGIC) + len(_VERSION) + _NONCE_LEN + _TAG_LEN + 4  # 4B salt_len


def _atomic_write_bytes(destination: Path, payload: bytes) -> None:
    """Replace a file atomically after flushing a private staging file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.staging-{uuid4().hex}")
    descriptor = os.open(
        staging,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, destination)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        staging.unlink(missing_ok=True)


def _same_path(first: Path, second: Path) -> bool:
    try:
        return first.expanduser().resolve() == second.expanduser().resolve()
    except OSError:
        return first.expanduser().absolute() == second.expanduser().absolute()


def _check_deps() -> bool:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa

        return True
    except ImportError:
        return False


_CRYPTO_AVAILABLE = _check_deps()
if not _CRYPTO_AVAILABLE:
    logger.warning(
        "[ModelEncryption] cryptography 库未安装，请执行: pip install cryptography\n"
        "模型加密功能将不可用。"
    )


class ModelEncryptionError(RuntimeError):
    """加密/解密操作失败。"""


class ModelEncryption:
    """
    模型资产加密器（线程安全，进程内无状态，可并发使用）。

    Args:
        passphrase:   密码短语（str 或 bytes）
        bind_machine: 是否将密钥绑定到当前机器硬件指纹（默认 False）
    """

    def __init__(
        self,
        passphrase: Union[str, bytes],
        bind_machine: bool = False,
        cfg=None,
    ) -> None:
        if not _CRYPTO_AVAILABLE:
            raise ModelEncryptionError(
                "cryptography 库未安装，请执行: pip install cryptography"
            )
        self._settings = load_model_encryption_config(cfg)
        if isinstance(passphrase, str):
            passphrase = passphrase.encode("utf-8")
        elif not isinstance(passphrase, bytes):
            raise TypeError("passphrase must be str or bytes")
        if len(passphrase) < self._settings.minimum_passphrase_bytes:
            raise ValueError(
                "passphrase must contain at least "
                f"{self._settings.minimum_passphrase_bytes} UTF-8 bytes"
            )
        if not isinstance(bind_machine, bool):
            raise TypeError("bind_machine must be a boolean")

        self._passphrase = passphrase
        self._bind_machine = bind_machine
        self._cfg = cfg
        logger.info(
            f"[ModelEncryption] 初始化完成 | "
            f"bind_machine={bind_machine} | "
            f"algo=AES-256-GCM | kdf=PBKDF2-SHA256({_PBKDF2_ITER})"
        )

    # ------------------------------------------------------------------
    # 公开 API：文件级加密/解密
    # ------------------------------------------------------------------

    def encrypt_file(self, src: Union[str, Path], dst: Union[str, Path]) -> Path:
        """
        加密模型文件到 .enc 文件。

        Args:
            src: 原始模型文件路径（.pt / .onnx）
            dst: 输出加密文件路径（建议后缀 .enc）

        Returns:
            输出文件 Path
        """
        src, dst = Path(src).expanduser(), Path(dst).expanduser()
        if _same_path(src, dst):
            raise ValueError("加密源文件和目标文件不能是同一路径")
        self._validate_plaintext_model(src)

        plaintext = src.read_bytes()
        if not plaintext:
            raise ValueError(f"模型文件不能为空: {src}")
        if len(plaintext) > self._settings.max_model_bytes:
            raise ValueError(
                f"模型文件超过配置上限 {self._settings.max_model_bytes} bytes: {src}"
            )
        ciphertext, nonce, tag, salt = self._encrypt_bytes(plaintext)
        payload = b"".join(
            (
                _MAGIC,
                _VERSION,
                nonce,
                tag,
                struct.pack(">I", len(salt)),
                salt,
                ciphertext,
            )
        )
        _atomic_write_bytes(dst, payload)

        src_mb = len(plaintext) / 1024 / 1024
        dst_mb = dst.stat().st_size / 1024 / 1024
        logger.info(
            f"[ModelEncryption] 加密完成: {src.name} ({src_mb:.1f} MB) "
            f"→ {dst.name} ({dst_mb:.1f} MB)"
        )
        return dst

    def decrypt_file(self, src: Union[str, Path], dst: Union[str, Path]) -> Path:
        """
        解密 .enc 文件到明文模型文件（用于调试/验证，生产环境建议用内存加载）。

        Args:
            src: 加密文件路径
            dst: 输出明文文件路径

        Returns:
            输出文件 Path
        """
        src_path = Path(src).expanduser()
        dst = Path(dst).expanduser()
        if _same_path(src_path, dst):
            raise ValueError("解密源文件和目标文件不能是同一路径")
        plaintext = self._decrypt_to_bytes(src_path)
        _atomic_write_bytes(dst, plaintext)
        logger.info(f"[ModelEncryption] 解密完成: {src_path.name} → {dst.name}")
        return dst

    # ------------------------------------------------------------------
    # 公开 API：内存流加载（核心防盗功能）
    # ------------------------------------------------------------------

    def load_torch_model(
        self,
        enc_path: Union[str, Path],
        map_location: str = "cpu",
    ):
        """
        从 .enc 加密文件直接在内存中加载 PyTorch 模型。
        明文字节全程只在 RAM 中，不写入磁盘。

        Args:
            enc_path:     加密文件路径
            map_location: torch.load 的 map_location 参数

        Returns:
            torch 加载结果（通常是 Ultralytics YOLO 模型字典或 Module）
        """
        try:
            import torch
        except ImportError as exc:
            raise ModelEncryptionError("PyTorch 未安装") from exc

        from yolov8.utils.security import require_trusted_model_path

        require_trusted_model_path(enc_path)
        logger.info(f"[ModelEncryption] 内存加载 PyTorch 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))
        buf = io.BytesIO(plaintext)
        buf.seek(0)
        result = torch.load(buf, map_location=map_location, weights_only=False)
        logger.info("[ModelEncryption] PyTorch 模型加载成功（内存，未落盘）")
        return result

    def load_ultralytics_model(
        self,
        enc_path: Union[str, Path],
        task: str = "detect",
    ):
        """
        从 .enc 加密文件加载 Ultralytics YOLO 模型。
        为兼容仅接受路径的 Ultralytics 加载器，会短暂创建权限受限的
        明文临时文件；无论加载成功还是失败都会立即删除。

        Args:
            enc_path: 加密文件路径
            task:     Ultralytics 任务类型

        Returns:
            yolov8.core.unified_yolo 封装的模型对象
        """
        try:
            from yolov8.core.unified_yolo import load_model
        except ImportError as exc:
            raise ModelEncryptionError("yolov8.core.unified_yolo 不可用") from exc

        from yolov8.utils.security import require_trusted_model_path

        require_trusted_model_path(enc_path)
        logger.info(f"[ModelEncryption] 内存加载 Ultralytics 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))

        temporary_directory = (
            Path(self._settings.temporary_plaintext_directory).expanduser()
            if self._settings.temporary_plaintext_directory
            else None
        )
        if temporary_directory is not None:
            if temporary_directory.is_symlink():
                raise ValueError(
                    "temporary_plaintext_directory 不能是符号链接: "
                    f"{temporary_directory}"
                )
            temporary_directory.mkdir(parents=True, exist_ok=True)
            if not temporary_directory.is_dir():
                raise ValueError(
                    f"temporary_plaintext_directory 不是目录: {temporary_directory}"
                )
        descriptor, temporary_name = tempfile.mkstemp(
            suffix=".pt",
            dir=temporary_directory,
        )
        temporary_path = Path(temporary_name)
        try:
            try:
                os.chmod(temporary_path, 0o600)
            except OSError:
                logger.debug(
                    "Unable to tighten temporary model permissions: %s",
                    temporary_path,
                    exc_info=True,
                )
            with os.fdopen(descriptor, "wb") as stream:
                descriptor = -1
                stream.write(plaintext)
                stream.flush()
                os.fsync(stream.fileno())
            model = load_model(str(temporary_path), task=task, verbose=False)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            temporary_path.unlink(missing_ok=True)

        logger.info(
            "[ModelEncryption] Ultralytics 模型加载成功（兼容性临时明文文件已删除）"
        )
        return model

    def load_onnx_session(
        self,
        enc_path: Union[str, Path],
        providers: Optional[list] = None,
    ):
        """
        从 .enc 加密文件直接在内存中创建 ONNX Runtime InferenceSession。

        Args:
            enc_path:  加密文件路径
            providers: ONNX Runtime providers（如 ['CUDAExecutionProvider']）

        Returns:
            onnxruntime.InferenceSession
        """
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelEncryptionError(
                "onnxruntime 未安装，请执行: pip install onnxruntime-gpu"
            ) from exc

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.info(f"[ModelEncryption] 内存加载 ONNX 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))
        sess = ort.InferenceSession(plaintext, providers=providers)
        logger.info("[ModelEncryption] ONNX Runtime Session 加载成功（内存，未落盘）")
        return sess

    # ------------------------------------------------------------------
    # 公开 API：硬件指纹
    # ------------------------------------------------------------------

    @staticmethod
    def get_machine_fingerprint() -> str:
        """
        计算当前机器的硬件指纹（MAC + CPU 序列号 hash）。
        可用于将密钥绑定到特定工控机，防止密钥被复制到其他机器使用。

        Returns:
            64 字符十六进制字符串
        """
        import uuid

        mac = str(uuid.getnode()).encode()
        cpuid = _get_cpu_id()
        raw = mac + cpuid
        return hashlib.sha256(raw).hexdigest()

    # ------------------------------------------------------------------
    # 内部：核心加密/解密逻辑
    # ------------------------------------------------------------------

    def _derive_key(self, salt: bytes) -> bytes:
        """PBKDF2-HMAC-SHA256 密钥派生。"""
        passphrase = self._passphrase
        if self._bind_machine:
            fp = self.get_machine_fingerprint().encode()
            passphrase = passphrase + b":" + fp

        key = hashlib.pbkdf2_hmac(
            "sha256",
            passphrase,
            salt,
            _PBKDF2_ITER,
            dklen=_KEY_LEN,
        )
        return key

    def _validate_plaintext_model(self, path: Path) -> None:
        if path.is_symlink():
            raise ValueError(f"模型文件不能是符号链接: {path}")
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")
        if not path.is_file():
            raise ValueError(f"模型路径不是常规文件: {path}")
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"模型文件不能为空: {path}")
        if size > self._settings.max_model_bytes:
            raise ValueError(
                f"模型文件超过配置上限 {self._settings.max_model_bytes} bytes: {path}"
            )

    def _validate_encrypted_file(self, path: Path) -> None:
        if path.is_symlink():
            raise ValueError(f"加密模型文件不能是符号链接: {path}")
        if not path.exists():
            raise FileNotFoundError(f"加密模型文件不存在: {path}")
        if not path.is_file():
            raise ValueError(f"加密模型路径不是常规文件: {path}")
        settings = getattr(self, "_settings", None)
        if settings is None:
            return
        maximum = settings.max_model_bytes + _HDR_FIXED + _SALT_LEN
        if path.stat().st_size > maximum:
            raise ValueError(f"加密模型文件超过配置上限 {maximum} bytes: {path}")

    def _encrypt_bytes(self, plaintext: bytes) -> tuple[bytes, bytes, bytes, bytes]:
        """
        返回 (ciphertext, nonce, tag, salt)。
        GCM 加密实际上将 ciphertext+tag 连接，这里手动拆分。
        """
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        salt = os.urandom(_SALT_LEN)
        nonce = os.urandom(_NONCE_LEN)
        key = self._derive_key(salt)

        aesgcm = AESGCM(key)
        # AESGCM.encrypt 返回 ciphertext || tag（后 16B 为 tag）
        ct_with_tag = aesgcm.encrypt(nonce, plaintext, None)
        ciphertext = ct_with_tag[:-_TAG_LEN]
        tag = ct_with_tag[-_TAG_LEN:]

        return ciphertext, nonce, tag, salt

    def _decrypt_to_bytes(self, enc_path: Path) -> bytes:
        """从 .enc 文件读取并解密，返回明文 bytes。"""
        self._validate_encrypted_file(enc_path)

        data = enc_path.read_bytes()
        settings = getattr(self, "_settings", None)
        if settings is not None:
            maximum = settings.max_model_bytes + _HDR_FIXED + _SALT_LEN
            if len(data) > maximum:
                raise ValueError(
                    f"加密模型文件超过配置上限 {maximum} bytes: {enc_path}"
                )
        min_header_len = len(_MAGIC) + len(_VERSION) + _NONCE_LEN + _TAG_LEN + 4
        if len(data) < min_header_len:
            raise ModelEncryptionError(
                f"Encrypted file header is truncated: {enc_path}"
            )

        # ── 解析 Header ─────────────────────────────────
        offset = 0
        magic = data[offset : offset + 4]
        offset += 4
        if magic != _MAGIC:
            raise ModelEncryptionError(
                f"文件格式不合法（魔数不匹配），可能不是有效的 .enc 文件: {enc_path}"
            )
        version = data[offset : offset + 1]
        offset += 1
        if version != _VERSION:
            raise ModelEncryptionError(f"不支持的加密版本: {version!r}")

        nonce = data[offset : offset + _NONCE_LEN]
        offset += _NONCE_LEN
        tag = data[offset : offset + _TAG_LEN]
        offset += _TAG_LEN
        salt_len = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        if salt_len != _SALT_LEN or len(data) < offset + salt_len:
            raise ModelEncryptionError(
                f"Encrypted file salt section is incomplete: {enc_path}"
            )
        salt = data[offset : offset + salt_len]
        offset += salt_len
        ciphertext = data[offset:]
        if not ciphertext:
            raise ModelEncryptionError(
                f"Encrypted file ciphertext is empty: {enc_path}"
            )

        # ── 解密 ─────────────────────────────────────────
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.exceptions import InvalidTag

        key = self._derive_key(salt)
        aesgcm = AESGCM(key)
        ct_with_tag = ciphertext + tag

        try:
            plaintext = aesgcm.decrypt(nonce, ct_with_tag, None)
        except InvalidTag as exc:
            raise ModelEncryptionError(
                "解密认证失败：密码短语错误、文件已被篡改，或机器指纹不匹配"
            ) from exc

        if not plaintext:
            raise ModelEncryptionError("解密结果为空，模型文件无效")
        if settings is not None and len(plaintext) > settings.max_model_bytes:
            raise ModelEncryptionError("解密结果超过配置的模型大小上限")
        return plaintext


# ------------------------------------------------------------------
# 辅助：跨平台 CPU ID
# ------------------------------------------------------------------


def _get_cpu_id() -> bytes:
    """尝试获取 CPU 序列号，失败则返回 hostname hash。"""
    import platform

    try:
        from yolov8.utils.common.process_utils import resolve_executable

        if platform.system() == "Windows":
            wmic = resolve_executable("wmic", windows_system_subdir="System32/wbem")
            out = subprocess.check_output(  # noqa: S603 - trusted Windows utility
                [wmic, "cpu", "get", "ProcessorId"], timeout=3
            )
            return out.strip().split()[-1]
        elif platform.system() == "Linux":
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "Serial" in line:
                        return line.split(":")[1].strip().encode()
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        logger.warning(
            "Hardware fingerprint lookup failed; using hostname fallback: %s", exc
        )
    import socket

    return socket.gethostname().encode()


# ------------------------------------------------------------------
# 便捷工厂函数
# ------------------------------------------------------------------


def encrypt_model(
    src: str,
    dst: str,
    passphrase: str,
    bind_machine: bool = False,
) -> str:
    """
    一行代码加密模型文件。

    Args:
        src:          原始模型路径
        dst:          输出 .enc 路径
        passphrase:   密码短语
        bind_machine: 是否绑定机器指纹

    Returns:
        输出文件路径字符串
    """
    enc = ModelEncryption(passphrase=passphrase, bind_machine=bind_machine)
    return str(enc.encrypt_file(src, dst))


def load_encrypted_model(
    enc_path: str,
    passphrase: str,
    backend: str = "ultralytics",
    bind_machine: bool = False,
    **kwargs,
):
    """
    一行代码加载加密模型。

    Args:
        enc_path:     加密文件路径
        passphrase:   密码短语
        backend:      'ultralytics' / 'torch' / 'onnx'
        bind_machine: 是否启用机器指纹验证
    """
    enc = ModelEncryption(passphrase=passphrase, bind_machine=bind_machine)
    normalized_backend = str(backend).strip().lower()
    if normalized_backend == "torch":
        return enc.load_torch_model(enc_path, **kwargs)
    if normalized_backend == "onnx":
        return enc.load_onnx_session(enc_path, **kwargs)
    if normalized_backend == "ultralytics":
        return enc.load_ultralytics_model(enc_path, **kwargs)
    raise ValueError("backend must be one of: ultralytics, torch, onnx")


__all__ = [
    "ModelEncryption",
    "ModelEncryptionError",
    "encrypt_model",
    "load_encrypted_model",
]
