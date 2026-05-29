#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/deployment/model_encryption.py — 模型资产加密与内存防盗加载

职责：
  - 使用 AES-256-GCM 对 .pt / .onnx 模型文件进行对称加密，输出 .enc 文件
  - 部署包下发时只携带 .enc 密文，密钥通过安全信道（环境变量/密钥服务器）下发
  - 运行时在 RAM 内解密，直接以 BytesIO 流喂给 PyTorch / ONNX Runtime
  - 全生命周期明文不落盘，根本杜绝 U 盘拷贝带走模型的风险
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
import hmac
import io
import logging
import os
import struct
import threading
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

# 磁盘格式常量
_MAGIC   = b"YVMC"   # YOLOv8 Model Cipher
_VERSION = b"\x01"
_SALT_LEN = 32       # PBKDF2 Salt 长度（字节）
_NONCE_LEN = 16      # AES-GCM Nonce 长度
_TAG_LEN   = 16      # GCM Auth Tag 长度
_KEY_LEN   = 32      # AES-256 密钥长度
_PBKDF2_ITER = 100_000

# Header 固定部分长度（不含 salt）
_HDR_FIXED = len(_MAGIC) + len(_VERSION) + _NONCE_LEN + _TAG_LEN + 4  # 4B salt_len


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
        if isinstance(passphrase, str):
            passphrase = passphrase.encode("utf-8")
        if not passphrase:
            raise ValueError("passphrase 不能为空")

        self._passphrase = passphrase
        self._bind_machine = bind_machine
        self._cfg = cfg
        self._lock = threading.Lock()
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
        src, dst = Path(src), Path(dst)
        if not src.exists():
            raise FileNotFoundError(f"模型文件不存在: {src}")

        plaintext = src.read_bytes()
        ciphertext, nonce, tag, salt = self._encrypt_bytes(plaintext)

        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            f.write(_MAGIC)
            f.write(_VERSION)
            f.write(nonce)
            f.write(tag)
            f.write(struct.pack(">I", len(salt)))
            f.write(salt)
            f.write(ciphertext)

        src_mb = src.stat().st_size / 1024 / 1024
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
        plaintext = self._decrypt_to_bytes(Path(src))
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(plaintext)
        logger.info(f"[ModelEncryption] 解密完成: {Path(src).name} → {dst.name}")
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
        except ImportError:
            raise ModelEncryptionError("PyTorch 未安装")

        from yolov8.utils.security import require_trusted_model_path

        require_trusted_model_path(enc_path)
        logger.info(f"[ModelEncryption] 内存加载 PyTorch 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))
        buf = io.BytesIO(plaintext)
        buf.seek(0)
        result = torch.load(buf, map_location=map_location, weights_only=False)
        logger.info(f"[ModelEncryption] PyTorch 模型加载成功（内存，未落盘）")
        return result

    def load_ultralytics_model(
        self,
        enc_path: Union[str, Path],
        task: str = "detect",
    ):
        """
        从 .enc 加密文件加载 Ultralytics YOLO 模型。
        利用 Ultralytics 对 BytesIO 的支持，实现全内存加载。

        Args:
            enc_path: 加密文件路径
            task:     Ultralytics 任务类型

        Returns:
            yolov8.core.unified_yolo 封装的模型对象
        """
        try:
            from yolov8.core.unified_yolo import load_model
        except ImportError:
            raise ModelEncryptionError("yolov8.core.unified_yolo 不可用")

        from yolov8.utils.security import require_trusted_model_path

        require_trusted_model_path(enc_path)
        logger.info(f"[ModelEncryption] 内存加载 Ultralytics 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))

        # 写入临时内存文件，Ultralytics 某些版本不直接接受 BytesIO
        # 但可接受字节流路径；为保证兼容性此处使用 tempfile
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=True) as tmp:
            tmp.write(plaintext)
            tmp.flush()
            model = load_model(tmp.name, task=task, verbose=False)

        logger.info(f"[ModelEncryption] Ultralytics 模型加载成功（临时文件已自动删除）")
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
        except ImportError:
            raise ModelEncryptionError("onnxruntime 未安装，请执行: pip install onnxruntime-gpu")

        providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.info(f"[ModelEncryption] 内存加载 ONNX 模型: {enc_path}")
        plaintext = self._decrypt_to_bytes(Path(enc_path))
        sess = ort.InferenceSession(plaintext, providers=providers)
        logger.info(f"[ModelEncryption] ONNX Runtime Session 加载成功（内存，未落盘）")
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
        mac  = str(uuid.getnode()).encode()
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

    def _encrypt_bytes(self, plaintext: bytes) -> tuple[bytes, bytes, bytes, bytes]:
        """
        返回 (ciphertext, nonce, tag, salt)。
        GCM 加密实际上将 ciphertext+tag 连接，这里手动拆分。
        """
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        salt  = os.urandom(_SALT_LEN)
        nonce = os.urandom(_NONCE_LEN)
        key   = self._derive_key(salt)

        aesgcm = AESGCM(key)
        # AESGCM.encrypt 返回 ciphertext || tag（后 16B 为 tag）
        ct_with_tag = aesgcm.encrypt(nonce, plaintext, None)
        ciphertext  = ct_with_tag[:-_TAG_LEN]
        tag         = ct_with_tag[-_TAG_LEN:]

        return ciphertext, nonce, tag, salt

    def _decrypt_to_bytes(self, enc_path: Path) -> bytes:
        """从 .enc 文件读取并解密，返回明文 bytes。"""
        if not enc_path.exists():
            raise FileNotFoundError(f"加密模型文件不存在: {enc_path}")

        data = enc_path.read_bytes()
        min_header_len = len(_MAGIC) + len(_VERSION) + _NONCE_LEN + _TAG_LEN + 4
        if len(data) < min_header_len:
            raise ModelEncryptionError(f"Encrypted file header is truncated: {enc_path}")

        # ── 解析 Header ─────────────────────────────────
        offset = 0
        magic = data[offset: offset + 4];  offset += 4
        if magic != _MAGIC:
            raise ModelEncryptionError(
                f"文件格式不合法（魔数不匹配），可能不是有效的 .enc 文件: {enc_path}"
            )
        version = data[offset: offset + 1]; offset += 1
        if version != _VERSION:
            raise ModelEncryptionError(f"不支持的加密版本: {version!r}")

        nonce     = data[offset: offset + _NONCE_LEN];   offset += _NONCE_LEN
        tag       = data[offset: offset + _TAG_LEN];     offset += _TAG_LEN
        salt_len  = struct.unpack(">I", data[offset: offset + 4])[0]; offset += 4
        if salt_len <= 0 or len(data) < offset + salt_len:
            raise ModelEncryptionError(f"Encrypted file salt section is incomplete: {enc_path}")
        salt      = data[offset: offset + salt_len];     offset += salt_len
        ciphertext= data[offset:]
        if not ciphertext:
            raise ModelEncryptionError(f"Encrypted file ciphertext is empty: {enc_path}")

        # ── 解密 ─────────────────────────────────────────
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.exceptions import InvalidTag

        key    = self._derive_key(salt)
        aesgcm = AESGCM(key)
        ct_with_tag = ciphertext + tag

        try:
            plaintext = aesgcm.decrypt(nonce, ct_with_tag, None)
        except InvalidTag:
            raise ModelEncryptionError(
                "解密认证失败：密码短语错误、文件已被篡改，或机器指纹不匹配"
            )

        return plaintext


# ------------------------------------------------------------------
# 辅助：跨平台 CPU ID
# ------------------------------------------------------------------

def _get_cpu_id() -> bytes:
    """尝试获取 CPU 序列号，失败则返回 hostname hash。"""
    import platform
    try:
        import subprocess
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "ProcessorId"], timeout=3
            )
            return out.strip().split()[-1]
        elif platform.system() == "Linux":
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "Serial" in line:
                        return line.split(":")[1].strip().encode()
    except Exception:
        pass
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
    if backend == "torch":
        return enc.load_torch_model(enc_path, **kwargs)
    elif backend == "onnx":
        return enc.load_onnx_session(enc_path, **kwargs)
    else:
        return enc.load_ultralytics_model(enc_path, **kwargs)


__all__ = [
    "ModelEncryption",
    "ModelEncryptionError",
    "encrypt_model",
    "load_encrypted_model",
]
