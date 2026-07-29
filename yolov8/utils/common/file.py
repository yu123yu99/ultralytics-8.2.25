"""
统一文件工具模块
提供文件验证、路径检查等通用功能，消除重复代码
"""

import os
import json
import hmac
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

from yolov8.utils.common.hashing import (
    SECURE_HASH_ALGORITHMS,
    create_hasher,
    hash_file,
    infer_digest_algorithm,
)
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.standardized_logger import get_logger

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors

    ERROR_HANDLER_AVAILABLE = True
except ImportError:
    ERROR_HANDLER_AVAILABLE = False

    def handle_file_errors(func):
        return func


# ✅ 新增：文件操作统计
_file_stats = {
    "total_validations": 0,
    "total_backups": 0,
    "total_copies": 0,
    "total_atomic_writes": 0,
    "successful_validations": 0,
    "failed_validations": 0,
    "successful_backups": 0,
    "failed_backups": 0,
    "successful_copies": 0,
    "failed_copies": 0,
    "successful_atomic_writes": 0,
    "failed_atomic_writes": 0,
}

logger = get_logger(__name__)


def _increment_stat(key: str):
    """递增内部统计计数器"""
    if key in _file_stats:
        _file_stats[key] += 1


@handle_file_errors
def safe_json_load(file_path: Union[str, Path], default: Any = None) -> Any:
    """
    安全加载JSON文件

    Args:
        file_path: JSON文件路径
        default: 默认值（如果加载失败）

    Returns:
        加载的数据或默认值
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning(f"加载JSON文件失败 {file_path}: {e}")
        return default
    except Exception as e:
        logger.error(f"加载JSON文件失败 {file_path}: {e}")
        return default


@handle_file_errors
def safe_json_save(data: Any, file_path: Union[str, Path], indent: int = 2) -> bool:
    """
    安全保存JSON文件（尽量使用原子写入）

    Args:
        data: 要保存的数据
        file_path: 保存路径
        indent: JSON缩进

    Returns:
        是否成功
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        content = json.dumps(data, indent=indent, ensure_ascii=False)
        # 优先使用本模块的 atomic_write
        try:
            atomic_write(file_path, content, encoding="utf-8")
        except Exception:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
        return True
    except Exception as e:
        logger.error(f"保存JSON文件失败 {file_path}: {e}")
        return False


@handle_file_errors
def calculate_file_hash(
    file_path: Union[str, Path], algorithm: str = "sha256"
) -> Optional[str]:
    """
    计算文件哈希值

    Args:
        file_path: 文件路径
        algorithm: 哈希算法；默认使用 SHA-256，MD5/SHA-1 仅用于旧数据兼容

    Returns:
        哈希值或None
    """
    try:
        normalized_algorithm = str(algorithm or "").strip().lower()
        hash_obj = create_hasher(
            normalized_algorithm,
            used_for_security=normalized_algorithm not in {"md5", "sha1"},
        )
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_obj.update(chunk)
        return hash_obj.hexdigest()
    except Exception as e:
        logger.error(f"计算文件哈希失败 {file_path}: {e}")
        return None


@handle_file_errors
def ensure_file_exists(
    file_path: Union[str, Path],
    error_message: Optional[str] = None,
    raise_error: bool = True,
) -> bool:
    """
    确保文件存在，如果不存在则抛出异常或返回False

    Args:
        file_path: 文件路径
        error_message: 自定义错误消息
        raise_error: 是否在文件不存在时抛出异常

    Returns:
        文件是否存在

    Raises:
        FileNotFoundError: 如果文件不存在且raise_error=True
    """
    file_path = Path(file_path)
    _file_stats["total_validations"] += 1
    if not file_path.exists():
        _file_stats["failed_validations"] += 1
        if raise_error:
            msg = error_message or f"文件不存在: {file_path}"
            raise FileNotFoundError(msg)
        return False
    _file_stats["successful_validations"] += 1
    return True


@handle_file_errors
def ensure_dir_exists(
    dir_path: Union[str, Path], create: bool = True, error_message: Optional[str] = None
) -> Path:
    """
    确保目录存在，如果不存在则创建或抛出异常

    Args:
        dir_path: 目录路径
        create: 如果目录不存在是否创建
        error_message: 自定义错误消息

    Returns:
        目录路径对象

    Raises:
        FileNotFoundError: 如果目录不存在且create=False
    """
    dir_path = Path(dir_path)
    if not dir_path.exists():
        if create:
            dir_path.mkdir(parents=True, exist_ok=True)
        else:
            msg = error_message or f"目录不存在: {dir_path}"
            raise FileNotFoundError(msg)
    return dir_path


@handle_file_errors
def validate_model_path(
    model_path: Union[str, Path],
    allowed_extensions: Optional[List[str]] = None,
    check_integrity: bool = False,
) -> Path:
    """
    验证模型文件路径（增强版：添加完整性检查）

    Args:
        model_path: 模型文件路径
        allowed_extensions: 允许的文件扩展名列表
        check_integrity: 是否检查模型完整性

    Returns:
        验证后的路径对象

    Raises:
        FileNotFoundError: 如果文件不存在
        ValueError: 如果文件扩展名不在允许列表中或完整性检查失败
    """
    if allowed_extensions is None:
        allowed_extensions = [".pt", ".pth", ".onnx", ".engine", ".torchscript"]

    model_path = Path(model_path)
    ensure_file_exists(model_path, f"模型文件不存在: {model_path}")

    if model_path.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"不支持的模型格式: {model_path.suffix}，"
            f"支持的格式: {', '.join(allowed_extensions)}"
        )

    # ✅ 增强：检查文件大小（但允许测试用极小文件，>=1 字节即可）
    file_size = model_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"模型文件为空: {model_path}")

    # ✅ 增强：检查模型完整性（如果启用）
    if check_integrity:
        integrity_ok, error_msg = _check_model_integrity(model_path)
        if not integrity_ok:
            raise ValueError(f"模型完整性检查失败: {error_msg}")

    return model_path


@handle_file_errors
def backup_file(
    file_path: Union[str, Path],
    backup_dir: Optional[Union[str, Path]] = None,
    suffix: str = ".bak",
) -> Optional[Path]:
    """
    备份文件（增强版：新增功能）

    Args:
        file_path: 要备份的文件路径
        backup_dir: 备份目录（None则使用原文件目录）
        suffix: 备份文件后缀

    Returns:
        备份文件路径，失败返回None
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            return None

        if backup_dir is None:
            backup_dir = file_path.parent
        else:
            backup_dir = Path(backup_dir)
            backup_dir.mkdir(parents=True, exist_ok=True)

        backup_path = backup_dir / f"{file_path.stem}{suffix}{file_path.suffix}"

        # 如果备份文件已存在，添加时间戳
        if backup_path.exists():
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = (
                backup_dir / f"{file_path.stem}_{timestamp}{suffix}{file_path.suffix}"
            )

        import shutil

        shutil.copy2(file_path, backup_path)
        _file_stats["total_backups"] += 1
        _file_stats["successful_backups"] += 1
        return backup_path

    except Exception:
        _file_stats["total_backups"] += 1
        _file_stats["failed_backups"] += 1
        return None


def batch_backup_files(
    file_paths: List[Union[str, Path]],
    backup_dir: Optional[Union[str, Path]] = None,
    suffix: str = ".bak",
) -> Dict[str, Optional[Path]]:
    """
    批量备份文件（增强版：新增功能）

    Args:
        file_paths: 要备份的文件路径列表
        backup_dir: 备份目录
        suffix: 备份文件后缀

    Returns:
        {原文件路径: 备份文件路径} 字典
    """
    results = {}
    for file_path in file_paths:
        backup_path = backup_file(file_path, backup_dir, suffix)
        results[str(file_path)] = backup_path
    return results


@handle_file_errors
def _check_model_integrity(model_path: Path) -> Tuple[bool, str]:
    """
    检查模型文件完整性

    Args:
        model_path: 模型文件路径

    Returns:
        (是否完整, 错误消息)
    """
    try:
        suffix = model_path.suffix.lower()

        # ✅ 性能优化：使用set替代list
        if suffix in {".pt", ".pth"}:
            # PyTorch模型检查
            try:
                from yolov8.utils.security import safe_torch_load

                checkpoint = safe_torch_load(
                    model_path, map_location="cpu", weights_only=False
                )

                # 检查基本结构
                if not isinstance(checkpoint, dict):
                    return False, "模型文件不是有效的checkpoint字典"

                # 检查是否有模型权重
                if "model" not in checkpoint and "state_dict" not in checkpoint:
                    return False, "模型文件缺少模型权重"

                return True, ""
            except Exception as e:
                return False, f"PyTorch模型加载失败: {e}"

        elif suffix == ".onnx":
            # ONNX模型检查
            try:
                import onnx

                onnx_model = onnx.load(str(model_path))
                onnx.checker.check_model(onnx_model)
                return True, ""
            except ImportError:
                return True, ""  # onnx未安装时跳过检查
            except Exception as e:
                return False, f"ONNX模型验证失败: {e}"

        else:
            # 其他格式只检查文件可读性
            try:
                with open(model_path, "rb") as f:
                    f.read(1024)  # 读取前1KB
                return True, ""
            except Exception as e:
                return False, f"文件读取失败: {e}"

    except Exception as e:
        return False, f"完整性检查异常: {e}"


def safe_copy_file(
    src: Union[str, Path], dst: Union[str, Path], overwrite: bool = False
) -> bool:
    """
    安全复制文件（带重试机制）

    Args:
        src: 源文件路径
        dst: 目标文件路径
        overwrite: 是否覆盖已存在的文件

    Returns:
        是否成功复制
    """
    import shutil
    from yolov8.utils.common.retry import retry_call

    src = Path(src)
    dst = Path(dst)

    if not src.exists():
        return False

    if dst.exists() and not overwrite:
        return False

    try:
        # ✅ 添加重试机制处理文件系统临时问题
        def _copy_operation():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return True

        retry_call(
            _copy_operation,
            max_attempts=3,
            initial_delay=0.5,
            retryable_exceptions=(OSError, IOError, PermissionError),
            logger=None,  # 文件操作通常不需要日志
        )
        _increment_stat("total_copies")
        _increment_stat("successful_copies")
        return True
    except Exception:
        _increment_stat("total_copies")
        _increment_stat("failed_copies")
        return False


@handle_file_errors
def atomic_write(
    file_path: Union[str, Path],
    content: Union[str, bytes],
    mode: str = "w",
    encoding: str = "utf-8",
    *,
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> bool:
    """
    原子写入文件（极限鲁棒版）
    支持跨文件系统分区的原子性保证
    """
    import tempfile
    file_path = Path(file_path).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    _increment_stat("total_atomic_writes")

    # 在同级目录下创建临时文件（确保在同一个挂载点,从而实现原子重命名）
    fd, temp_path = tempfile.mkstemp(
        dir=str(file_path.parent), prefix=".tmp_", suffix=".tmp"
    )
    os.close(fd)
    temp_path = Path(temp_path)

    try:
        if mode == "wb" or isinstance(content, bytes):
            with open(temp_path, "wb") as f:
                f.write(
                    content if isinstance(content, bytes) else content.encode(encoding)
                )
        else:
            with open(temp_path, mode, encoding=encoding) as f:
                f.write(content)

        retry_filesystem_access_error(
            lambda: temp_path.replace(file_path),
            filesystem_retry_settings or FilesystemRetrySettings(1, 0),
        )

        _increment_stat("successful_atomic_writes")
        return True
    except Exception as e:
        logger.error(f"原子写入失败 {file_path}: {e}")
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to remove temporary atomic-write file %s: %s",
                    temp_path,
                    cleanup_exc,
                )
        _increment_stat("failed_atomic_writes")
        return False


def get_statistics() -> Dict[str, Any]:
    """
    获取文件操作统计信息（增强版：新增功能）

    Returns:
        统计字典
    """
    stats = {
        "total_validations": _file_stats["total_validations"],
        "total_backups": _file_stats["total_backups"],
        "total_copies": _file_stats["total_copies"],
        "total_atomic_writes": _file_stats["total_atomic_writes"],
        "successful_validations": _file_stats["successful_validations"],
        "failed_validations": _file_stats["failed_validations"],
        "validation_success_rate": (
            _file_stats["successful_validations"] / _file_stats["total_validations"]
            if _file_stats["total_validations"] > 0
            else 0.0
        ),
        "successful_backups": _file_stats["successful_backups"],
        "failed_backups": _file_stats["failed_backups"],
        "backup_success_rate": (
            _file_stats["successful_backups"] / _file_stats["total_backups"]
            if _file_stats["total_backups"] > 0
            else 0.0
        ),
        "successful_copies": _file_stats["successful_copies"],
        "failed_copies": _file_stats["failed_copies"],
        "copy_success_rate": (
            _file_stats["successful_copies"] / _file_stats["total_copies"]
            if _file_stats["total_copies"] > 0
            else 0.0
        ),
        "successful_atomic_writes": _file_stats["successful_atomic_writes"],
        "failed_atomic_writes": _file_stats["failed_atomic_writes"],
        "atomic_write_success_rate": (
            _file_stats["successful_atomic_writes"] / _file_stats["total_atomic_writes"]
            if _file_stats["total_atomic_writes"] > 0
            else 0.0
        ),
    }
    return stats


def reset_statistics():
    """
    重置文件操作统计信息（增强版：新增功能）
    """
    global _file_stats
    _file_stats = {
        "total_validations": 0,
        "total_backups": 0,
        "total_copies": 0,
        "total_atomic_writes": 0,
        "successful_validations": 0,
        "failed_validations": 0,
        "successful_backups": 0,
        "failed_backups": 0,
        "successful_copies": 0,
        "failed_copies": 0,
        "successful_atomic_writes": 0,
        "failed_atomic_writes": 0,
    }


def validate_file_integrity(
    file_path: Union[str, Path],
    expected_size: Optional[int] = None,
    checksum: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    验证文件完整性（增强版：新增功能）

    Args:
        file_path: 文件路径
        expected_size: 期望的文件大小（字节）
        checksum: 期望的十六进制校验和（按长度识别算法）

    Returns:
        (是否完整, 错误消息)
    """
    file_path = Path(file_path)

    if not file_path.exists():
        return False, "文件不存在"

    # 检查文件大小
    if expected_size is not None:
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            return (
                False,
                f"文件大小不匹配: 期望 {expected_size} 字节，实际 {actual_size} 字节",
            )

    # 检查校验和
    if checksum is not None:
        try:
            expected_checksum = str(checksum).strip().lower()
            algorithm = infer_digest_algorithm(expected_checksum)
            file_hash = hash_file(
                file_path,
                algorithm,
                used_for_security=algorithm in SECURE_HASH_ALGORITHMS,
            )
        except ValueError as exc:
            return False, f"校验和格式无效: {exc}"
        if not hmac.compare_digest(file_hash, expected_checksum):
            return False, f"文件校验和不匹配: 期望 {checksum}，实际 {file_hash}"

    return True, ""
