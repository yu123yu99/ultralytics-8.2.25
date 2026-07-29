# -*- coding: utf-8 -*-
"""
Deployment validation utilities.
"""
from typing import Any
import sys
import logging


def _coerce_version_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        value = ".".join(str(item).strip() for item in value)
    return str(value).strip()


def _version_is_below(current: Any, minimum: str) -> bool:
    version_text = _coerce_version_text(current)
    if not version_text:
        return False
    from packaging import version as pkg_version
    return pkg_version.parse(version_text) < pkg_version.parse(minimum)


def validate_deployment_environment(logger: logging.Logger) -> None:
    """
    Validate deployment environment dependencies.
    
    Args:
        logger: Logger instance for output
        
    Raises:
        RuntimeError: If necessary dependencies are missing
    """
    logger.info("Validating deployment environment dependencies...")

    missing_deps = []
    warnings = []
    version_issues = []

    # Check Python version
    if sys.version_info < (3, 8):
        missing_deps.append(f"Python version too low (Current: {sys.version}, Required: >=3.8)")
    elif sys.version_info < (3, 9):
        warnings.append(f"Python version {sys.version} is old, recommend upgrading to 3.9+")

    # Unified optional dependency handling
    try:
        from yolov8.utils.unified_error_handler import safe_import
    except ImportError:
        # Fallback if unified_error_handler is not available (e.g. during standalone run)
        def safe_import(name, pkg, log):
            try:
                return __import__(name)
            except ImportError:
                return None

    # Check required packages (with version check)
    required_packages = [
        ('torch', 'PyTorch', '1.13.0'),
        ('ultralytics', 'Ultralytics YOLO', '8.0.0'),
        ('numpy', 'NumPy', '1.21.0'),
        ('cv2', 'OpenCV', '4.5.0')
    ]

    for module_name, package_name, min_version in required_packages:
        try:
            module = safe_import(module_name, package_name, logger)
        except Exception as exc:
            logger.debug(f"{package_name} import check failed: {exc}")
            module = None
        if module is None:
            missing_deps.append(f"{package_name} (Requires >={min_version})")
            continue
        
        # Try to get version
        version = _coerce_version_text(getattr(module, '__version__', None))
        if version:
            try:
                if _version_is_below(version, min_version):
                    version_issues.append(f"{package_name} version too low (Current: {version}, Recommended: >={min_version})")
            except (ImportError, Exception):
                logger.debug(f"{package_name} version: {version}")

    # Check optional dependencies
    optional_packages = {
        'tensorrt': ('TensorRT', '8.0.0'),
        'openvino': ('OpenVINO', '2024.0.0'),
    }

    for module_name, (package_name, min_version) in optional_packages.items():
        try:
            module = safe_import(module_name, package_name, logger)
        except Exception as exc:
            logger.debug(f"{package_name} optional import check failed: {exc}")
            module = None
        if module is None:
            warnings.append(f"Optional dependency {package_name} (Recommend >={min_version}) not installed, optimizations unavailable")
            continue
        
        version = _coerce_version_text(getattr(module, '__version__', None))
        if version:
            try:
                if _version_is_below(version, min_version):
                    warnings.append(f"{package_name} version might be low (Current: {version}, Recommend: >={min_version})")
            except (ImportError, Exception):
                logger.debug(f"{package_name} version: {version}")
        else:
            # Try other ways to get version
            if module_name == 'tensorrt':
                try:
                    import tensorrt as trt
                    version = trt.__version__
                    logger.info(f"TensorRT Version: {version}")
                except Exception as e:
                    logger.debug(f"Failed to get TensorRT version: {e}")
            elif module_name == 'openvino':
                try:
                    import openvino
                    version = openvino.__version__
                    logger.info(f"OpenVINO Version: {version}")
                except Exception as e:
                    logger.debug(f"Failed to get OpenVINO version: {e}")

    # Report results
    if missing_deps:
        logger.error("=" * 60)
        logger.error("Deployment environment dependency check failed!")
        logger.error("=" * 60)
        for dep in missing_deps:
            logger.error(f"  ❌ Missing: {dep}")
        logger.error("\nPlease install missing dependencies:")
        logger.error("  pip install ultralytics opencv-python torch numpy")
        logger.error("=" * 60)
    else:
        logger.info("[OK] All necessary dependencies installed")

    if version_issues:
        logger.warning("=" * 60)
        logger.warning("Version Warnings:")
        logger.warning("=" * 60)
        for issue in version_issues:
            logger.warning(f"  ⚠️  {issue}")
        logger.warning("=" * 60)

    if warnings:
        logger.warning("Optional Dependency Warnings:")
        for warning in warnings:
            logger.warning(f"  ⚠️  {warning}")
        logger.info("These are optional and do not affect basic deployment")

    if missing_deps:
        error_msg = "Deployment environment missing necessary dependencies, please install.\n"
        error_msg += "Details:\n"
        for dep in missing_deps:
            error_msg += f"  - {dep}\n"
        error_msg += "\nInstall Command:\n"
        error_msg += "  pip install ultralytics opencv-python torch numpy"
        raise RuntimeError(error_msg)
