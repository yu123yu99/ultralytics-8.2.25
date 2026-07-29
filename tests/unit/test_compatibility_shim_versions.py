from yolov8.utils.compatibility_shim import is_torch_version_at_least


def test_torch_version_comparison_is_numeric_not_lexicographic() -> None:
    assert is_torch_version_at_least("1.10.0", installed="1.9.0") is False
    assert is_torch_version_at_least("1.10.0", installed="1.10.0") is True


def test_torch_version_comparison_accepts_cuda_local_version() -> None:
    assert is_torch_version_at_least("2.7.0", installed="2.7.1+cu118") is True


def test_torch_version_comparison_rejects_invalid_version() -> None:
    assert is_torch_version_at_least("1.10.0", installed="development") is False
