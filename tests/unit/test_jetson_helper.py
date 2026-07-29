from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from yolov8.utils import jetson as jetson_module
from yolov8.utils.jetson_config import JetsonSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_VALUES = {
    "jetson.command_timeout_seconds": 5.0,
    "jetson.commands.dpkg": "dpkg",
    "jetson.commands.nvcc": "nvcc",
    "jetson.environment_markers": ["TEGRA_ROOT", "JETSON_MODEL"],
    "jetson.device_marker_paths": [
        "/etc/nv_tegra_release",
        "/sys/module/tegra_fuse",
    ],
    "jetson.device_model_path": "/proc/device-tree/model",
    "jetson.paths.tensorrt": [
        "/usr/lib/aarch64-linux-gnu/libnvinfer.so",
        "/usr/local/lib/libnvinfer.so",
    ],
    "jetson.paths.cuda": [
        "/usr/local/cuda",
        "/usr/local/cuda-12.0",
    ],
    "jetson.tensorrt_package_names": ["TensorRT", "libnvinfer"],
}


class FakeConfig:
    def __init__(self, values=None, *, truthy=True):
        self.values = {**BASE_VALUES, **(values or {})}
        self.truthy = truthy

    def __bool__(self):
        return self.truthy

    def get(self, key, default=None):
        return self.values.get(key, default)


class KeywordDefaultConfig:
    def __init__(self, values=None):
        self.values = {**BASE_VALUES, **(values or {})}

    def get(self, key, *, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self):
        self.info_messages = []
        self.warning_messages = []
        self.debug_messages = []

    @staticmethod
    def _format(message, args):
        return str(message) % args if args else str(message)

    def info(self, message, *args, **_kwargs):
        self.info_messages.append(self._format(message, args))

    def warning(self, message, *args, **_kwargs):
        self.warning_messages.append(self._format(message, args))

    def debug(self, message, *args, **_kwargs):
        self.debug_messages.append(self._format(message, args))


def _settings(tmp_path: Path | None = None) -> JetsonSettings:
    root = tmp_path or Path("/tmp")
    return JetsonSettings(
        command_timeout_seconds=5.0,
        dpkg_command="dpkg",
        nvcc_command="nvcc",
        environment_markers=("TEGRA_ROOT", "JETSON_MODEL"),
        device_marker_paths=(
            str(root / "nv_tegra_release"),
            str(root / "tegra_fuse"),
        ),
        device_model_path=str(root / "device_model"),
        tensorrt_library_paths=(
            str(root / "libnvinfer.so"),
            str(root / "libnvinfer_alt.so"),
        ),
        cuda_paths=(
            str(root / "cuda"),
            str(root / "cuda-12"),
        ),
        tensorrt_package_names=("tensorrt", "libnvinfer"),
    )


def _helper(
    tmp_path: Path,
    *,
    logger: TestLogger | None = None,
    config: FakeConfig | None = None,
) -> jetson_module.JetsonTensorRTHelper:
    return jetson_module.JetsonTensorRTHelper(
        logger=logger or TestLogger(),
        config_manager=config or FakeConfig(),
        settings=_settings(tmp_path),
    )


def _completed(
    stdout: str = "",
    *,
    returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["command"],
        returncode=returncode,
        stdout=stdout,
        stderr="",
    )


def test_jetson_config_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["jetson"])

    assert sections == [sections[0]] * len(sections)
    settings = JetsonSettings.from_config(FakeConfig())
    assert settings.command_timeout_seconds == 5.0
    assert settings.tensorrt_package_names == (
        "tensorrt",
        "libnvinfer",
    )


def test_jetson_settings_supports_keyword_only_config_get() -> None:
    settings = JetsonSettings.from_config(KeywordDefaultConfig())

    assert settings.dpkg_command == "dpkg"
    assert settings.nvcc_command == "nvcc"


@pytest.mark.parametrize("config", [None, object()])
def test_jetson_settings_requires_config_get(config) -> None:
    with pytest.raises(TypeError, match="必须提供 get"):
        JetsonSettings.from_config(config)


@pytest.mark.parametrize(
    "value",
    [None, "", " ", True, "invalid", 0, -1, float("inf")],
)
def test_jetson_settings_rejects_invalid_timeout(value) -> None:
    with pytest.raises(ValueError, match="command_timeout_seconds"):
        JetsonSettings.from_config(
            FakeConfig({"jetson.command_timeout_seconds": value})
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("jetson.commands.dpkg", None),
        ("jetson.commands.nvcc", ""),
        ("jetson.device_model_path", " "),
    ],
)
def test_jetson_settings_rejects_empty_required_text(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        JetsonSettings.from_config(FakeConfig({key: value}))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("jetson.environment_markers", "TEGRA_ROOT"),
        ("jetson.device_marker_paths", []),
        ("jetson.paths.tensorrt", ["/valid", ""]),
        ("jetson.paths.cuda", ["/same", "/same"]),
        ("jetson.tensorrt_package_names", [1]),
    ],
)
def test_jetson_settings_rejects_invalid_text_lists(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        JetsonSettings.from_config(FakeConfig({key: value}))


def test_helper_uses_default_dependencies_and_preserves_falsey_config(
    monkeypatch, tmp_path: Path
) -> None:
    logger = TestLogger()
    config = FakeConfig(truthy=False)
    monkeypatch.setattr(jetson_module, "get_logger", lambda _name: logger)
    monkeypatch.setattr(
        jetson_module,
        "get_config_manager",
        lambda: config,
    )

    defaulted = jetson_module.JetsonTensorRTHelper(
        settings=_settings(tmp_path)
    )
    injected = jetson_module.JetsonTensorRTHelper(
        config_manager=config,
        settings=_settings(tmp_path),
    )

    assert defaulted.logger is logger
    assert defaulted.config_manager is config
    assert injected.config_manager is config


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "未知"), ("", "未知"), (" 10.3 ", "10.3")],
)
def test_normalized_version(value, expected) -> None:
    assert jetson_module.JetsonTensorRTHelper._normalized_version(value) == expected


def test_path_exists_rejects_invalid_path(monkeypatch) -> None:
    assert not jetson_module.JetsonTensorRTHelper._path_exists("\x00")
    monkeypatch.setattr(
        Path,
        "exists",
        lambda _path: (_ for _ in ()).throw(OSError("stat failed")),
    )
    assert not jetson_module.JetsonTensorRTHelper._path_exists("/path")


def test_device_model_reader_handles_missing_empty_and_valid_files(
    tmp_path: Path,
) -> None:
    helper = _helper(tmp_path)
    model_path = Path(helper.settings.device_model_path)

    assert helper._read_device_model() is None
    model_path.write_bytes(b"\x00")
    assert helper._read_device_model() is None
    model_path.write_bytes(b"NVIDIA Jetson Orin\x00")
    assert helper._read_device_model() == "NVIDIA Jetson Orin"
    assert helper._get_jetson_model() == "NVIDIA Jetson Orin"


def test_device_model_reader_handles_io_error(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    model_path = Path(helper.settings.device_model_path)
    model_path.write_text("model", encoding="utf-8")
    original_read_text = Path.read_text

    def failing_read(path, *args, **kwargs):
        if path == model_path:
            raise OSError("read failed")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read)

    assert helper._read_device_model() is None
    assert any(
        "设备树型号读取失败" in message
        for message in helper.logger.debug_messages
    )


def test_run_command_uses_resolved_executable_and_configured_timeout(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    calls = []
    monkeypatch.setattr(
        jetson_module,
        "resolve_executable",
        lambda command: f"/resolved/{command}",
    )

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return _completed()

    monkeypatch.setattr(jetson_module.subprocess, "run", fake_run)

    helper._run_command("nvcc", "--version")

    assert calls == [
        (
            ["/resolved/nvcc", "--version"],
            {
                "capture_output": True,
                "text": True,
                "timeout": 5.0,
                "check": False,
            },
        )
    ]


def test_is_jetson_device_detects_marker_environment_and_model(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    marker = Path(helper.settings.device_marker_paths[0])
    marker.touch()
    assert helper.is_jetson_device()

    marker.unlink()
    monkeypatch.setenv("TEGRA_ROOT", "1")
    assert helper.is_jetson_device()

    monkeypatch.delenv("TEGRA_ROOT")
    Path(helper.settings.device_model_path).write_text(
        "NVIDIA Tegra platform",
        encoding="utf-8",
    )
    assert helper.is_jetson_device()


def test_is_jetson_device_rejects_empty_environment_and_other_model(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setenv("TEGRA_ROOT", "")
    Path(helper.settings.device_model_path).write_text(
        "Generic ARM board",
        encoding="utf-8",
    )

    assert not helper.is_jetson_device()


def test_dpkg_parser_accepts_only_installed_matching_packages(
    tmp_path: Path,
) -> None:
    helper = _helper(tmp_path)
    output = "\n".join(
        [
            "rc  tensorrt-old  1.0  arm64",
            "ii  unrelated    2.0  description with tensorrt",
            "ii  libnvinfer10 10.3 arm64",
        ]
    )

    assert helper._parse_dpkg_tensorrt_version(output) == "10.3"
    assert helper._parse_dpkg_tensorrt_version("bad line") is None


def test_tensorrt_python_module_success_is_cached(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    import_calls = []

    def importer(name):
        import_calls.append(name)
        return SimpleNamespace(__version__="10.13.0")

    monkeypatch.setattr(jetson_module.importlib, "import_module", importer)

    first = helper.check_tensorrt_installation()
    second = helper.check_tensorrt_installation()

    assert first == (True, "10.13.0", None)
    assert second == first
    assert import_calls == ["tensorrt"]
    assert helper.get_statistics()["total_checks"] == 1


def test_tensorrt_unknown_python_module_version(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(),
    )

    assert helper.check_tensorrt_installation() == (
        True,
        "未知",
        None,
    )


def test_tensorrt_falls_back_to_dpkg(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    monkeypatch.setattr(
        helper,
        "_run_command",
        lambda *_args: _completed(
            "ii  tensorrt  8.6.1  arm64  TensorRT"
        ),
    )

    assert helper.check_tensorrt_installation() == (
        True,
        "8.6.1",
        None,
    )


@pytest.mark.parametrize(
    "command_result",
    [
        _completed("ii tensorrt 8.6 arm64", returncode=1),
        subprocess.TimeoutExpired("dpkg", 5),
    ],
)
def test_tensorrt_falls_back_to_library_path(
    monkeypatch, tmp_path: Path, command_result
) -> None:
    helper = _helper(tmp_path)
    library = Path(helper.settings.tensorrt_library_paths[0])
    library.touch()
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(OSError("load failed")),
    )

    if isinstance(command_result, Exception):
        monkeypatch.setattr(
            helper,
            "_run_command",
            lambda *_args: (_ for _ in ()).throw(command_result),
        )
    else:
        monkeypatch.setattr(
            helper,
            "_run_command",
            lambda *_args: command_result,
        )

    assert helper.check_tensorrt_installation() == (
        True,
        "未知（库文件存在）",
        None,
    )


def test_tensorrt_failure_error_and_statistics_are_cached(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    monkeypatch.setattr(
        helper,
        "_run_command",
        lambda *_args: _completed(),
    )

    first = helper.check_tensorrt_installation()
    second = helper.check_tensorrt_installation()
    stats = helper.get_statistics()

    assert first == (False, None, "TensorRT 未安装或不可用")
    assert second == first
    assert stats["total_checks"] == 1
    assert stats["failed_checks"] == 1
    assert stats["success_rate"] == 0.0


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Cuda compilation tools, Release 12.4, V12.4.1", "12.4"),
        ("Cuda compilation tools, release 11.8, V11.8.0", "11.8"),
        ("no version", None),
    ],
)
def test_nvcc_version_parser(output, expected) -> None:
    assert jetson_module.JetsonTensorRTHelper._parse_nvcc_version(output) == expected


def test_cuda_pytorch_success_is_cached(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(cuda="11.8"),
    )
    calls = []

    def importer(name):
        calls.append(name)
        return torch

    monkeypatch.setattr(jetson_module.importlib, "import_module", importer)

    first = helper.check_cuda_installation()
    second = helper.check_cuda_installation()

    assert first == (True, "11.8")
    assert second == first
    assert calls == ["torch"]


def test_cuda_unknown_pytorch_version(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(cuda=None),
    )
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: torch,
    )

    assert helper.check_cuda_installation() == (True, "未知")


def test_cuda_falls_back_to_nvcc(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(cuda=None),
    )
    monkeypatch.setattr(
        helper,
        "_run_command",
        lambda *_args: _completed(
            "Cuda compilation tools, Release 12.4, V12.4.1"
        ),
    )

    assert helper.check_cuda_installation() == (True, "12.4")


@pytest.mark.parametrize(
    "command_result",
    [
        _completed(
            "Cuda compilation tools, release 12.4",
            returncode=1,
        ),
        subprocess.TimeoutExpired("nvcc", 5),
    ],
)
def test_cuda_falls_back_to_configured_path(
    monkeypatch, tmp_path: Path, command_result
) -> None:
    helper = _helper(tmp_path)
    cuda_path = Path(helper.settings.cuda_paths[0])
    cuda_path.mkdir()
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(RuntimeError("torch failed")),
    )
    if isinstance(command_result, Exception):
        monkeypatch.setattr(
            helper,
            "_run_command",
            lambda *_args: (_ for _ in ()).throw(command_result),
        )
    else:
        monkeypatch.setattr(
            helper,
            "_run_command",
            lambda *_args: command_result,
        )

    assert helper.check_cuda_installation() == (
        True,
        "未知（路径存在）",
    )


def test_cuda_failure_is_cached(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        jetson_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("torch missing")),
    )
    monkeypatch.setattr(
        helper,
        "_run_command",
        lambda *_args: _completed("no release"),
    )

    assert helper.check_cuda_installation() == (False, None)
    assert helper.check_cuda_installation() == (False, None)
    assert helper.get_statistics()["failed_checks"] == 1


def test_installation_guide_has_supported_device_sections(
    tmp_path: Path,
) -> None:
    guide = _helper(tmp_path).get_installation_guide()

    assert set(guide) == {"jetson", "gpu"}
    assert all(guide.values())


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("NVIDIA Jetson Nano", "INT8量化"),
        ("NVIDIA Jetson Xavier NX", "FP16或INT8"),
    ],
)
def test_recommendations_include_model_specific_guidance(
    monkeypatch, tmp_path: Path, model: str, expected: str
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        helper,
        "check_tensorrt_installation",
        lambda: (False, None, "missing"),
    )
    monkeypatch.setattr(
        helper,
        "check_cuda_installation",
        lambda: (False, None),
    )
    monkeypatch.setattr(helper, "is_jetson_device", lambda: True)
    monkeypatch.setattr(helper, "_get_jetson_model", lambda: model)

    recommendations = helper.get_optimization_recommendations()

    assert any(expected in item for item in recommendations)
    assert len(recommendations) == len(set(recommendations))


def test_recommendations_for_available_non_jetson_runtime(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        helper,
        "check_tensorrt_installation",
        lambda: (True, "10", None),
    )
    monkeypatch.setattr(
        helper,
        "check_cuda_installation",
        lambda: (True, "12"),
    )
    monkeypatch.setattr(helper, "is_jetson_device", lambda: False)

    recommendations = helper.get_optimization_recommendations()

    assert not any("安装TensorRT" in item for item in recommendations)
    assert not any("确保CUDA" in item for item in recommendations)
    assert helper.get_statistics()["optimization_suggestions_count"] == 1


def test_recommendations_ignore_unknown_jetson_model(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(
        helper,
        "check_tensorrt_installation",
        lambda: (True, "10", None),
    )
    monkeypatch.setattr(
        helper,
        "check_cuda_installation",
        lambda: (True, "12"),
    )
    monkeypatch.setattr(helper, "is_jetson_device", lambda: True)
    monkeypatch.setattr(
        helper,
        "_get_jetson_model",
        lambda: "NVIDIA Jetson Orin",
    )

    recommendations = helper.get_optimization_recommendations()

    assert not any("Nano" in item or "Xavier" in item for item in recommendations)


def test_statistics_reset_cleanup_and_context_manager(
    tmp_path: Path,
) -> None:
    helper = _helper(tmp_path)
    helper._record_check(True)
    helper._record_check(False)
    helper._optimization_suggestions_count = 2
    helper._tensorrt_available = True
    helper._tensorrt_version = "10"
    helper._cuda_available = True
    helper._cuda_version = "12"

    stats = helper.get_statistics()
    assert stats["total_checks"] == 2
    assert stats["successful_checks"] == 1
    assert stats["failed_checks"] == 1
    assert stats["success_rate"] == 0.5
    assert stats["is_jetson_device"] == stats["self.is_jetson_device"]

    helper.reset_statistics()
    assert helper.get_statistics()["total_checks"] == 0

    with helper as entered:
        assert entered is helper
        helper._tensorrt_error = "error"
    assert helper._tensorrt_available is None
    assert helper._tensorrt_version is None
    assert helper._tensorrt_error is None
    assert helper._cuda_available is None
    assert helper._cuda_version is None


def test_context_manager_does_not_suppress_exception(
    tmp_path: Path,
) -> None:
    helper = _helper(tmp_path)

    with pytest.raises(RuntimeError, match="boom"):
        with helper:
            raise RuntimeError("boom")


def test_validate_tensorrt_setup_rejects_non_jetson(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(helper, "is_jetson_device", lambda: False)

    assert helper.validate_tensorrt_setup() == (
        False,
        ["当前设备不是Jetson设备"],
    )


def test_validate_tensorrt_setup_reports_all_missing_dependencies(
    monkeypatch, tmp_path: Path
) -> None:
    helper = _helper(tmp_path)
    monkeypatch.setattr(helper, "is_jetson_device", lambda: True)
    monkeypatch.setattr(
        helper,
        "check_tensorrt_installation",
        lambda: (False, None, "runtime missing"),
    )
    monkeypatch.setattr(
        helper,
        "check_cuda_installation",
        lambda: (False, None),
    )

    valid, issues = helper.validate_tensorrt_setup()

    assert not valid
    assert len(issues) == 4
    assert "runtime missing" in issues[0]


def test_validate_tensorrt_setup_accepts_complete_runtime(
    monkeypatch, tmp_path: Path
) -> None:
    logger = TestLogger()
    helper = _helper(tmp_path, logger=logger)
    monkeypatch.setattr(helper, "is_jetson_device", lambda: True)
    monkeypatch.setattr(
        helper,
        "check_tensorrt_installation",
        lambda: (True, "10", None),
    )
    monkeypatch.setattr(
        helper,
        "check_cuda_installation",
        lambda: (True, "12"),
    )

    assert helper.validate_tensorrt_setup() == (True, [])
    assert any("配置检查通过" in message for message in logger.info_messages)


def test_print_installation_guide_outputs_supported_guide(
    tmp_path: Path, capsys
) -> None:
    helper = _helper(tmp_path)

    helper.print_installation_guide("gpu")

    output = capsys.readouterr().out
    assert "TensorRT安装指导" in output
    assert "GPU设备TensorRT安装方法" in output


def test_print_installation_guide_warns_for_unknown_device(
    tmp_path: Path, capsys
) -> None:
    logger = TestLogger()
    helper = _helper(tmp_path, logger=logger)

    helper.print_installation_guide("unknown")

    assert capsys.readouterr().out == ""
    assert logger.warning_messages == ["未知设备类型: unknown"]


def test_convenience_check_forwards_dependencies(monkeypatch) -> None:
    calls = []

    class FakeHelper:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def validate_tensorrt_setup(self):
            return True, []

    monkeypatch.setattr(
        jetson_module,
        "JetsonTensorRTHelper",
        FakeHelper,
    )
    logger = TestLogger()
    config = FakeConfig()

    assert jetson_module.check_jetson_tensorrt_setup(
        logger,
        config,
    ) == (True, [])
    assert calls == [
        {"logger": logger, "config_manager": config}
    ]


def test_deployer_forwards_shared_config_to_jetson_helpers(
    monkeypatch,
) -> None:
    from yolov8.deployment import deployer as deployer_module

    config = FakeConfig()
    logger = TestLogger()
    calls = []

    def fake_check(received_logger, received_config):
        calls.append(("check", received_logger, received_config))
        return False, ["missing runtime"]

    class FakeHelper:
        def __init__(self, received_logger, received_config):
            calls.append(("helper", received_logger, received_config))

        def get_installation_guide(self):
            return {"jetson": ["install"]}

    monkeypatch.setattr(
        jetson_module,
        "check_jetson_tensorrt_setup",
        fake_check,
    )
    monkeypatch.setattr(
        jetson_module,
        "JetsonTensorRTHelper",
        FakeHelper,
    )
    deployer = object.__new__(deployer_module.UnifiedEdgeDeployer)
    deployer.logger = logger
    deployer.config_manager = config

    deployer._check_jetson_tensorrt_setup()

    assert calls == [
        ("check", logger, config),
        ("helper", logger, config),
    ]


def test_main_non_jetson_path(monkeypatch, capsys) -> None:
    class FakeHelper:
        def __init__(self, _logger):
            return None

        def is_jetson_device(self):
            return False

    monkeypatch.setattr(
        jetson_module,
        "JetsonTensorRTHelper",
        FakeHelper,
    )
    monkeypatch.setattr(
        jetson_module,
        "get_logger",
        lambda _name: TestLogger(),
    )

    assert jetson_module.main() == 0
    assert "当前设备不是Jetson设备" in capsys.readouterr().out


@pytest.mark.parametrize("valid", [True, False])
def test_main_jetson_validation_paths(
    monkeypatch, capsys, valid: bool
) -> None:
    print_calls = []

    class FakeHelper:
        def __init__(self, _logger):
            return None

        def is_jetson_device(self):
            return True

        def check_tensorrt_installation(self):
            return valid, "10" if valid else None, None

        def check_cuda_installation(self):
            return valid, "12" if valid else None

        def validate_tensorrt_setup(self):
            return valid, [] if valid else ["missing"]

        def print_installation_guide(self, device):
            print_calls.append(device)

    monkeypatch.setattr(
        jetson_module,
        "JetsonTensorRTHelper",
        FakeHelper,
    )
    monkeypatch.setattr(
        jetson_module,
        "get_logger",
        lambda _name: TestLogger(),
    )

    assert jetson_module.main() == (0 if valid else 1)
    output = capsys.readouterr().out
    assert ("完整" if valid else "不完整") in output
    assert print_calls == ([] if valid else ["jetson"])


def test_module_entry_point_runs_without_jetson(
    monkeypatch, capsys
) -> None:
    for name in ("TEGRA_ROOT", "JETSON_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(
        sys.modules,
        "yolov8.utils.jetson",
        raising=False,
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module(
            "yolov8.utils.jetson",
            run_name="__main__",
        )

    assert exc_info.value.code == 0
    assert "当前设备不是Jetson设备" in capsys.readouterr().out
