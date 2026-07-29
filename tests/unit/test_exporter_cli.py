from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from yolov8.deployment import exporter_cli


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class FakeConfig:
    def __init__(self, values=None, *, truthy=True):
        self.values = {
            "deployment.export_cli.default_format": "onnx",
            "deployment.export_cli.auto_detect": True,
            "deployment.export_cli.overwrite_output": False,
            **(values or {}),
        }
        self.truthy = truthy

    def __bool__(self):
        return self.truthy

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


class KeywordDefaultConfig:
    def get(self, key, *, default=None):
        return {"known": "value"}.get(key, default)


def _model(tmp_path: Path) -> Path:
    path = tmp_path / "model.pt"
    path.write_bytes(b"model")
    return path


def test_export_cli_config_is_synchronized() -> None:
    documents = [
        yaml.safe_load((PROJECT_ROOT / path).read_text(encoding="utf-8"))
        for path in CONFIG_FILES
    ]

    export_sections = [
        document["deployment"]["export_cli"] for document in documents
    ]
    optimization_sections = [
        {
            key: document["optimization"][key]
            for key in ("imgsz", "fp16", "onnx_half")
        }
        for document in documents
    ]

    assert export_sections == [export_sections[0]] * len(export_sections)
    assert export_sections[0] == {
        "default_format": "onnx",
        "auto_detect": True,
        "overwrite_output": False,
    }
    for section in optimization_sections:
        assert isinstance(section["imgsz"], int)
        assert section["imgsz"] > 0
        assert isinstance(section["fp16"], bool)
        assert isinstance(section["onnx_half"], bool)


@pytest.mark.parametrize("value", ["0", "-1", "not-a-number"])
def test_parser_rejects_invalid_image_size(value: str) -> None:
    with pytest.raises(SystemExit) as exc_info:
        exporter_cli.build_parser().parse_args(
            ["--model", "model.pt", "--imgsz", value]
        )

    assert exc_info.value.code == 2


def test_parser_exposes_all_supported_formats() -> None:
    parser = exporter_cli.build_parser()

    for export_format in exporter_cli.SUPPORTED_FORMATS:
        args = parser.parse_args(
            ["--model", "model.pt", "--format", export_format]
        )
        assert args.format == export_format


def test_config_get_supports_keyword_only_default() -> None:
    config = KeywordDefaultConfig()

    assert exporter_cli._config_get(config, "known", "fallback") == "value"
    assert exporter_cli._config_get(config, "missing", "fallback") == "fallback"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (" true ", True),
        ("YES", True),
        ("on", True),
        ("1", True),
        (" false ", False),
        ("NO", False),
        ("off", False),
        ("0", False),
    ],
)
def test_config_bool_accepts_explicit_boolean_values(value, expected) -> None:
    assert exporter_cli._config_bool(value, "setting") is expected


@pytest.mark.parametrize("value", [None, 2, -1, "", "sometimes", object()])
def test_config_bool_rejects_ambiguous_values(value) -> None:
    with pytest.raises(ValueError, match="setting 必须是布尔值"):
        exporter_cli._config_bool(value, "setting")


@pytest.mark.parametrize(
    ("requested", "configured", "expected"),
    [
        ("onnx", "openvino", "onnx"),
        ("tensorrt", "onnx", "engine"),
        ("engine", "onnx", "engine"),
        ("openvino", "onnx", "openvino"),
        ("all", "onnx", "all"),
        (None, " TensorRT ", "engine"),
    ],
)
def test_resolve_format_honors_request_and_alias(
    requested, configured, expected
) -> None:
    config = FakeConfig(
        {"deployment.export_cli.default_format": configured}
    )

    assert exporter_cli._resolve_format(config, requested) == expected


def test_resolve_format_defaults_to_onnx_for_legacy_config() -> None:
    config = type(
        "LegacyConfig",
        (),
        {"get": lambda self, key, default=None: default},
    )()

    assert exporter_cli._resolve_format(config, None) == "onnx"


@pytest.mark.parametrize("value", [None, "", "torchscript", object()])
def test_resolve_format_rejects_invalid_config(value) -> None:
    config = FakeConfig({"deployment.export_cli.default_format": value})

    with pytest.raises(ValueError, match="default_format 配置无效"):
        exporter_cli._resolve_format(config, None)


def test_runtime_overrides_update_only_requested_values(tmp_path: Path) -> None:
    config = FakeConfig()
    output_dir = tmp_path / "exports"

    exporter_cli._apply_runtime_overrides(
        config,
        export_format="engine",
        image_size=320,
        half=True,
        output_dir=output_dir,
    )

    assert config.values["deployment.optimization.onnx"] is False
    assert config.values["deployment.optimization.tensorrt"] is True
    assert config.values["deployment.optimization.openvino"] is False
    assert config.values["deployment.optimization.fp16"] is True
    assert config.values["optimization.imgsz"] == 320
    assert config.values["optimization.fp16"] is True
    assert config.values["optimization.onnx_half"] is True
    assert config.values["paths.output"] == str(output_dir)


def test_runtime_overrides_preserve_unspecified_optional_values() -> None:
    config = FakeConfig(
        {
            "optimization.imgsz": 960,
            "optimization.fp16": True,
            "paths.output": "existing",
        }
    )

    exporter_cli._apply_runtime_overrides(
        config,
        export_format="all",
        image_size=None,
        half=None,
        output_dir=None,
    )

    assert config.values["optimization.imgsz"] == 960
    assert config.values["optimization.fp16"] is True
    assert config.values["paths.output"] == "existing"
    assert all(
        config.values[f"deployment.optimization.{name}"]
        for name in ("onnx", "tensorrt", "openvino")
    )


def test_model_path_validation(tmp_path: Path) -> None:
    model_path = _model(tmp_path)

    assert exporter_cli._validated_model_path(str(model_path)) == model_path
    with pytest.raises(ValueError, match="--model 不能为空"):
        exporter_cli._validated_model_path(" ")
    with pytest.raises(FileNotFoundError, match="模型文件不存在"):
        exporter_cli._validated_model_path(str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError, match="模型文件不存在"):
        exporter_cli._validated_model_path(str(tmp_path))


def test_output_directory_validation(tmp_path: Path) -> None:
    assert exporter_cli._validated_output_directory(None) is None
    with pytest.raises(ValueError, match="--output 不能为空"):
        exporter_cli._validated_output_directory(" ")

    output_dir = tmp_path / "nested" / "exports"
    assert exporter_cli._validated_output_directory(str(output_dir)) == output_dir
    assert output_dir.is_dir()

    file_path = tmp_path / "not-a-directory"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="输出路径不是目录"):
        exporter_cli._validated_output_directory(str(file_path))


def test_copy_artifact_without_output_returns_resolved_path(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")

    assert (
        exporter_cli._copy_export_artifact(
            artifact,
            None,
            overwrite=False,
        )
        == artifact.resolve()
    )


def test_copy_artifact_file_and_directory(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    model_file = source_dir / "model.onnx"
    model_file.write_bytes(b"onnx")

    copied_file = exporter_cli._copy_export_artifact(
        model_file,
        output_dir,
        overwrite=False,
    )

    assert copied_file.read_bytes() == b"onnx"

    openvino_dir = source_dir / "model_openvino_model"
    openvino_dir.mkdir()
    (openvino_dir / "model.xml").write_text("<net />", encoding="utf-8")
    copied_dir = exporter_cli._copy_export_artifact(
        openvino_dir,
        output_dir,
        overwrite=False,
    )

    assert (copied_dir / "model.xml").read_text(encoding="utf-8") == "<net />"


def test_copy_artifact_returns_existing_destination(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    artifact = output_dir / "model.onnx"
    artifact.write_bytes(b"onnx")

    assert (
        exporter_cli._copy_export_artifact(
            artifact,
            output_dir,
            overwrite=False,
        )
        == artifact.resolve()
    )


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_copy_artifact_rejects_empty_or_missing_outputs(
    tmp_path: Path, kind: str
) -> None:
    artifact = tmp_path / ("empty.onnx" if kind == "file" else "empty")
    if kind == "file":
        artifact.touch()
        expected = "空文件"
    else:
        artifact.mkdir()
        expected = "空目录"

    with pytest.raises(OSError, match=expected):
        exporter_cli._copy_export_artifact(
            artifact,
            None,
            overwrite=False,
        )

    with pytest.raises(FileNotFoundError, match="导出产物不存在"):
        exporter_cli._copy_export_artifact(
            tmp_path / "missing.onnx",
            None,
            overwrite=False,
        )


@pytest.mark.parametrize("existing_kind", ["file", "directory"])
def test_copy_artifact_collision_requires_explicit_overwrite(
    tmp_path: Path, existing_kind: str
) -> None:
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    artifact = source_dir / "model.onnx"
    artifact.write_bytes(b"new")
    destination = output_dir / artifact.name
    if existing_kind == "file":
        destination.write_bytes(b"old")
    else:
        destination.mkdir()
        (destination / "old.txt").write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError, match="输出产物已存在"):
        exporter_cli._copy_export_artifact(
            artifact,
            output_dir,
            overwrite=False,
        )

    copied = exporter_cli._copy_export_artifact(
        artifact,
        output_dir,
        overwrite=True,
    )
    assert copied.read_bytes() == b"new"


def test_copy_directory_overwrites_existing_file(tmp_path: Path) -> None:
    source = tmp_path / "source" / "openvino"
    source.mkdir(parents=True)
    (source / "model.xml").write_text("<net />", encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()
    (output / source.name).write_text("old", encoding="utf-8")

    copied = exporter_cli._copy_export_artifact(
        source,
        output,
        overwrite=True,
    )

    assert (copied / "model.xml").is_file()


def test_copy_artifact_detects_missing_destination_after_copy(
    monkeypatch, tmp_path: Path
) -> None:
    artifact = tmp_path / "source.onnx"
    artifact.write_bytes(b"onnx")
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(exporter_cli.shutil, "copy2", lambda *_args: None)

    with pytest.raises(OSError, match="复制导出产物失败"):
        exporter_cli._copy_export_artifact(
            artifact,
            output,
            overwrite=False,
        )


def test_resolve_export_artifacts_returns_single_requested_format() -> None:
    artifacts = exporter_cli._resolve_export_artifacts(
        object(),
        "model.onnx",
        "onnx",
    )

    assert artifacts == {"onnx": "model.onnx"}


@pytest.mark.parametrize(
    "artifacts",
    [
        None,
        [],
        {"onnx": "model.onnx"},
        {
            "onnx": "model.onnx",
            "tensorrt": "",
            "openvino": "model_openvino_model",
        },
    ],
)
def test_resolve_export_artifacts_rejects_incomplete_all_mapping(
    artifacts,
) -> None:
    deployer = type(
        "FakeDeployer",
        (),
        {"last_export_artifacts": artifacts},
    )()

    with pytest.raises(RuntimeError, match="产物映射|导出不完整"):
        exporter_cli._resolve_export_artifacts(
            deployer,
            "preferred.engine",
            "all",
        )


def test_resolve_export_artifacts_orders_complete_all_mapping() -> None:
    deployer = type(
        "FakeDeployer",
        (),
        {
            "last_export_artifacts": {
                "openvino": "model_openvino_model",
                "extra": "ignored.bin",
                "onnx": "model.onnx",
                "tensorrt": "model.engine",
            }
        },
    )()

    assert list(
        exporter_cli._resolve_export_artifacts(
            deployer,
            "preferred.engine",
            "all",
        )
    ) == list(exporter_cli.ALL_EXPORT_FORMATS)


def test_deliver_export_artifacts_without_output_validates_all(
    tmp_path: Path,
) -> None:
    onnx = tmp_path / "model.onnx"
    engine = tmp_path / "model.engine"
    onnx.write_bytes(b"onnx")
    engine.write_bytes(b"engine")

    delivered = exporter_cli._deliver_export_artifacts(
        {"onnx": onnx, "tensorrt": engine},
        None,
        overwrite=False,
    )

    assert delivered == {
        "onnx": onnx.resolve(),
        "tensorrt": engine.resolve(),
    }


def test_deliver_export_artifacts_rejects_duplicate_target_names(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first" / "model.bin"
    second = tmp_path / "second" / "model.bin"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    output = tmp_path / "output"
    output.mkdir()

    with pytest.raises(FileExistsError, match="相同的目标文件名"):
        exporter_cli._deliver_export_artifacts(
            {"first": first, "second": second},
            output,
            overwrite=False,
        )


def test_deliver_export_artifacts_preflights_all_collisions(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    first = source / "first.onnx"
    second = source / "second.engine"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    output = tmp_path / "output"
    output.mkdir()
    (output / second.name).write_bytes(b"old")

    with pytest.raises(FileExistsError, match="输出产物已存在"):
        exporter_cli._deliver_export_artifacts(
            {"onnx": first, "tensorrt": second},
            output,
            overwrite=False,
        )

    assert not (output / first.name).exists()
    assert (output / second.name).read_bytes() == b"old"


def test_deliver_export_artifacts_copies_complete_mapping(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    onnx = source / "model.onnx"
    engine = source / "model.engine"
    openvino = source / "model_openvino_model"
    onnx.write_bytes(b"onnx")
    engine.write_bytes(b"engine")
    openvino.mkdir()
    (openvino / "model.xml").write_text("<net />", encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()

    delivered = exporter_cli._deliver_export_artifacts(
        {
            "onnx": onnx,
            "tensorrt": engine,
            "openvino": openvino,
        },
        output,
        overwrite=False,
    )

    assert delivered["onnx"].read_bytes() == b"onnx"
    assert delivered["tensorrt"].read_bytes() == b"engine"
    assert (delivered["openvino"] / "model.xml").is_file()

    onnx.write_bytes(b"updated-onnx")
    overwritten = exporter_cli._deliver_export_artifacts(
        {
            "onnx": onnx,
            "tensorrt": engine,
            "openvino": openvino,
        },
        output,
        overwrite=True,
    )
    assert overwritten["onnx"].read_bytes() == b"updated-onnx"


def test_run_export_uses_injected_falsey_config_and_copies_result(
    tmp_path: Path,
) -> None:
    model_path = _model(tmp_path)
    artifact = tmp_path / "backend" / "model.engine"
    artifact.parent.mkdir()
    artifact.write_bytes(b"engine")
    output_dir = tmp_path / "exports"
    config = FakeConfig(
        {"deployment.export_cli.auto_detect": "false"},
        truthy=False,
    )
    calls = []

    class FakeDeployer:
        def optimize_model(self, model_path):
            calls.append(("optimize", model_path))
            return artifact

    def factory(**kwargs):
        calls.append(("factory", kwargs))
        return FakeDeployer()

    result = exporter_cli.run_export(
        [
            "--model",
            str(model_path),
            "--format",
            "tensorrt",
            "--imgsz",
            "320",
            "--half",
            "--output",
            str(output_dir),
        ],
        config_manager=config,
        deployer_factory=factory,
    )

    assert result == 0
    assert calls[0] == (
        "factory",
        {"auto_detect": False, "config_manager": config},
    )
    assert calls[1] == ("optimize", str(model_path.resolve()))
    assert (output_dir / "model.engine").read_bytes() == b"engine"
    assert config.values["deployment.optimization.tensorrt"] is True
    assert config.values["optimization.imgsz"] == 320
    assert config.values["optimization.onnx_half"] is True


def test_run_export_all_delivers_every_requested_format(
    tmp_path: Path,
) -> None:
    model_path = _model(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    onnx = source / "model.onnx"
    engine = source / "model.engine"
    openvino = source / "model_openvino_model"
    onnx.write_bytes(b"onnx")
    engine.write_bytes(b"engine")
    openvino.mkdir()
    (openvino / "model.xml").write_text("<net />", encoding="utf-8")
    output = tmp_path / "output"

    class FakeDeployer:
        last_export_artifacts = {
            "onnx": onnx,
            "tensorrt": engine,
            "openvino": openvino,
        }

        def optimize_model(self, model_path):
            return engine

    result = exporter_cli.run_export(
        [
            "--model",
            str(model_path),
            "--format",
            "all",
            "--output",
            str(output),
        ],
        config_manager=FakeConfig(),
        deployer_factory=lambda **_kwargs: FakeDeployer(),
    )

    assert result == 0
    assert (output / onnx.name).read_bytes() == b"onnx"
    assert (output / engine.name).read_bytes() == b"engine"
    assert (output / openvino.name / "model.xml").is_file()


def test_run_export_loads_config_when_not_injected(
    monkeypatch, tmp_path: Path
) -> None:
    model_path = _model(tmp_path)
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    config = FakeConfig()
    loaded = []

    monkeypatch.setattr(
        exporter_cli,
        "get_config_manager",
        lambda path: loaded.append(path) or config,
    )

    class FakeDeployer:
        def __init__(self, **kwargs):
            assert kwargs == {
                "auto_detect": True,
                "config_manager": config,
            }

        def optimize_model(self, model_path):
            assert model_path == str(model_path_value.resolve())
            return artifact

    model_path_value = model_path
    result = exporter_cli.run_export(
        ["--model", str(model_path), "--config", "custom.yaml"],
        deployer_factory=FakeDeployer,
    )

    assert result == 0
    assert loaded == ["custom.yaml"]


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (
            {"deployment.export_cli.auto_detect": "invalid"},
            "auto_detect",
        ),
        (
            {"deployment.export_cli.overwrite_output": "invalid"},
            "overwrite_output",
        ),
    ],
)
def test_run_export_returns_failure_for_invalid_boolean_config(
    tmp_path: Path, values, error: str
) -> None:
    result = exporter_cli.run_export(
        ["--model", str(_model(tmp_path))],
        config_manager=FakeConfig(values),
        deployer_factory=lambda **_kwargs: pytest.fail(
            "invalid configuration must prevent deployment"
        ),
    )

    assert result == 1


def test_run_export_returns_failure_for_deployer_error(tmp_path: Path) -> None:
    class FailingDeployer:
        def __init__(self, **_kwargs):
            return None

        def optimize_model(self, model_path):
            raise RuntimeError(f"cannot export {model_path}")

    result = exporter_cli.run_export(
        ["--model", str(_model(tmp_path))],
        config_manager=FakeConfig(),
        deployer_factory=FailingDeployer,
    )

    assert result == 1


def test_run_export_rejects_existing_destination_by_default(
    tmp_path: Path,
) -> None:
    model_path = _model(tmp_path)
    artifact = tmp_path / "source" / "model.onnx"
    artifact.parent.mkdir()
    artifact.write_bytes(b"new")
    output = tmp_path / "output"
    output.mkdir()
    (output / artifact.name).write_bytes(b"old")

    class FakeDeployer:
        def __init__(self, **_kwargs):
            return None

        def optimize_model(self, model_path):
            return artifact

    result = exporter_cli.run_export(
        ["--model", str(model_path), "--output", str(output)],
        config_manager=FakeConfig(),
        deployer_factory=FakeDeployer,
    )

    assert result == 1
    assert (output / artifact.name).read_bytes() == b"old"


def test_unified_deployer_accepts_injected_config_manager(
    monkeypatch,
) -> None:
    from yolov8.deployment import deployer as deployer_module

    config = FakeConfig()
    monkeypatch.setattr(
        deployer_module,
        "DEVICE_DETECTION_AVAILABLE",
        False,
    )

    deployer = deployer_module.UnifiedEdgeDeployer(
        auto_detect=False,
        validate_config=False,
        config_manager=config,
    )

    assert deployer.config_manager is config
    assert deployer.config is config
    assert deployer.last_export_artifacts == {}


def test_main_forwards_arguments(monkeypatch) -> None:
    monkeypatch.setattr(
        exporter_cli,
        "run_export",
        lambda argv: 7 if argv == ["--model", "x.pt"] else -1,
    )

    assert exporter_cli.main(["--model", "x.pt"]) == 7


def test_module_entry_point_returns_help_exit_code(
    monkeypatch, capsys
) -> None:
    monkeypatch.delitem(
        sys.modules,
        "yolov8.deployment.exporter_cli",
        raising=False,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["yolov8.deployment.exporter_cli", "--help"],
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module(
            "yolov8.deployment.exporter_cli",
            run_name="__main__",
        )

    assert exc_info.value.code == 0
    assert "--imgsz" in capsys.readouterr().out
