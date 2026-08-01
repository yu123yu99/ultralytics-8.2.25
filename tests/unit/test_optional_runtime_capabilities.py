from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.utils.system import optional_runtime_capabilities as capabilities_module
from yolov8.utils.system.optional_runtime_capabilities import (
    inspect_optional_runtime,
    load_optional_runtime_capabilities,
)


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_optional_runtime_capabilities_load_from_unified_config() -> None:
    config = _Config(
        {
            "auto_setup.optional_dependencies.edge": [
                {
                    "requirement": "onnxruntime>=1.10",
                    "import_name": "onnxruntime",
                },
                {
                    "requirement": "openvino>=2024",
                    "import_name": "openvino",
                },
            ]
        }
    )

    capabilities = load_optional_runtime_capabilities(config, group="edge")

    assert [item.import_name for item in capabilities] == [
        "onnxruntime",
        "openvino",
    ]
    assert str(capabilities[0].requirement) == "onnxruntime>=1.10"


@pytest.mark.parametrize(
    "entries",
    (
        None,
        {},
        ["not-a-mapping"],
        [{"requirement": "", "import_name": "onnxruntime"}],
        [{"requirement": "onnxruntime>=1.10", "import_name": "invalid-name"}],
        [
            {"requirement": "openvino>=2024", "import_name": "openvino"},
            {"requirement": "openvino>=2025", "import_name": "openvino"},
        ],
    ),
)
def test_optional_runtime_capabilities_reject_invalid_configuration(entries) -> None:
    config = _Config({"auto_setup.optional_dependencies.edge": entries})

    with pytest.raises(ValueError):
        load_optional_runtime_capabilities(config, group="edge")


def test_optional_runtime_probe_uses_module_version_when_distribution_differs(
    monkeypatch,
) -> None:
    capability = load_optional_runtime_capabilities(
        _Config(
            {
                "auto_setup.optional_dependencies.edge": [
                    {
                        "requirement": "onnxruntime>=1.10",
                        "import_name": "onnxruntime",
                    }
                ]
            }
        ),
        group="edge",
    )[0]
    monkeypatch.setattr(
        capabilities_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(__version__="1.18.0"),
    )
    monkeypatch.setattr(
        capabilities_module.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(
            capabilities_module.metadata.PackageNotFoundError
        ),
    )

    status = inspect_optional_runtime(capability)

    assert status.is_ready is True
    assert status.installed_version == "1.18.0"


def test_optional_runtime_probe_reports_import_and_version_failures(
    monkeypatch,
) -> None:
    capability = load_optional_runtime_capabilities(
        _Config(
            {
                "auto_setup.optional_dependencies.edge": [
                    {
                        "requirement": "tensorrt-cu11>=10,<11",
                        "import_name": "tensorrt",
                    }
                ]
            }
        ),
        group="edge",
    )[0]
    monkeypatch.setattr(
        capabilities_module.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing runtime")),
    )
    monkeypatch.setattr(
        capabilities_module.metadata,
        "version",
        lambda _name: "11.0.0",
    )

    status = inspect_optional_runtime(capability)

    assert status.is_ready is False
    assert "cannot import tensorrt" in status.issue
    assert "requires <11,>=10" in status.issue


def test_optional_runtime_probe_reports_metadata_failure(monkeypatch) -> None:
    capability = load_optional_runtime_capabilities(
        _Config(
            {
                "auto_setup.optional_dependencies.edge": [
                    {
                        "requirement": "openvino>=2024",
                        "import_name": "openvino",
                    }
                ]
            }
        ),
        group="edge",
    )[0]
    monkeypatch.setattr(
        capabilities_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(),
    )
    monkeypatch.setattr(
        capabilities_module.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(PermissionError("metadata denied")),
    )

    status = inspect_optional_runtime(capability)

    assert status.is_ready is False
    assert "cannot read version for openvino" in status.issue
