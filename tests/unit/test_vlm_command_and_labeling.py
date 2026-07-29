from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

from yolov8.commands import base as base_command_module
from yolov8.commands import vlm as vlm_command_module
from yolov8.vlm import labeling_engine as labeling_module
from yolov8.vlm import vlm_router as router_module
from yolov8.vlm.vlm_schema import VLMBackend


class Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeRouter:
    def __init__(self, response) -> None:
        self.response = response
        self.requests = []

    def query(self, request):
        self.requests.append(request)
        return self.response


def _response(
    *,
    success=True,
    raw_text="",
    error_message="",
    backend=VLMBackend.LLAVA,
    latency_ms=12.5,
):
    return SimpleNamespace(
        success=success,
        raw_text=raw_text,
        error_message=error_message,
        backend=backend,
        latency_ms=latency_ms,
    )


def _args(image, **overrides):
    values = {
        "image": str(image),
        "prompt": None,
        "mode": "label",
        "backend": None,
        "config": "config.yaml",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_labeling_engine_propagates_overrides_and_converts_xyxy_to_yolo():
    config = Config({"vlm.label_prompt": "configured prompt"})
    engine = labeling_module.LabelingEngine(config)
    engine.router = FakeRouter(
        _response(raw_text="person|0.8|0.1|0.2|0.5|0.8")
    )

    result = engine.label_image(
        "image.jpg",
        prompt="override prompt",
        backend="OPENAI",
    )

    request = engine.router.requests[0]
    assert request.prompt == "override prompt"
    assert request.image_path == "image.jpg"
    assert request.backend == VLMBackend.OPENAI
    assert result == [
        {
            "class_name": "person",
            "confidence": 0.8,
            "bbox_norm": pytest.approx([0.3, 0.5, 0.4, 0.6]),
        }
    ]


def test_labeling_engine_uses_config_prompt_and_preserves_backend_enum():
    engine = labeling_module.LabelingEngine(
        Config({"vlm.label_prompt": " configured "})
    )
    engine.router = FakeRouter(_response(raw_text=""))

    assert engine.label_image("image.jpg", backend=VLMBackend.CLAUDE) == []
    request = engine.router.requests[0]
    assert request.prompt == "configured"
    assert request.backend == VLMBackend.CLAUDE


def test_labeling_engine_rejects_missing_prompt():
    engine = labeling_module.LabelingEngine(Config())

    with pytest.raises(ValueError, match="label_prompt"):
        engine.label_image("image.jpg")


def test_labeling_engine_rejects_unknown_backend():
    engine = labeling_module.LabelingEngine(
        Config({"vlm.label_prompt": "prompt"})
    )

    with pytest.raises(ValueError):
        engine.label_image("image.jpg", backend="missing")


def test_labeling_engine_raises_backend_failure():
    engine = labeling_module.LabelingEngine(
        Config({"vlm.label_prompt": "prompt"})
    )
    engine.router = FakeRouter(
        _response(success=False, error_message="offline")
    )

    with pytest.raises(labeling_module.VLMLabelingError, match="offline"):
        engine.label_image("image.jpg")


def test_labeling_engine_supplies_failure_message_when_backend_has_none():
    engine = labeling_module.LabelingEngine(
        Config({"vlm.label_prompt": "prompt"})
    )
    engine.router = FakeRouter(
        _response(success=False, error_message=None)
    )

    with pytest.raises(labeling_module.VLMLabelingError, match="no result"):
        engine.label_image("image.jpg")


def test_labeling_parser_rejects_malformed_and_unsafe_rows():
    raw_text = "\n".join(
        [
            "missing|0.5|0|0|1",
            "|0.5|0|0|1|1",
            "bad-number|text|0|0|1|1",
            "nan|nan|0|0|1|1",
            "confidence|1.1|0|0|1|1",
            "bounds|0.5|-0.1|0|1|1",
            "reverse-x|0.5|0.8|0|0.2|1",
            "reverse-y|0.5|0|0.8|1|0.2",
            "extra|0.5|0|0|1|1|ignored",
            "valid|0.5|0|0|1|1",
        ]
    )

    assert labeling_module.LabelingEngine._parse_vlm_response(raw_text) == [
        {
            "class_name": "valid",
            "confidence": 0.5,
            "bbox_norm": [0.5, 0.5, 1.0, 1.0],
        }
    ]
    assert labeling_module.LabelingEngine._parse_vlm_response(None) == []


def test_vlm_command_parser_restricts_backend_choices():
    parser = argparse.ArgumentParser()
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )
    command.add_arguments(parser)

    args = parser.parse_args(
        ["image.jpg", "--mode", "chat", "--backend", "openai"]
    )
    assert args.backend == "openai"
    with pytest.raises(SystemExit):
        parser.parse_args(["image.jpg", "--backend", "missing"])


def test_vlm_command_rejects_missing_file_and_directory(
    tmp_path,
    monkeypatch,
    capsys,
):
    config = Config({"vlm.default_backend": "llava"})
    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    assert command.execute(_args(tmp_path / "missing.jpg")) == 1
    assert command.execute(_args(tmp_path)) == 1
    assert "不是可读取文件" in capsys.readouterr().out


def test_vlm_command_label_mode_propagates_options(
    tmp_path,
    monkeypatch,
    capsys,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config({"vlm.default_backend": "gemini"})
    calls = []

    class FakeEngine:
        def __init__(self, cfg):
            assert cfg is config

        def label_image(self, image_path, *, prompt, backend):
            calls.append((image_path, prompt, backend))
            return [
                {
                    "class_name": "person",
                    "confidence": 0.75,
                    "bbox_norm": [0.5, 0.5, 0.2, 0.4],
                }
            ]

    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    monkeypatch.setattr(labeling_module, "LabelingEngine", FakeEngine)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    exit_code = command.execute(
        _args(
            image,
            prompt="inspect",
            backend="claude",
        )
    )

    assert exit_code == 0
    assert calls == [(str(image), "inspect", VLMBackend.CLAUDE)]
    output = capsys.readouterr().out
    assert "BOX[cx,cy,w,h]" in output
    assert "person" in output


def test_vlm_command_label_mode_reports_empty_and_backend_failure(
    tmp_path,
    monkeypatch,
    capsys,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config({"vlm.default_backend": "gemini"})
    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    class EmptyEngine:
        def __init__(self, _cfg):
            pass

        def label_image(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(labeling_module, "LabelingEngine", EmptyEngine)
    assert command.execute(_args(image)) == 0
    assert "没有任何可用" in capsys.readouterr().out

    class FailingEngine(EmptyEngine):
        def label_image(self, *_args, **_kwargs):
            raise labeling_module.VLMLabelingError("offline")

    monkeypatch.setattr(labeling_module, "LabelingEngine", FailingEngine)
    assert command.execute(_args(image)) == 2
    assert "offline" in capsys.readouterr().out


def test_vlm_command_chat_mode_uses_config_prompt(
    tmp_path,
    monkeypatch,
    capsys,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config(
        {
            "vlm.default_backend": "openai",
            "vlm.prompt": " configured chat prompt ",
        }
    )
    requests = []

    class FakeVLMRouter:
        def __init__(self, cfg):
            assert cfg is config

        def query(self, request):
            requests.append(request)
            return _response(
                raw_text="analysis",
                backend=VLMBackend.OPENAI,
            )

    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    monkeypatch.setattr(router_module, "VLMRouter", FakeVLMRouter)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    assert command.execute(_args(image, mode="chat")) == 0
    request = requests[0]
    assert request.prompt == "configured chat prompt"
    assert request.image_path == str(image)
    assert request.backend is None
    output = capsys.readouterr().out
    assert "analysis" in output
    assert "openai" in output


def test_vlm_command_chat_mode_propagates_prompt_and_reports_failure(
    tmp_path,
    monkeypatch,
    capsys,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config({"vlm.default_backend": "gemini", "vlm.prompt": "default"})
    requests = []

    class FailingVLMRouter:
        def __init__(self, _cfg):
            pass

        def query(self, request):
            requests.append(request)
            return _response(success=False, error_message="offline")

    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    monkeypatch.setattr(router_module, "VLMRouter", FailingVLMRouter)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    assert command.execute(
        _args(
            image,
            mode="chat",
            prompt="override",
            backend="llava",
        )
    ) == 2
    assert requests[0].prompt == "override"
    assert requests[0].backend == VLMBackend.LLAVA
    assert "offline" in capsys.readouterr().out


def test_vlm_command_rejects_missing_chat_prompt_and_direct_invalid_values(
    tmp_path,
    monkeypatch,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config({"vlm.default_backend": "gemini", "vlm.prompt": ""})
    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    command = vlm_command_module.VLMCommand.__new__(
        vlm_command_module.VLMCommand
    )

    with pytest.raises(ValueError, match="vlm.prompt"):
        command.execute(_args(image, mode="chat"))
    with pytest.raises(ValueError, match="backend"):
        command.execute(_args(image, backend="missing"))
    with pytest.raises(ValueError, match="mode"):
        command.execute(_args(image, mode="missing"))


def test_vlm_command_runs_through_base_command_parser(
    tmp_path,
    monkeypatch,
):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = Config({"vlm.default_backend": "llava"})

    class EmptyEngine:
        def __init__(self, _cfg):
            pass

        def label_image(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(base_command_module, "get_config", lambda _path: config)
    monkeypatch.setattr(vlm_command_module, "get_config", lambda _path: config)
    monkeypatch.setattr(labeling_module, "LabelingEngine", EmptyEngine)

    command = vlm_command_module.VLMCommand()
    assert command.run([str(image), "--mode", "label"]) == 0


def test_vlm_router_instantiates_and_caches_openai_backend(monkeypatch):
    created = []

    class FakeOpenAIBackend:
        def __init__(self, cfg):
            created.append(cfg)

    import yolov8.vlm.openai_backend as openai_module

    monkeypatch.setattr(openai_module, "OpenAIBackend", FakeOpenAIBackend)
    config = Config()
    router = router_module.VLMRouter(config)

    first = router._get_backend(VLMBackend.OPENAI)
    second = router._get_backend(VLMBackend.OPENAI)

    assert isinstance(first, FakeOpenAIBackend)
    assert second is first
    assert created == [config]
