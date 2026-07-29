from __future__ import annotations

import torch.nn as nn

from yolov8.models.tasks import _resolve_activation, guess_model_task


def test_activation_resolver_accepts_supported_literal_arguments():
    activation = _resolve_activation("nn.LeakyReLU(0.2, inplace=True)")

    assert isinstance(activation, nn.LeakyReLU)
    assert activation.negative_slope == 0.2
    assert activation.inplace is True


def test_activation_resolver_rejects_executable_expression(tmp_path):
    sentinel = tmp_path / "executed.txt"
    expression = f"__import__('pathlib').Path({str(sentinel)!r}).write_text('bad')"

    try:
        _resolve_activation(expression)
    except ValueError as exc:
        assert "activation expression" in str(exc)
    else:
        raise AssertionError("Executable activation expression was accepted")

    assert not sentinel.exists()


def test_guess_model_task_reads_nested_wrapper_without_eval():
    leaf = nn.Module()
    leaf.args = {"task": "pose"}
    middle = nn.Module()
    middle.model = leaf
    root = nn.Module()
    root.model = middle

    assert guess_model_task(root) == "pose"


def test_guess_model_task_unknown_mapping_falls_back_to_detect():
    config = {"head": [[-1, 1, "UnknownHead", []]]}

    assert guess_model_task(config) == "detect"
