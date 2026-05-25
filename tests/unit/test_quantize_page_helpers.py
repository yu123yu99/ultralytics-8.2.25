from __future__ import annotations


def test_hybrid_quantize_branch_handles_wrapped_torch_module(monkeypatch):
    import torch

    from yolov8.gui.widgets.quantize_page_helpers import _QuantizeThread

    class WrappedModel:
        def __init__(self):
            self.model = torch.nn.Sequential(torch.nn.Linear(1, 1))

    monkeypatch.setattr(
        "yolov8.utils.security.safe_torch_load",
        lambda *_args, **_kwargs: {"model": WrappedModel()},
    )

    errors: list[str] = []
    results: list[str] = []
    thread = _QuantizeThread("trusted.pt", "hybrid", 64)
    thread.error_occurred.connect(errors.append)
    thread.result_ready.connect(results.append)

    thread.run()

    assert errors == []
    assert results == ["trusted.pt"]
