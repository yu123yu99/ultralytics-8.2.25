from yolov8.utils.common.runtime_stdio import configure_utf8_standard_streams


class _Stream:
    def __init__(self) -> None:
        self.calls = []

    def reconfigure(self, **kwargs) -> None:
        self.calls.append(kwargs)


class _PlainStream:
    pass


def test_configure_utf8_standard_streams_updates_both_streams() -> None:
    stdout = _Stream()
    stderr = _Stream()

    configure_utf8_standard_streams(stdout, stderr)

    expected = [{"encoding": "utf-8", "errors": "replace"}]
    assert stdout.calls == expected
    assert stderr.calls == expected


def test_configure_utf8_standard_streams_allows_non_reconfigurable_streams() -> None:
    configure_utf8_standard_streams(_PlainStream(), _PlainStream())
