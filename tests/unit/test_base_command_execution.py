from __future__ import annotations

import argparse

from yolov8.commands.base import BaseCommand


class _BaseTestCommand(BaseCommand):
    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--flag", action="store_true")


def test_base_command_does_not_mask_internal_type_error():
    calls = []

    class BuggyCommand(_BaseTestCommand):
        def execute(self, args=None, **kwargs):
            if args is not None:
                calls.append("args")
                raise TypeError("internal execute bug")
            calls.append("kwargs")
            return 0

    result = BuggyCommand().run([])

    assert result == 1
    assert calls == ["args"]


def test_base_command_keeps_legacy_kwargs_only_execute_for_argparse():
    calls = []

    class LegacyCommand(_BaseTestCommand):
        def execute(self, **kwargs):
            calls.append(kwargs)
            return bool(kwargs["flag"])

    result = LegacyCommand().run(["--flag"])

    assert result == 0
    assert calls == [{"flag": True}]
