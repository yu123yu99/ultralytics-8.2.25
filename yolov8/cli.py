"""YOLOv8 CLI entrypoints."""

from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Iterator, Mapping
from importlib import import_module
from pathlib import Path
from typing import Sequence

import click

from yolov8.utils.common.runtime_stdio import configure_utf8_standard_streams

VERSION = "8.4.19"

# Keep legacy `yolov8.cli` module entrypoints while allowing imports from
# the sibling `yolov8/cli/` compatibility package.
__path__ = [str(Path(__file__).with_suffix(""))]

_COMMAND_SPECS = {
    "backend-drill": (
        "yolov8.commands.backend_drill",
        "BackendDrillCommand",
    ),
    "benchmark-backends": (
        "yolov8.commands.benchmark_backends",
        "BenchmarkBackendsCommand",
    ),
    "doctor": ("yolov8.commands.doctor", "DoctorCommand"),
    "train": ("yolov8.commands.train", "TrainCommand"),
    "predict": ("yolov8.commands.predict", "PredictCommand"),
    "stream-check": ("yolov8.commands.stream_check", "StreamCheckCommand"),
    "deploy": ("yolov8.commands.deploy", "DeployCommand"),
    "experiment": ("yolov8.commands.experiment", "ExperimentCommand"),
    "vlm": ("yolov8.commands.vlm", "VLMCommand"),
    "webcam": ("yolov8.commands.webcam", "WebcamCommand"),
    "video": ("yolov8.commands.video", "VideoCommand"),
    "system": ("yolov8.commands.system", "SystemCommand"),
}


class LazyCommandRegistry(Mapping[str, type]):
    """Read-only command mapping that imports classes on first access."""

    def __init__(self, specs: Mapping[str, tuple[str, str]]) -> None:
        self._specs = dict(specs)
        self._cache: dict[str, type] = {}
        self._lock = threading.RLock()

    def __getitem__(self, command: str) -> type:
        with self._lock:
            cached = self._cache.get(command)
            if cached is not None:
                return cached
            module_name, class_name = self._specs[command]
            command_class = getattr(import_module(module_name), class_name)
            self._cache[command] = command_class
            return command_class

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)


COMMANDS = LazyCommandRegistry(_COMMAND_SPECS)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolov8",
        description="Ultralytics YOLOv8 综合命令行工作站",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="显示 CLI 版本信息",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=sorted(COMMANDS.keys()),
        help="要执行的子命令",
    )
    return parser


def _dispatch_command(command: str, rest: Sequence[str]) -> int:
    command_cls = COMMANDS[command]
    return command_cls().run(list(rest))


def _format_command_help(command: str) -> str:
    command_cls = COMMANDS[command]
    parser = argparse.ArgumentParser(
        prog=f"yolov8 {command}",
        description=command_cls.__doc__,
    )
    command_cls.add_arguments(None, parser)
    return parser.format_help()


def main(argv: Sequence[str] | None = None) -> int:
    """argparse 风格的 CLI 主入口。"""
    configure_utf8_standard_streams()
    argv = list(argv if argv is not None else sys.argv[1:])
    parser = _build_parser()

    if not argv:
        parser.print_help()
        return 1

    first = argv[0]
    if first in {"-h", "--help"}:
        parser.print_help()
        return 0
    if first == "--version":
        print(VERSION)
        return 0
    if first in COMMANDS:
        return _dispatch_command(first, argv[1:])

    known_args, rest = parser.parse_known_args(argv)
    if known_args.version:
        print(VERSION)
        return 0

    if not known_args.command:
        parser.print_help()
        return 1

    return _dispatch_command(known_args.command, rest)


@click.command(
    context_settings={
        "ignore_unknown_options": True,
        "allow_extra_args": True,
        "help_option_names": [],
    }
)
@click.version_option(version=VERSION, prog_name="Ultralytics YOLOv8")
@click.option("-h", "--help", "show_help", is_flag=True, is_eager=True)
@click.argument("command", required=False, type=click.Choice(sorted(COMMANDS.keys())))
@click.argument("rest", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def cli(ctx: click.Context, show_help: bool, command: str | None, rest: tuple[str, ...]) -> None:
    """Ultralytics YOLOv8 命令行入口。"""
    configure_utf8_standard_streams()
    if command is not None and (show_help or any(arg in {"-h", "--help"} for arg in rest)):
        click.echo(_format_command_help(command), nl=False)
        return

    if command is None:
        click.echo(ctx.get_help())
        return

    ctx.exit(_dispatch_command(command, rest))


if __name__ == "__main__":
    sys.exit(main())
