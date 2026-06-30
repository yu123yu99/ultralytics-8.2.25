"""YOLOv8 CLI entrypoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import click

from yolov8.commands.deploy import DeployCommand
from yolov8.commands.doctor import DoctorCommand
from yolov8.commands.experiment import ExperimentCommand
from yolov8.commands.predict import PredictCommand
from yolov8.commands.stream_check import StreamCheckCommand
from yolov8.commands.train import TrainCommand
from yolov8.commands.video import VideoCommand
from yolov8.commands.vlm import VLMCommand
from yolov8.commands.webcam import WebcamCommand
from yolov8.commands.system import SystemCommand


VERSION = "8.4.19"

# Keep legacy `yolov8.cli` module entrypoints while allowing imports from
# the sibling `yolov8/cli/` compatibility package.
__path__ = [str(Path(__file__).with_suffix(""))]

COMMANDS = {
    "doctor": DoctorCommand,
    "train": TrainCommand,
    "predict": PredictCommand,
    "stream-check": StreamCheckCommand,
    "deploy": DeployCommand,
    "experiment": ExperimentCommand,
    "vlm": VLMCommand,
    "webcam": WebcamCommand,
    "video": VideoCommand,
    "system": SystemCommand,
}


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
    if command is not None and (show_help or any(arg in {"-h", "--help"} for arg in rest)):
        click.echo(_format_command_help(command), nl=False)
        return

    if command is None:
        click.echo(ctx.get_help())
        return

    ctx.exit(_dispatch_command(command, rest))


if __name__ == "__main__":
    sys.exit(main())
