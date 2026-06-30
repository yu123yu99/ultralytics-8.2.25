#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py — 架构师维护，严禁其他智能体修改

运行模式优先级：
  1. CLI 参数（--gui / --train / --val / --infer / --api）
  2. config.yaml 中的 app.mode 字段（可选，未设置时默认 gui）
"""
import logging
import sys
from pathlib import Path

# 将项目根目录加入 sys.path，确保 yolov8 包可被正确导入
# 这是唯一允许的 sys.path 修改点，由架构师控制
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from yolov8.utils.config_manager import ConfigManager
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path

logger = logging.getLogger(__name__)

_LEGACY_MODE_ALIASES = {
    "--train": "train",
    "train": "train",
    "--val": "val",
    "val": "val",
    "--infer": "infer",
    "infer": "infer",
    "predict": "infer",
    "--api": "api",
    "api": "api",
    "--gui": "gui",
    "gui": "gui",
}
_CLI_FLAGS = {"-h", "--help", "--version"}
_HELP_FLAGS = {"-h", "--help"}
_LEGACY_MODE_HELP = {
    "api": "启动 REST API 服务",
    "gui": "启动 PySide6 GUI 客户端",
    "infer": "按 config.yaml 中的推理配置启动推理流程",
    "train": "按 config.yaml 中的训练配置启动训练流程",
    "val": "按 config.yaml 中的验证配置启动验证流程",
}


def _get_cli_commands():
    from yolov8.cli import COMMANDS

    return set(COMMANDS)


def _should_dispatch_to_cli(args):
    if not args:
        return False
    first = args[0].lower()
    if first in _CLI_FLAGS:
        return True
    if first in _get_cli_commands() and (len(args) > 1 or first not in _LEGACY_MODE_ALIASES):
        return True
    return first.startswith("-") and first not in _LEGACY_MODE_ALIASES


def _legacy_mode_from_args(args):
    if not args:
        return None
    return _LEGACY_MODE_ALIASES.get(args[0].lower())


def _should_show_legacy_mode_help(args):
    return _legacy_mode_from_args(args) is not None and any(arg in _HELP_FLAGS for arg in args[1:])


def _print_legacy_mode_help(args):
    mode = _legacy_mode_from_args(args)
    invocation = args[0] if args else "mode"
    description = _LEGACY_MODE_HELP.get(mode, "启动指定运行模式")
    print(f"usage: main.py {invocation} [--help]")
    print()
    print(description)
    print()
    print("options:")
    print("  -h, --help    show this help message and exit")


def main():
    cfg = ConfigManager("config.yaml")

    # app.mode 未在 config.yaml 中定义时返回 None（设计行为），
    # 此时由 CLI 参数或最终 fallback（gui）决定运行模式。
    mode = cfg.get("app.mode")

    # 支持 CLI 参数传入 mode，优先级高于 config.yaml
    cli_args = sys.argv[1:]
    if _should_dispatch_to_cli(cli_args):
        from yolov8.cli import main as cli_main
        sys.exit(cli_main(cli_args))
    if _should_show_legacy_mode_help(cli_args):
        _print_legacy_mode_help(cli_args)
        sys.exit(0)

    if cli_args:
        mode = _LEGACY_MODE_ALIASES.get(cli_args[0].lower(), mode)

    # 未从任何来源获取到 mode 时，默认启动 GUI
    if mode is None:
        mode = "gui"

    if mode == "train":
        from yolov8.core.trainer import YOLOTrainer
        YOLOTrainer(cfg).run()
    elif mode == "val":
        from yolov8.core.validator import YOLOValidator
        YOLOValidator(cfg).run()
    elif mode == "infer":
        from yolov8.core.predict import main as predict_main

        predict_kwargs = {}
        source = cfg.get("inference.source")
        model_path = get_inference_model_path(cfg)
        inference_params = build_inference_params(cfg)

        if source:
            predict_kwargs["source"] = source
        if model_path:
            predict_kwargs["model"] = model_path
        if inference_params["conf"] is not None:
            predict_kwargs["conf"] = inference_params["conf"]
        if inference_params["iou"] is not None:
            predict_kwargs["iou"] = inference_params["iou"]

        predict_main(**predict_kwargs)
    elif mode == "api":
        from yolov8.api.server import start_server
        start_server(cfg)
    elif mode == "gui":
        try:
            from yolov8.gui.main import main as gui_main
            sys.exit(gui_main())
        except ImportError as e:
            logger.error("无法导入 yolov8.gui: %s", e)
            sys.exit(1)
    else:
        from yolov8.cli import main as cli_main
        sys.exit(cli_main(sys.argv[1:]))


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
