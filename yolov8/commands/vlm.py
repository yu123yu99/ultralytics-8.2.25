"""VLM command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolov8.commands.base import BaseCommand
from yolov8.utils.config import get_config
from yolov8.vlm.vlm_schema import VLMBackend, VLMRequest

_CLI_BACKENDS = ("gemini", "claude", "llava", "openai")


class VLMCommand(BaseCommand):
    """启动 VLM 视觉大模型执行语义目标挖掘、安全风控和辅助自动化标注"""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("image", help="必填图像文件地址")
        parser.add_argument(
            "--prompt",
            default=None,
            help="覆盖配置中的 VLM 分析提示词",
        )
        parser.add_argument(
            "--mode",
            choices=("chat", "label"),
            default="label",
            help="执行模式：label 生成 YOLO 标准结果，chat 返回语言分析",
        )
        parser.add_argument(
            "--backend",
            choices=_CLI_BACKENDS,
            default=None,
            help="覆盖配置中的 VLM 后端",
        )
        parser.add_argument("--config", default="config.yaml")

    def execute(self, args: argparse.Namespace) -> int:
        cfg = get_config(args.config)
        image_path = Path(str(args.image)).expanduser()
        if not image_path.is_file():
            print(f"E: 提供的图片路径 [{args.image}] 不是可读取文件。")
            return 1

        backend = self._resolve_backend(args.backend)
        selected_backend = backend.value if backend else cfg.get(
            "vlm.default_backend",
            None,
        )
        print(f"正在接入系统 VLM ({selected_backend})...")

        if args.mode == "label":
            return self._execute_label(
                cfg,
                image_path,
                prompt=args.prompt,
                backend=backend,
            )
        if args.mode == "chat":
            return self._execute_chat(
                cfg,
                image_path,
                prompt=args.prompt,
                backend=backend,
            )
        raise ValueError(f"unsupported VLM mode: {args.mode}")

    @staticmethod
    def _resolve_backend(value: str | None) -> VLMBackend | None:
        if value is None:
            return None
        normalized = str(value).strip().lower()
        if normalized not in _CLI_BACKENDS:
            raise ValueError(f"unsupported VLM backend: {value}")
        return VLMBackend(normalized)

    @staticmethod
    def _execute_label(
        cfg,
        image_path: Path,
        *,
        prompt: str | None,
        backend: VLMBackend | None,
    ) -> int:
        from yolov8.vlm.labeling_engine import LabelingEngine, VLMLabelingError

        engine = LabelingEngine(cfg)
        try:
            results = engine.label_image(
                str(image_path),
                prompt=prompt,
                backend=backend,
            )
        except VLMLabelingError as exc:
            print(f"E: 自动辅助标注失败 -> {exc}")
            return 2

        print("【自动辅助标注分析结果】:")
        if not results:
            print("  > 没有任何可用的规范坐标输出。")
        for index, result in enumerate(results):
            print(
                f"  [{index}] {result['class_name']}"
                f" \t Conf: {result['confidence']:.2f}"
                f" \t BOX[cx,cy,w,h]: {result['bbox_norm']}"
            )
        return 0

    @staticmethod
    def _execute_chat(
        cfg,
        image_path: Path,
        *,
        prompt: str | None,
        backend: VLMBackend | None,
    ) -> int:
        from yolov8.vlm.vlm_router import VLMRouter

        resolved_prompt = str(prompt or cfg.get("vlm.prompt", "")).strip()
        if not resolved_prompt:
            raise ValueError("vlm.prompt must be configured")
        request = VLMRequest(
            prompt=resolved_prompt,
            image_path=str(image_path),
            backend=backend,
        )
        response = VLMRouter(cfg).query(request)
        if not response.success:
            print(f"E: VLM 通信失败 -> {response.error_message}")
            return 2

        print("【VLM 全景语言分析】:")
        print("-" * 50)
        print(response.raw_text)
        print("-" * 50)
        print(
            f"   [引擎: {response.backend.value}]"
            f" [耗时: {response.latency_ms} ms]"
        )
        return 0


__all__ = ["VLMCommand"]
