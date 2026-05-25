#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export runner script templates for legacy YOLO runtime bridges."""
from __future__ import annotations

from pathlib import Path


def _normalize_legacy_task(task_type: str | None) -> str:
    normalized = str(task_type or "").strip().lower().replace("-", "_")
    return normalized if normalized in {"detect", "classify", "segment"} else "detect"


def legacy_export_project_dir(task_type: str = "detect") -> str:
    normalized_task = _normalize_legacy_task(task_type)
    suffix_map = {
        "detect": "",
        "classify": "-cls",
        "segment": "-seg",
    }
    return str(Path("runs") / f"export{suffix_map.get(normalized_task, '')}")


def legacy_export_suffixes(export_format: str) -> tuple[str, ...]:
    normalized_format = str(export_format or "onnx").strip().lower()
    if normalized_format == "torchscript":
        return (".torchscript", ".torchscript.pt", ".pt")
    return (".onnx",)


def build_legacy_export_runner_script_lines(payload_literal: str) -> list[str]:
    return [
        "import importlib.util",
        "import inspect",
        "import json",
        "import subprocess",
        "import sys",
        "from pathlib import Path",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['module_root'])",
        "sys.path.insert(0, PAYLOAD['runtime_root'])",
        "",
        "def _load_module(module_path: str):",
        "    spec = importlib.util.spec_from_file_location('legacy_export_runtime_module', module_path)",
        "    if spec is None or spec.loader is None:",
        "        raise RuntimeError(f'无法加载 legacy 导出脚本: {module_path}')",
        "    module = importlib.util.module_from_spec(spec)",
        "    spec.loader.exec_module(module)",
        "    return module",
        "",
        "def _flatten_paths(value):",
        "    items = []",
        "    if value is None:",
        "        return items",
        "    if isinstance(value, (str, Path)):",
        "        items.append(str(Path(value).resolve()))",
        "        return items",
        "    if isinstance(value, dict):",
        "        for item in value.values():",
        "            items.extend(_flatten_paths(item))",
        "        return items",
        "    if isinstance(value, (list, tuple, set)):",
        "        for item in value:",
        "            items.extend(_flatten_paths(item))",
        "        return items",
        "    for attr_name in ('save_dir', 'file', 'files'):",
        "        if hasattr(value, attr_name):",
        "            items.extend(_flatten_paths(getattr(value, attr_name)))",
        "    return items",
        "",
        "def _matching_files(path_value: str):",
        "    path = Path(path_value)",
        "    if path.is_file():",
        "        return [str(path.resolve())]",
        "    if not path.is_dir():",
        "        return []",
        "    patterns = ('*.onnx', '*.torchscript', '*.torchscript.pt', '*.pt')",
        "    files = []",
        "    for pattern in patterns:",
        "        files.extend(str(item.resolve()) for item in path.rglob(pattern) if item.is_file())",
        "    return files",
        "",
        "def _normalize_artifacts(value):",
        "    files = []",
        "    for item in _flatten_paths(value):",
        "        files.extend(_matching_files(item))",
        "    if files:",
        "        unique = []",
        "        seen = set()",
        "        for item in files:",
        "            if item in seen:",
        "                continue",
        "            seen.add(item)",
        "            unique.append(item)",
        "        return unique",
        "    project_dir = Path(PAYLOAD['project_dir'])",
        "    return _matching_files(str(project_dir))",
        "",
        "def main():",
        "    module = _load_module(PAYLOAD['export_script'])",
        "    run_fn = getattr(module, 'run', None)",
        "    if run_fn is None:",
        "        if PAYLOAD['family'] == 'yolov6' and PAYLOAD['task_type'] == 'detect':",
        "            command = [sys.executable, PAYLOAD['export_script'], '--weights', PAYLOAD['weights'], '--img-size', str(int(PAYLOAD['imgsz'])), str(int(PAYLOAD['imgsz'])), '--batch-size', '1', '--device', PAYLOAD['device']]",
        "            if PAYLOAD['export_format'] == 'onnx' and PAYLOAD['half'] and PAYLOAD['device'] != 'cpu':",
        "                command.append('--half')",
        "            subprocess.run(command, cwd=PAYLOAD['runtime_root'], check=True)",
        "            suffix = '.onnx' if PAYLOAD['export_format'] == 'onnx' else '.torchscript'",
        "            artifact = str(Path(PAYLOAD['weights']).resolve().with_suffix(suffix))",
        "            Path(PAYLOAD['output_json']).write_text(json.dumps({'artifacts': [artifact] if Path(artifact).exists() else []}, ensure_ascii=False, indent=2), encoding='utf-8')",
        "            return",
        "        raise RuntimeError(f\"{PAYLOAD['export_script']} 未暴露 run() 导出入口\")",
        "    signature = inspect.signature(run_fn)",
        "    kwargs = {}",
        "    def assign(name, value):",
        "        if name in signature.parameters:",
        "            kwargs[name] = value",
        "    assign('weights', PAYLOAD['weights'])",
        "    assign('imgsz', [int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz'])])",
        "    assign('img_size', [int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz'])])",
        "    assign('include', (PAYLOAD['export_format'],))",
        "    assign('format', PAYLOAD['export_format'])",
        "    assign('device', PAYLOAD['device'])",
        "    assign('half', bool(PAYLOAD['half']) and PAYLOAD['device'] != 'cpu')",
        "    assign('project', PAYLOAD['project_dir'])",
        "    assign('name', PAYLOAD['run_name'])",
        "    assign('exist_ok', True)",
        "    assign('optimize', False)",
        "    assign('dynamic', False)",
        "    assign('simplify', False)",
        "    assign('keras', False)",
        "    result = run_fn(**kwargs)",
        "    artifacts = _normalize_artifacts(result)",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps({'artifacts': artifacts}, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
