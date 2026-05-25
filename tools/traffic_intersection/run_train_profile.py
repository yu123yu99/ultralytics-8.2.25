from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml
from ultralytics import YOLO


PROFILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROFILE_DIR.parents[1]
WEIGHT_SEARCH_DIRS = (
    PROJECT_ROOT / "weights",
    PROJECT_ROOT / "yolov8" / "weights",
)
PROFILE_PATH_KEYS = ("data", "project", "resume")


def _resolve_model_path(model_name: str) -> str:
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        return str(model_path.resolve())
    project_candidate = PROJECT_ROOT / model_path
    if project_candidate.exists():
        return str(project_candidate.resolve())
    for base_dir in WEIGHT_SEARCH_DIRS:
        candidate = base_dir / model_name
        if candidate.exists():
            return str(candidate.resolve())
    return model_name


def load_profile(profile_path: Path) -> Dict[str, Any]:
    return yaml.safe_load(profile_path.read_text(encoding="utf-8"))


def _resolve_profile_path(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return value
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / path).resolve())


def _resolve_profile_paths(profile: Dict[str, Any]) -> Dict[str, Any]:
    resolved = dict(profile)
    for key in PROFILE_PATH_KEYS:
        if key in resolved:
            resolved[key] = _resolve_profile_path(resolved[key])
    return resolved


def run_profile(profile_path: Path) -> None:
    profile = _resolve_profile_paths(load_profile(profile_path))
    model_name = str(profile.pop("recommended_model"))
    profile.pop("alternate_models", None)
    model = YOLO(_resolve_model_path(model_name))
    model.train(**profile)


def main() -> None:
    parser = argparse.ArgumentParser(description="按预设启动交通路口模型训练")
    parser.add_argument(
        "--profile",
        type=Path,
        default=PROFILE_DIR / "intersection_train_profile.yaml",
        help="训练预设 YAML 路径",
    )
    args = parser.parse_args()
    run_profile(args.profile.resolve())


if __name__ == "__main__":
    main()
