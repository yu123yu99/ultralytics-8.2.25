import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from yolov8.core.bi_stats_recorder import BIStatsRecorder
from yolov8.utils.common.repo_index_cleanup import build_cleanup_plan, load_cleanup_config, run_cleanup
from yolov8.utils.database import DatabaseManager


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git executable is required")
def test_runtime_databases_and_event_logs_are_untracked_and_ignored() -> None:
    project_root = Path(__file__).resolve().parents[2]
    runtime_paths = (
        "data/audit.db",
        "data/bi_stats.db",
        "data/system.db",
        "logs/events.jsonl",
    )

    for runtime_path in runtime_paths:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", runtime_path],
            cwd=project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", "--", runtime_path],
            cwd=project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert tracked.returncode != 0, f"runtime artifact is tracked: {runtime_path}"
        assert ignored.returncode == 0, f"runtime artifact is not ignored: {runtime_path}"


@pytest.mark.skipif(shutil.which("git") is None, reason="git executable is required")
def test_generated_binary_artifacts_are_untracked_and_ignored() -> None:
    project_root = Path(__file__).resolve().parents[2]
    tracked = _git(project_root, "ls-files", "-z").stdout.decode("utf-8").split("\0")
    generated_paths = [
        path
        for path in tracked
        if path
        and (
            path.endswith((".cache", ".cache3", ".prof", ".pt.broken"))
            or path in {"config.lock", "error.txt"}
            or path in {
                "support/docs/dependencies_list.txt",
                "support/docs/key_dependencies.txt",
            }
            or path.startswith(
                (
                    "config/test_temp_utils/",
                    "data/gui_compare_qa/",
                    "screenshots/",
                    "tests/manual_tmp/",
                    "tests/pytest_tmp",
                    "yolov8/cache/",
                )
            )
        )
    ]
    assert generated_paths == []

    ignored_examples = (
        "config.lock",
        "config/test_temp_utils/test_config.yaml",
        "data/example/labels/train.cache",
        "data/example/labels/train.cache3",
        "data/gui_compare_qa/detect/data.yaml",
        "error.txt",
        "profiler_results.prof",
        "screenshots/gui_qa.png",
        "support/docs/dependencies_list.txt",
        "support/docs/key_dependencies.txt",
        "tests/manual_tmp/diagnostic.zip",
        "tests/pytest_tmp_full/example.db",
        "yolo26n.pt.broken",
        "yolov8/cache/test_tensorboard/events.out.tfevents.test",
    )
    for runtime_path in ignored_examples:
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", "--", runtime_path],
            cwd=project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert ignored.returncode == 0, f"generated artifact is not ignored: {runtime_path}"


def test_runtime_databases_bootstrap_from_empty_paths(tmp_path: Path) -> None:
    bi_path = tmp_path / "runtime" / "bi_stats.db"
    bi = BIStatsRecorder(str(bi_path))
    bi.record_stats(cam_id=0, class_counts={"person": 2})
    bi.flush()

    system_path = tmp_path / "runtime" / "system.db"
    DatabaseManager(str(system_path))

    with sqlite3.connect(bi_path) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 1

    with sqlite3.connect(system_path) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {
        "entities",
        "footprints",
        "audit_logs",
        "performance_metrics",
        "vlm_semantic_cache",
    } <= tables


@pytest.mark.skipif(shutil.which("git") is None, reason="git executable is required")
def test_repo_index_cleanup_removes_only_ignored_tracked_artifacts(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")

    (repo / ".gitignore").write_text("datasets/\ntests/pytest_tmp/\n*.pt\n", encoding="utf-8")
    (repo / "config").mkdir()
    config_path = repo / "config" / "repo_hygiene.yaml"
    config_path.write_text(
        """
tracked_artifact_cleanup:
  require_gitignore_match: true
  batch_size: 2
  roots:
    - datasets
    - tests/pytest_tmp
  globs:
    - "*.pt"
""".strip(),
        encoding="utf-8",
    )
    (repo / "src").mkdir()
    (repo / "datasets" / "demo").mkdir(parents=True)
    (repo / "tests" / "pytest_tmp").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("value = 1\n", encoding="utf-8")
    (repo / "datasets" / "demo" / "image.jpg").write_text("image", encoding="utf-8")
    (repo / "tests" / "pytest_tmp" / "result.txt").write_text("tmp", encoding="utf-8")
    (repo / "model.pt").write_text("weights", encoding="utf-8")

    _git(repo, "add", "src/app.py")
    _git(repo, "add", "-f", "datasets/demo/image.jpg", "tests/pytest_tmp/result.txt", "model.pt")

    config = load_cleanup_config(config_path)
    plan, selected = build_cleanup_plan(repo, config)

    assert plan.tracked_candidates == 3
    assert plan.selected_paths == 3
    assert set(selected) == {"datasets/demo/image.jpg", "tests/pytest_tmp/result.txt", "model.pt"}

    dry_plan, removed = run_cleanup(repo, config_path, apply=False)
    assert dry_plan.selected_paths == 3
    assert removed == 0

    applied_plan, removed = run_cleanup(repo, config_path, apply=True)

    assert applied_plan.selected_paths == 3
    assert removed == 3
    tracked_after = _git(repo, "ls-files").stdout.decode("utf-8").splitlines()
    assert tracked_after == ["src/app.py"]
    assert (repo / "datasets" / "demo" / "image.jpg").exists()
    assert (repo / "tests" / "pytest_tmp" / "result.txt").exists()
    assert (repo / "model.pt").exists()
