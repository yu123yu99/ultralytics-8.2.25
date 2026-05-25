import shutil
import subprocess
from pathlib import Path

import pytest

from yolov8.utils.common.repo_index_cleanup import build_cleanup_plan, load_cleanup_config, run_cleanup


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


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
