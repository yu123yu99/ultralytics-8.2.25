from pathlib import Path
import subprocess
import sys
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_env_config_imports_and_builds_models_without_pydantic():
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import sys


        class BlockPydantic(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "pydantic" or fullname.startswith("pydantic."):
                    raise ImportError("pydantic deliberately blocked")
                return None


        sys.meta_path.insert(0, BlockPydantic())

        from yolov8.utils.common import env_config

        first = env_config.SystemConfig(
            training={"epochs": "3", "batch_size": "4", "learning_rate": "0.2"},
            version=2,
        )
        second = env_config.SystemConfig()
        first.training.epochs = 9

        assert env_config.PYDANTIC_AVAILABLE is False
        assert first.model_dump() == {
            "training": {
                "epochs": 9,
                "batch_size": 4,
                "learning_rate": 0.2,
            },
            "version": "2",
        }
        assert first.dict() == first.model_dump()
        assert second.training.epochs == 100
        print(json.dumps(second.model_dump(), sort_keys=True))
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '"version": "1.0.0"' in result.stdout
