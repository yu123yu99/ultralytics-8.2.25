from __future__ import annotations

from collections import OrderedDict


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class OverflowFloat:
    def __float__(self) -> float:
        raise OverflowError("too large")


class Logger:
    def debug(self, *_args, **_kwargs) -> None:
        return None


def test_deployment_validator_invalid_model_paths_return_structured_failure():
    from yolov8.utils.deployment_validator import DeploymentValidator

    validator = DeploymentValidator()
    none_result = validator.validate_for_deployment(None)
    empty_result = validator.validate_for_deployment("  ")

    assert none_result.overall_status == "not_ready"
    assert empty_result.overall_status == "not_ready"
    assert none_result.checks[0].status == "fail"
    assert "模型路径无效" in none_result.critical_issues[0]


def test_experimental_graph_and_resource_helpers_tolerate_overflow() -> None:
    from yolov8.core.experimental.graph_extractor import SceneGraphExtractor
    from yolov8.core.experimental.resource_arbiter import ResourceArbiter

    extractor = SceneGraphExtractor()
    triplets = extractor.extract_triplets(
        [{"name": "person", "box": [OverflowFloat(), 0, 10, 10]}],
        (100, 100),
    )
    bad_frame_triplets = extractor.extract_triplets(
        [{"name": "person", "box": [0, 0, 10, 10]}],
        (OverflowFloat(), 100),
    )
    tracked = extractor.update_entity_tracking(
        [
            {
                "name": "forklift",
                "box": [0, 0, 10, 10],
                "track_id": OverflowFloat(),
            }
        ]
    )
    arbiter = ResourceArbiter(
        mem_threshold=OverflowFloat(),
        compute_threshold=OverflowFloat(),
    )

    assert triplets == []
    assert bad_frame_triplets == []
    assert list(tracked) == [0]
    assert arbiter.mem_threshold == 0.90
    assert arbiter.compute_threshold == 0.85


def test_vlm_manager_semantic_cache_limit_handles_nonfinite_values() -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    manager = object.__new__(VLMManager)
    manager.config = DictConfig({"semantic_cache_max_entries": float("inf")})
    assert manager._get_semantic_cache_limit() == 200

    manager.config = DictConfig(
        {"semantic_cache_max_entries": OverflowFloat()}
    )
    assert manager._get_semantic_cache_limit() == 200

    manager.config = DictConfig({"semantic_cache_max_entries": 2})
    manager.semantic_cache = OrderedDict(
        [
            ("old", "a"),
            ("middle", "b"),
            ("new", "c"),
        ]
    )
    manager.logger = Logger()
    manager._trim_semantic_cache()

    assert list(manager.semantic_cache) == ["middle", "new"]
