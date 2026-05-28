from __future__ import annotations

import time
from types import SimpleNamespace


def test_predict_stats_ignores_unknown_keys_and_computes_rates(monkeypatch) -> None:
    from yolov8.core.experimental import predict_stats

    debug_messages: list[str] = []
    monkeypatch.setattr(
        predict_stats,
        "logger",
        SimpleNamespace(debug=lambda message, *args, **_kwargs: debug_messages.append(message % args)),
    )

    predict_stats.reset_prediction_stats()
    predict_stats.update_prediction_stat("total_predictions", 4)
    predict_stats.update_prediction_stat("successful_predictions", 3)
    predict_stats.update_prediction_stat("failed_predictions", 1)
    predict_stats.update_prediction_stat("total_prediction_time", 2.0)
    predict_stats.update_prediction_stat("total_images_processed", 2)
    predict_stats.update_prediction_stat("total_detections", 6)
    predict_stats.update_prediction_stat("cache_hits", 1)
    predict_stats.update_prediction_stat("cache_misses", 3)
    predict_stats.update_prediction_stat("unknown_metric", 99)

    stats = predict_stats.get_statistics()
    snapshot = predict_stats.get_prediction_stats_snapshot()

    assert stats["success_rate"] == 0.75
    assert stats["average_prediction_time"] == 0.5
    assert stats["average_detections_per_image"] == 3.0
    assert stats["cache_hit_rate"] == 0.25
    assert "unknown_metric" not in snapshot
    assert debug_messages[-1] == "[predict_stats] ignored unknown stat key: unknown_metric"

    predict_stats.reset_prediction_stats()
    assert predict_stats.get_statistics()["success_rate"] == 0.0


def test_scene_graph_extractor_skips_invalid_boxes_and_keeps_attributes() -> None:
    from yolov8.core.experimental.graph_extractor import SceneGraphExtractor

    extractor = SceneGraphExtractor()
    triplets = extractor.extract_triplets(
        [
            {"name": "person", "box": [0, 0, 10, 10], "attributes": ["helmet"]},
            {"name": "machine", "box": [5, 0, 15, 10]},
            {"name": "bad", "box": [1, 2]},
            {"name": "nan", "box": [0, 0, float("nan"), 1]},
        ],
        frame_size=(100, 100),
    )

    assert ("person", "has_status", "helmet") in triplets
    assert ("person", "is_near", "machine") in triplets
    assert all("bad" not in item and "nan" not in item for triplet in triplets for item in triplet)

    string_box_triplets = extractor.extract_triplets(
        [
            {"name": "crate", "box": ["0", "0", "10", "10"]},
            {"name": "wall", "box": ["5", "0", "15", "10"]},
        ],
        frame_size=(100, 100),
    )
    assert ("crate", "is_near", "wall") in string_box_triplets


def test_knowledge_graph_event_failures_decay_and_trace_are_isolated(monkeypatch) -> None:
    from yolov8.core.experimental import knowledge_graph

    published: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(
        knowledge_graph,
        "event_bus",
        SimpleNamespace(publish=lambda topic, payload, sender="": published.append((topic, payload, sender))),
    )

    graph = knowledge_graph.KnowledgeGraph(history_size=2)
    graph.add_triplet("operator", "uses", "machine")
    graph.add_triplet("machine", "near", "danger_zone")
    graph.add_triplet("Unauthorized_Person", "access", "Danger_Zone")

    assert len(graph.edges) == 2
    assert any(topic == "SYS_ALARM" for topic, _payload, _sender in published)
    assert any(topic == "KNOWLEDGE_GRAPH_SYNC" for topic, _payload, _sender in published)
    assert graph.trace_cause("Danger_Zone")[0]["src"] == "Unauthorized_Person"

    graph.edges[0]["timestamp"] = time.time() + 10.0
    current = graph.get_current_graph()
    assert current["links"][0]["weight"] <= 1.0

    failures: list[str] = []
    monkeypatch.setattr(
        knowledge_graph,
        "logger",
        SimpleNamespace(debug=lambda message, *args, **kwargs: failures.append(message % args)),
    )
    monkeypatch.setattr(
        knowledge_graph,
        "event_bus",
        SimpleNamespace(publish=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bus down"))),
    )

    graph.add_triplet("another", "event", "target")

    assert failures
    assert graph.edges[-1]["dst"] == "target"
