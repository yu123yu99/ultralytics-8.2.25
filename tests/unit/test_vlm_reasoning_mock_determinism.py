from yolov8.utils.ai.vlm_reasoning import VLMReasoner


def test_simulated_vlm_output_is_deterministic_for_same_prompt():
    reasoner = object.__new__(VLMReasoner)

    first = reasoner._simulate_vlm_output("检查安全帽")
    second = reasoner._simulate_vlm_output("检查安全帽")

    assert first == second


def test_simulated_vlm_output_returns_nonempty_text():
    reasoner = object.__new__(VLMReasoner)

    response = reasoner._simulate_vlm_output("检查烟雾")

    assert isinstance(response, str)
    assert response
