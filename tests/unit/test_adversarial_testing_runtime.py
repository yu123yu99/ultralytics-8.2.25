from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import yolov8.utils.ai.adversarial_testing as adversarial_testing_module
from yolov8.utils.ai.adversarial_attacks import (
    AdversarialGradientError,
    GradientAttackEngine,
)
from yolov8.utils.ai.adversarial_config import AdversarialSettings
from yolov8.utils.ai.adversarial_testing import AdversarialTester


class FakeConfig:
    def __init__(self, overrides=None):
        self.values = {
            "ai.adversarial_testing.device": "cpu",
            "ai.adversarial_testing.image_size": 8,
            "ai.adversarial_testing.attacks.supported": ["fgsm", "pgd", "cw"],
            "ai.adversarial_testing.attacks.default": "fgsm",
            "ai.adversarial_testing.attacks.epsilon": 0.2,
            "ai.adversarial_testing.attacks.max_epsilon": 0.5,
            "ai.adversarial_testing.attacks.objective_top_k": 4,
            "ai.adversarial_testing.attacks.minimum_objective_improvement": 1e-8,
            "ai.adversarial_testing.attacks.fgsm.max_backtracks": 4,
            "ai.adversarial_testing.attacks.pgd.steps": 4,
            "ai.adversarial_testing.attacks.pgd.step_size": 0.08,
            "ai.adversarial_testing.attacks.pgd.random_start": False,
            "ai.adversarial_testing.attacks.cw.steps": 8,
            "ai.adversarial_testing.attacks.cw.learning_rate": 0.05,
            "ai.adversarial_testing.attacks.cw.l2_weight": 0.001,
            "ai.adversarial_testing.attacks.cw.attack_weight": 1.0,
            "ai.adversarial_testing.prediction.confidence_threshold": 0.0,
            "ai.adversarial_testing.prediction.confidence_metric": "max",
            "ai.adversarial_testing.prediction.relative_confidence_drop": 0.1,
            "ai.adversarial_testing.prediction.absolute_confidence_drop": 0.1,
            "ai.adversarial_testing.prediction.minimum_original_confidence": 0.2,
            "ai.adversarial_testing.prediction.class_change_counts_as_success": True,
            "ai.adversarial_testing.data.image_extensions": [".jpg", ".png"],
            "ai.adversarial_testing.data.recursive": False,
            "ai.adversarial_testing.data.default_num_samples": None,
            "ai.adversarial_testing.data.random_seed": 7,
            "ai.adversarial_testing.output.directory": None,
            "ai.adversarial_testing.output.prefix": "adv_",
            "ai.adversarial_testing.output.extension": ".png",
            "ai.adversarial_testing.report.low_robustness_attack_rate": 0.5,
            "ai.adversarial_testing.report.strong_robustness_attack_rate": 0.2,
        }
        self.values.update(overrides or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class ConfigManagerLike(FakeConfig):
    def get(self, key, default=None):
        value = self.values.get(key, default)
        return default if value is None else value


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(4.0))

    def forward(self, inputs):
        score = inputs.mean(dim=(1, 2, 3)) * self.scale
        return torch.stack((score, -score), dim=1)


@pytest.mark.parametrize(
    ("attack_type", "expected_iterations"),
    [("fgsm", 1), ("pgd", 4), ("cw", 8)],
)
def test_gradient_attacks_are_bounded_real_and_restore_model_state(
    attack_type,
    expected_iterations,
):
    settings = AdversarialSettings.from_config(FakeConfig())
    model = TinyClassifier()
    model.train()
    engine = GradientAttackEngine(model, settings, torch.device("cpu"))
    clean = torch.full((1, 3, 8, 8), 0.8)

    evidence = engine.generate(clean, attack_type, epsilon=0.2)

    assert evidence.attack_type == attack_type
    assert evidence.iterations == expected_iterations
    assert 0.0 < evidence.perturbation_linf <= 0.200001
    assert evidence.perturbation_l2 > 0.0
    assert evidence.perturbation_rms > 0.0
    assert evidence.gradient_linf > 0.0
    assert evidence.attack_loss_after > evidence.attack_loss_before
    assert model.training is True
    assert model.scale.grad is None


def test_pgd_random_start_is_seeded_and_reproducible():
    settings = AdversarialSettings.from_config(
        FakeConfig(
            {
                "ai.adversarial_testing.attacks.pgd.random_start": True,
            }
        )
    )
    engine = GradientAttackEngine(
        TinyClassifier(),
        settings,
        torch.device("cpu"),
    )
    clean = torch.full((1, 3, 8, 8), 0.8)

    first = engine.generate(clean, "pgd", 0.2)
    second = engine.generate(clean, "pgd", 0.2)

    assert torch.equal(first.image, second.image)


def test_disconnected_model_fails_instead_of_falling_back_to_random_noise():
    class DisconnectedModel(torch.nn.Module):
        def forward(self, inputs):
            return torch.ones(
                (inputs.shape[0], 2),
                device=inputs.device,
                requires_grad=True,
            )

    engine = GradientAttackEngine(
        DisconnectedModel(),
        AdversarialSettings.from_config(FakeConfig()),
        torch.device("cpu"),
    )

    with pytest.raises(AdversarialGradientError, match="输入梯度"):
        engine.generate(torch.full((1, 3, 8, 8), 0.8), "fgsm", 0.2)


def test_predictor_created_inference_cache_is_normalized_before_attack():
    class CachedClassifier(TinyClassifier):
        def __init__(self):
            super().__init__()
            with torch.inference_mode():
                self.dynamic_cache = torch.tensor(1.0)

        def forward(self, inputs):
            score = (
                inputs.mean(dim=(1, 2, 3))
                * self.scale
                * self.dynamic_cache
            )
            return torch.stack((score, -score), dim=1)

    model = CachedClassifier()
    assert model.dynamic_cache.is_inference()
    engine = GradientAttackEngine(
        model,
        AdversarialSettings.from_config(FakeConfig()),
        torch.device("cpu"),
    )

    result = engine.generate(
        torch.full((1, 3, 8, 8), 0.8),
        "fgsm",
        0.2,
    )

    assert result.attack_loss_after > result.attack_loss_before
    assert model.dynamic_cache.is_inference() is False


class FakeBoxes:
    def __init__(self, confidence: float, class_id: int):
        self.conf = torch.tensor([confidence], dtype=torch.float32)
        self.cls = torch.tensor([class_id], dtype=torch.float32)

    def __len__(self):
        return 1


class FakeResult:
    def __init__(self, confidence: float, class_id: int):
        self.boxes = FakeBoxes(confidence, class_id)
        self.probs = None


class FakeWrapper:
    def __init__(self):
        self.model = TinyClassifier()
        self.predict_calls = []
        self.closed = False

    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        image = kwargs["source"]
        confidence = float(image.astype(np.float32).mean() / 255.0)
        class_id = 0 if confidence >= 0.7 else 1
        return [FakeResult(confidence, class_id)]

    def close(self):
        self.closed = True


def test_full_robustness_flow_uses_same_in_memory_path_and_reports_failures(
    tmp_path,
):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    valid_path = images_dir / "valid.png"
    assert cv2.imwrite(
        str(valid_path),
        np.full((12, 10, 3), 204, dtype=np.uint8),
    )
    (images_dir / "broken.jpg").write_bytes(b"not-an-image")
    wrapper = FakeWrapper()
    tester = AdversarialTester(
        "model.pt",
        device="cpu",
        config=FakeConfig(),
        model_loader=lambda _path: wrapper,
    )

    report = tester.test_robustness(
        str(images_dir),
        attack_type="fgsm",
        epsilon=0.2,
        output_dir=str(tmp_path / "adversarial"),
    )

    assert report.attempted_samples == 2
    assert report.total_samples == 1
    assert report.failed_samples == 1
    assert report.coverage_rate == 0.5
    assert report.successful_attacks == 1
    assert report.attack_success_rate == 1.0
    assert report.robustness_score == 0.0
    assert report.errors[0]["error_type"] == "ValueError"
    result = report.attack_results[0]
    assert result.attack_success is True
    assert 0.0 < result.metadata["perturbation_linf"] <= 0.200001
    assert result.metadata["gradient_linf"] > 0.0
    assert result.metadata["attack_loss_after"] > result.metadata["attack_loss_before"]
    assert Path(result.adversarial_image_path).is_file()
    assert len(wrapper.predict_calls) == 2
    assert wrapper.predict_calls[0]["source"].shape == (8, 8, 3)
    assert wrapper.predict_calls[1]["source"].shape == (8, 8, 3)
    assert wrapper.predict_calls[0]["imgsz"] == wrapper.predict_calls[1]["imgsz"]
    assert not list(images_dir.glob("temp_adv_*"))
    assert tester.get_statistics() == {
        "total_tests": 2,
        "successful_attacks": 1,
        "failed_tests": 1,
        "completed_tests": 1,
        "attack_success_rate": 1.0,
        "coverage_rate": 0.5,
    }

    report_path = tester.export_report(report, tmp_path / "reports" / "report.json")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["attempted_samples"] == 2
    assert payload["attack_results"][0]["metadata"]["perturbation_linf"] > 0.0


def test_empty_directory_returns_no_evidence_without_loading_model(tmp_path):
    load_calls = []
    tester = AdversarialTester(
        "model.pt",
        config=FakeConfig(),
        model_loader=lambda path: load_calls.append(path),
    )

    report = tester.test_robustness(str(tmp_path))

    assert report.total_samples == 0
    assert report.attempted_samples == 0
    assert report.robustness_score == 0.0
    assert load_calls == []


def test_default_runtime_uses_backend_policy_and_releases_on_close():
    config = FakeConfig()

    class NestedModel:
        def __init__(self):
            self.model = TinyClassifier()

    class FakeRuntime:
        def __init__(self, runtime_config):
            self.config = runtime_config
            self.active_model_path = "policy-model.pt"
            self.model = NestedModel()
            self.loaded = []
            self.closed = False

        def load(self, path):
            self.loaded.append(path)

        def close(self):
            self.closed = True

        release = close

    runtime = FakeRuntime(config)
    tester = AdversarialTester(
        None,
        device="cpu",
        config=config,
        runtime_factory=lambda runtime_config: (
            runtime
            if runtime_config is config
            else pytest.fail("unexpected runtime config")
        ),
    )

    tester._load_model()

    assert runtime.loaded == [None]
    assert tester.model_path == "policy-model.pt"
    assert tester.model is runtime

    tester.close()
    assert runtime.closed is True
    assert tester.model is None


def test_attack_engine_initialization_failure_releases_loaded_runtime():
    wrapper = FakeWrapper()
    tester = AdversarialTester(
        "model.pt",
        device="cpu",
        config=FakeConfig(),
        model_loader=lambda _path: wrapper,
        attack_engine_factory=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("engine failed")
        ),
    )

    with pytest.raises(RuntimeError, match="engine failed"):
        tester._load_model()

    assert wrapper.closed is True
    assert tester.model is None


def test_invalid_attack_epsilon_and_sample_count_fail_before_model_load(tmp_path):
    load_calls = []
    tester = AdversarialTester(
        "model.pt",
        config=FakeConfig(),
        model_loader=lambda path: load_calls.append(path),
    )

    with pytest.raises(ValueError, match="攻击类型"):
        tester.test_robustness(str(tmp_path), attack_type="random")
    with pytest.raises(ValueError, match="epsilon"):
        tester.test_robustness(str(tmp_path), epsilon=0.9)
    with pytest.raises(ValueError, match="num_samples"):
        tester.test_robustness(str(tmp_path), num_samples=0)
    assert load_calls == []


def test_explicit_null_defaults_match_unified_config_manager_semantics():
    settings = AdversarialSettings.from_config(ConfigManagerLike())

    assert settings.default_num_samples is None
    assert settings.output_directory is None


def test_invalid_report_and_success_threshold_combinations_are_rejected():
    with pytest.raises(ValueError, match="strong_robustness"):
        AdversarialSettings.from_config(
            FakeConfig(
                {
                    "ai.adversarial_testing.report.low_robustness_attack_rate": 0.2,
                    "ai.adversarial_testing.report.strong_robustness_attack_rate": 0.5,
                }
            )
        )
    with pytest.raises(ValueError, match="不能同时为零"):
        AdversarialSettings.from_config(
            FakeConfig(
                {
                    "ai.adversarial_testing.prediction.relative_confidence_drop": 0.0,
                    "ai.adversarial_testing.prediction.absolute_confidence_drop": 0.0,
                }
            )
        )


def test_report_write_failure_is_not_reported_as_success(tmp_path, monkeypatch):
    tester = AdversarialTester("model.pt", config=FakeConfig())
    report = tester._generate_report([], attempted_samples=0, errors=[])
    monkeypatch.setattr(adversarial_testing_module, "atomic_write", lambda *_a, **_k: False)

    with pytest.raises(OSError, match="写入失败"):
        tester.export_report(report, tmp_path / "report.json")
