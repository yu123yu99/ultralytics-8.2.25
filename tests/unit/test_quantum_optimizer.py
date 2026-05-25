from yolov8.optimization.quantum_hpo_engine import QuantumHPOEngine
from yolov8.optimization.quantum_optimizer import QuantumOptimizer


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _cfg():
    return _Config(
        {
            "automl.quantum.initial_temperature": 1.0,
            "automl.quantum.cooling_rate": 0.8,
            "automl.quantum.max_iterations": 4,
            "automl.quantum.random_seed": 7,
            "automl_agent.integer_params": ["batch"],
            "automl_agent.hyperparameter_space": {
                "lr0": [0.001, 0.01],
                "batch": [8, 16],
            },
        }
    )


def test_quantum_optimizer_search_runs_without_not_implemented():
    optimizer = QuantumOptimizer(
        cfg=_cfg(),
        random_state=3,
        evaluator=lambda params: 1.0 - abs(params["lr0"] - 0.005),
    )

    result = optimizer.search(max_trials=3, epochs_per_trial=2)

    assert result["total_trials"] == 3
    assert len(result["results"]) == 3
    assert result["best_params"]["epochs"] == 2
    assert optimizer.best_score == result["best_score"]


def test_quantum_hpo_engine_reads_config_space_and_coerces_integer_params():
    engine = QuantumHPOEngine(
        cfg=_cfg(),
        random_state=5,
        evaluator=lambda params: float(params["batch"]),
    )

    candidate = engine.propose_next_params()
    result = engine.optimize()

    assert isinstance(candidate["batch"], int)
    assert result["total_trials"] == 4
    assert result["best_score"] >= 8.0
    assert all("params" in item and "score" in item for item in result["results"])


def test_quantum_hpo_engine_supports_gui_constructor_shape():
    engine = QuantumHPOEngine(
        cfg=_cfg(),
        model_path="model.pt",
        data_config="data.yaml",
        evaluator=lambda params: float(params["lr0"]),
        random_state=11,
    )

    result = engine.optimize(n_iterations=2)

    assert result["total_trials"] == 2
    assert result["best_params"]
