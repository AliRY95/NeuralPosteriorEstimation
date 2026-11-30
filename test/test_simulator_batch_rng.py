import numpy as np
import torch

import myNPE
import posterior_evaluation
from simulator import simulation_rngs, simulator_trajectory


def test_identical_parameters_produce_distinct_reproducible_walks():
    theta = torch.tensor([[2.0, 0.2], [2.0, 0.2]])
    config = {"field_type": "linear", "T_max": 10.0, "seed": 123}
    first = simulator_trajectory(theta, config)
    repeat = simulator_trajectory(theta, config)
    torch.testing.assert_close(first, repeat, rtol=0, atol=0)
    assert not torch.equal(first[0], first[1])


def test_explicit_generators_control_simulation():
    theta = torch.tensor([[2.0, 0.2]])
    config = {"field_type": "linear", "T_max": 10.0, "seed": 123}
    a = simulator_trajectory(theta, config, rng=np.random.default_rng(7))
    b = simulator_trajectory(theta, config, rng=np.random.default_rng(7))
    c = simulator_trajectory(theta, config, rng=np.random.default_rng(8))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(a, c)


def test_training_and_evaluation_streams_are_distinct_and_reproducible():
    theta = torch.tensor([[2.0, 0.2], [2.0, 0.2]])
    config = {"field_type": "linear", "T_max": 10.0, "seed": 123}
    training, evaluation = simulation_rngs(123)
    repeat_training, repeat_evaluation = simulation_rngs(123)
    train_walks = simulator_trajectory(theta, config, rng=training)
    eval_walks = simulator_trajectory(theta, config, rng=evaluation)
    torch.testing.assert_close(
        train_walks, simulator_trajectory(theta, config, rng=repeat_training), rtol=0, atol=0
    )
    torch.testing.assert_close(
        eval_walks, simulator_trajectory(theta, config, rng=repeat_evaluation), rtol=0, atol=0
    )
    assert not torch.equal(train_walks[0], eval_walks[0])


def test_evaluator_defaults_to_independent_stream(tmp_path, monkeypatch):
    seen = []

    def fake_simulate(theta, config, *, rng):
        seen.append(rng.random())
        return torch.zeros((len(theta), 2, 3))

    class Prior:
        def sample(self, shape):
            return torch.zeros((shape[0], 2))

    class Posterior:
        def sample(self, shape, observation):
            return torch.zeros((shape[0], 2))

    monkeypatch.setattr(posterior_evaluation, "simulator_trajectory", fake_simulate)
    monkeypatch.setattr(posterior_evaluation, "plot_accuracy_results", lambda *a, **k: None)
    posterior_evaluation.eval_accuracy_trajectory(
        1,
        {"seed": 123},
        Prior(),
        Posterior(),
        out_csv=str(tmp_path / "eval.csv"),
        eval_mfpt=False,
    )
    train_rng, eval_rng = simulation_rngs(123)
    assert seen == [eval_rng.random()]
    assert seen[0] != train_rng.random()


def test_loading_checkpoint_does_not_run_training_simulations(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["myNPE.py", "--load", "checkpoint.pt", "-f", "cancer"])
    monkeypatch.setattr(myNPE, "load_posterior_flattened", lambda *args: object())

    def fail_if_called(*args, **kwargs):
        raise AssertionError("loading a model must not simulate training data")

    evaluations = []
    monkeypatch.setattr(myNPE, "simulator_trajectory", fail_if_called)
    monkeypatch.setattr(
        myNPE,
        "eval_accuracy_trajectory",
        lambda *args, **kwargs: evaluations.append(kwargs["simulation_rng"]),
    )
    myNPE.main()
    assert len(evaluations) == 1
    _, expected = simulation_rngs(123)
    assert evaluations[0].random() == expected.random()
