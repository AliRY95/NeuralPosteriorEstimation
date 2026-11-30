import numpy as np
import pytest
import torch

import resumable

SETTINGS = {"seed": 3, "epochs": 4, "batch_size": 16, "learning_rate": 1e-2}


def _problem():
    torch.manual_seed(0)
    x = torch.randn(200, 3)
    y = x @ torch.tensor([[1.0], [-2.0], [0.5]])
    model = torch.nn.Linear(3, 1)
    fit_part, val_part = resumable.split(200, 1)

    def loss(index, generator):
        noise = 0.1 * torch.randn(len(index), 1, generator=generator)
        return ((model(x[index]) - y[index] + noise) ** 2).mean()

    def validation():
        return ((model(x[val_part]) - y[val_part]) ** 2).mean().item()

    return model, {"indices": fit_part, "loss": loss, "validation_loss": validation}


def _weights(folder):
    return torch.load(folder / "model.pt", weights_only=True)["state_dict"]["weight"]


def test_interrupted_training_continues_exactly(tmp_path):
    model, parts = _problem()
    resumable.fit(model, tmp_path / "straight", SETTINGS, **parts)
    model, parts = _problem()
    calls = {"n": 0}

    def interrupted():
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return parts["validation_loss"]()

    with pytest.raises(KeyboardInterrupt):
        broken = {**parts, "validation_loss": interrupted}
        resumable.fit(model, tmp_path / "resumed", SETTINGS, **broken)
    model, parts = _problem()
    resumable.fit(model, tmp_path / "resumed", SETTINGS, **parts)
    torch.testing.assert_close(_weights(tmp_path / "straight"), _weights(tmp_path / "resumed"))


def test_different_settings_are_refused(tmp_path):
    model, parts = _problem()
    resumable.fit(model, tmp_path, SETTINGS, **parts)
    with pytest.raises(RuntimeError, match="different settings"):
        resumable.fit(model, tmp_path, {**SETTINGS, "epochs": 5}, **parts)


def test_schedule_warms_up_and_decays_to_zero():
    values = [resumable.schedule(k, 10_000) for k in range(10_000)]
    assert values[0] < 0.01 and max(values) > 0.97 and values[-1] < 1e-6
    assert all(b <= a for a, b in zip(values[500:], values[501:], strict=False))


def test_split_is_disjoint_and_complete():
    fit_part, val_part = resumable.split(1000, 5)
    assert len(val_part) == 100
    np.testing.assert_array_equal(np.sort(torch.cat((fit_part, val_part))), np.arange(1000))


def test_cache_is_computed_once(tmp_path):
    calls = []

    def make():
        calls.append(1)
        return {"a": np.arange(3)}

    for _ in range(2):
        data = resumable.cached(tmp_path / "x" / "data.npz", make)
        np.testing.assert_array_equal(data["a"], [0, 1, 2])
    assert len(calls) == 1
    assert [p.name for p in (tmp_path / "x").iterdir()] == ["data.npz"]
